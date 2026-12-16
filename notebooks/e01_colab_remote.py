"""Drive API checkpoint blobs and a fenced adapter for the schema 2 engine."""

import re
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlparse

import training_state as training
from e01_colab_registry import OwnershipLost
from e01_full_checkpoints import Checkpoints


class DriveBlobs:
    """Pre-created folders, unique Drive IDs, and create-only uploads."""

    base = "https://www.googleapis.com/drive/v3/files"
    upload_url = "https://www.googleapis.com/upload/drive/v3/files"
    chunk_size = 8 * 1024**2

    def __init__(self, session, folder, namespace):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", folder):
            raise ValueError("An actual Drive folder ID is required.")
        self.session, self.folder, self.namespace = session, folder, namespace

    def _request(self, method, url, **kwargs):
        # Avoid response error strings containing private HTTP URLs or authorization material.
        import requests

        try:
            return self.session.request(method, url, timeout=(10, 45), allow_redirects=False, **kwargs)
        except requests.RequestException:
            raise OSError("Drive API connection or transfer failed.") from None

    @staticmethod
    def _expect(response, *codes):
        if response.status_code not in codes:
            raise OSError(f"Drive API HTTP {response.status_code}. Check connectivity, access and quota.")

    def _url(self, object_id):
        return f"{self.base}/{quote(object_id, safe='')}"

    def check_folder(self, ancestry):
        folder = self.folder
        for index, name in enumerate(ancestry):
            with self._request("GET", self._url(folder),
                               params={"fields": "id,name,parents,mimeType,trashed,capabilities(canAddChildren)",
                                       "supportsAllDrives": "true"}) as response:
                self._expect(response, 200)
                item = response.json()
            if (item["id"] != folder or item["name"] != name or item.get("trashed")
                    or item["mimeType"] != "application/vnd.google-apps.folder"
                    or (index == 0 and not item.get("capabilities", {}).get("canAddChildren"))):
                raise PermissionError("Drive destination or its run ancestry differs.")
            if index < len(ancestry) - 1:
                folder, = item["parents"]

    def allocate(self):
        with self._request("GET", self.base + "/generateIds", params={"count": 1, "space": "drive"}) as response:
            self._expect(response, 200)
            return response.json()["ids"][0]

    def upload(self, path, object_id, reference, generation, emit):
        metadata = {"id": object_id, "name": f"f{generation}-{reference['id']}.pt", "parents": [self.folder],
                    "mimeType": "application/octet-stream",
                    "appProperties": {"e01_run": self.namespace, "generation": reference["id"],
                                      "sha256": reference["sha256"]}}
        size = reference["bytes"]
        with self._request("POST", self.upload_url,
                           params={"uploadType": "resumable", "supportsAllDrives": "true", "fields": "id"},
                           headers={"X-Upload-Content-Type": "application/octet-stream",
                                    "X-Upload-Content-Length": str(size)}, json=metadata) as response:
            self._expect(response, 200)
            location = response.headers.get("Location", "")
        parsed = urlparse(location)
        if (parsed.scheme, parsed.netloc) != ("https", "www.googleapis.com"):
            raise OSError("Drive returned an unexpected upload endpoint.")
        with path.open("rb") as source:
            offset = 0
            while chunk := source.read(self.chunk_size):
                end = offset + len(chunk)
                with self._request("PUT", location, data=chunk,
                                   headers={"Content-Type": "application/octet-stream",
                                            "Content-Range": f"bytes {offset}-{end - 1}/{size}"}) as response:
                    if end == size:
                        self._expect(response, 200, 201)
                        if response.json().get("id") != object_id:
                            raise OSError("Drive returned an unexpected object ID.")
                    else:
                        self._expect(response, 308)
                        if response.headers.get("Range") != f"bytes=0-{end - 1}":
                            raise OSError("Drive did not acknowledge the full checkpoint chunk.")
                    offset = end
                if offset == size or offset % (64 * 1024**2) == 0:
                    emit("remote_upload", generation=reference["id"], bytes=offset, total=size)
        if offset != size:
            raise OSError("The staged checkpoint size changed during upload.")

    def download(self, object_id, reference, path):
        with self._request("GET", self._url(object_id),
                           params={"supportsAllDrives": "true",
                                   "fields": "id,size,parents,sha256Checksum,appProperties,trashed"},
                           headers={"Cache-Control": "no-cache"}) as response:
            self._expect(response, 200)
            item = response.json()
        properties = item.get("appProperties", {})
        if (item.get("id") != object_id or item.get("trashed") or item.get("parents") != [self.folder]
                or properties != {"e01_run": self.namespace, "generation": reference["id"],
                                  "sha256": reference["sha256"]}
                or int(item.get("size", -1)) != reference["bytes"]
                or item.get("sha256Checksum") != reference["sha256"]):
            raise ValueError("Remote object scope, length, or checksum metadata is missing or differs.")
        count = 0
        with self._request("GET", self._url(object_id), stream=True,
                           params={"alt": "media", "supportsAllDrives": "true"},
                           headers={"Cache-Control": "no-cache", "Accept-Encoding": "identity"}) as response:
            self._expect(response, 200)
            with path.open("xb") as target:
                for chunk in response.iter_content(chunk_size=self.chunk_size):
                    count += len(chunk)
                    if count > reference["bytes"]:
                        raise ValueError("Remote checkpoint exceeds its committed length.")
                    target.write(chunk)
        if count != reference["bytes"]:
            raise ValueError("Remote checkpoint read-back is incomplete.")

    def remove(self, object_id, identifier):
        # This is reachable only after the registry retired an unreferenced generation.
        with self._request("GET", self._url(object_id),
                           params={"supportsAllDrives": "true", "fields": "parents,appProperties,trashed"}) as response:
            if response.status_code == 404:
                return
            self._expect(response, 200)
            item = response.json()
        properties = item.get("appProperties", {})
        if (item.get("parents") != [self.folder] or properties.get("e01_run") != self.namespace
                or properties.get("generation") != identifier):
            raise PermissionError("Rotation refused a Drive object outside this run.")
        with self._request("DELETE", self._url(object_id), params={"supportsAllDrives": "true"}) as response:
            self._expect(response, 204, 404)


class LeaseGuard:
    """Heartbeat during slow uploads or Validation, with a local conservative deadline."""

    def __init__(self, registry, emit, clock=time.monotonic):
        self.registry, self.emit, self.clock = registry, emit, clock
        self.stop = threading.Event()
        self.failure = None
        started = self.clock()
        with self.registry.update(renew=True):
            pass
        self.deadline = started + registry.lease_seconds
        self.thread = threading.Thread(target=self._renew, name="e01-lease", daemon=True)

    def _renew(self):
        while not self.stop.wait(self.registry.lease_seconds / 3):
            started = self.clock()
            try:
                with self.registry.update(renew=True):
                    pass
                self.deadline = started + self.registry.lease_seconds
            except Exception as error:
                self.failure = error
                return

    def __enter__(self):
        self.thread.start()
        return self

    def check(self):
        if self.failure or self.clock() >= self.deadline:
            raise OwnershipLost("Heartbeat failed or lease deadline elapsed. Stop at the last committed state.") from self.failure

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        try:
            self.registry.release()
        except Exception as error:
            self.emit("ownership_release_unconfirmed", reason=type(error).__name__)
        else:
            self.emit("ownership_released", ownership_generation=self.registry.owner["generation"])


class RemoteGenerations:
    def __init__(self, directory, registry, blobs, emit):
        self.directory, self.registry, self.blobs, self.emit = Path(directory), registry, blobs, emit
        self.pending = self.verified = None

    def records(self):
        state = self.registry.read()
        for slot, record in state["records"].items():
            path = self.directory / f"remote-commit-{slot}.json"
            training.write_json(path, record)
            yield path, int(slot)

    def persist(self, staged, reference):
        self.verified = None
        object_id = self.blobs.allocate()
        self.registry.reserve(reference, object_id)
        self.pending = reference
        self.blobs.upload(staged, object_id, reference, self.registry.owner["generation"], self.emit)

    @contextmanager
    def download(self, reference):
        item = self.registry.read()["objects"].get(reference["id"])
        if not item or item["reference"] != reference or item["phase"] not in {"staged", "committed"}:
            raise FileNotFoundError("The remote generation or its reference is missing.")
        if shutil.disk_usage(self.directory).free < reference["bytes"] + 64 * 1024**2:
            raise OSError("Insufficient VM disk for checkpoint read-back.")
        with TemporaryDirectory(prefix="readback-", dir=self.directory) as directory:
            path = Path(directory) / "verified.pt"
            self.blobs.download(item["object_id"], reference, path)
            yield path

    def publish(self, record):
        if self.verified is None or self.verified not in record["refs"].values():
            raise ValueError("Authoritative publication requires a fresh verified read-back.")
        try:
            self.registry.publish(record)
        except Exception:
            # An ambiguous commit never causes an immediate re-upload or a blind retry.
            current = self.registry.read().get("records", {})
            if current.get(str(record["sequence"] % 2)) != record:
                raise
            self.emit("remote_commit_reconciled", sequence=record["sequence"])
        current = self.registry.read().get("records", {})
        if current.get(str(record["sequence"] % 2)) != record:
            raise OSError("Authoritative checkpoint publication could not be confirmed.")
        self.pending = self.verified = None

    def rotate(self, retained):
        for identifier, object_id in self.registry.retirement(retained).items():
            try:
                self.blobs.remove(object_id, identifier)
                self.registry.forget_retired(identifier)
            except OwnershipLost:
                raise
            except (OSError, ValueError) as error:
                self.emit("rotation_pending", generation=identifier, reason=str(error))


class RemoteCheckpoints(Checkpoints):
    def open(self, *, new, verify_state=None):
        self.check_owner()
        state = self.backend.registry.read()
        owner = {"identity": self.identity, "identity_sha256": self.identity_digest, "uuid": state["uuid"]}
        if self.identity_digest != state["identity"]["checkpoint_identity_sha256"]:
            raise ValueError("Remote checkpoint identity differs.")
        if new:
            if state["sequence"]:
                raise PermissionError("A committed remote run cannot start from scratch.")
            self.owner, self.sequence = owner, 0
            return None
        training.write_json(self.directory / "full_run.json", owner)
        saved = super().open(new=False, verify_state=verify_state)
        # Allocate the next DB sequence even if recovery rejected a damaged newest journal slot.
        self.sequence = max(self.sequence, state["sequence"])
        return saved

    def load(self, reference, path=None):
        if path is not None:
            return super().load(reference, path)
        with self.backend.download(reference) as remote:
            state = super().load(reference, remote)
        self.emit("remote_readback_verified", generation=reference["id"], bytes=reference["bytes"])
        if self.backend.pending == reference:
            self.backend.verified = reference
        return state

    def save(self, state, *, improved=False):
        prior = self.source["bytes"] if self.source else 0
        # AdamW moments can make the next checkpoint several times larger than the initial model.
        required = max(2 * prior, 512 * 1024**2)
        if shutil.disk_usage(self.directory).free < required:
            raise OSError("Insufficient VM disk for checkpoint staging and read-back.")
        return super().save(state, improved=improved)
