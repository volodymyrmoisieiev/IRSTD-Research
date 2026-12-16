"""Install eight verified v1.0.0 checkpoints from GitHub Releases or offline files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler
from zipfile import ZipFile

from demo.registry import ASSETS, ModelRegistry, PROJECT, verify_release_support


REPOSITORY = "volodymyrmoisieiev/IRSTD-Research"
VERSION = "v1.0.0"
BASE = f"https://github.com/{REPOSITORY}/releases/download/{VERSION}/"


class ReleaseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlsplit(newurl)
        if parsed.scheme != "https" or parsed.netloc not in {
            "github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"
        }:
            raise ValueError("Unexpected GitHub redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Use a direct HTTPS download without redirects")


def verify(path, record):
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Unexpected length for {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def target(relative):
    path = PROJECT / relative
    if (path.resolve() != path or not path.is_relative_to(PROJECT)
            or ".." in path.parts or Path(relative).is_absolute()):
        raise ValueError("Unsafe destination")
    return path


def fetch(url, destination, size):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError("Expected direct HTTPS URL without embedded credentials")
    with build_opener(ReleaseRedirect if url.startswith(BASE) else NoRedirect).open(url, timeout=60) as response, destination.open("xb") as out:
        remaining = size
        while chunk := response.read(min(1024 * 1024, remaining + 1)):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError("Oversized download")
            out.write(chunk)


def read_manifest():
    registry = ModelRegistry()
    manifest = json.loads((PROJECT / "release/v1.0.0/checkpoints.json").read_bytes())
    bundle = manifest["bundle"]
    rows = manifest["checkpoints"]
    originals = registry.configuration["checkpoints"]
    if (target(bundle["path"]) != ASSETS or bundle["sha256"] != registry.configuration["assets_sha256"]
            or len(rows) != 8 or len(originals) != 8
            or any(any(row.get(k) != v for k, v in original.items())
                   for row, original in zip(rows, originals))):
        raise ValueError("Manifest does not match the frozen release")
    names = [Path(row["source"]).name for row in originals]
    if (manifest["version"] != VERSION or manifest["repository"] != REPOSITORY
            or len(set(names)) != 8 or manifest["release_assets"] != names
            or any(row["asset"] != name or row["url"] != BASE + name
                   for row, name in zip(rows, names))):
        raise ValueError("Unexpected GitHub release mapping")
    return bundle, rows, originals


def install(folder, archive=None, remote=False, check=False, assets_dir=None):
    bundle, rows, originals = read_manifest()
    verify_release_support()
    pending = []
    if ASSETS.exists():
        verify(ASSETS, bundle)
    for row in rows:
        dest = target(row["source"])
        if dest.exists() or check:
            verify(dest, row)
        if assets_dir is not None:
            verify(assets_dir / row["asset"], row)
    if check:
        return
    if archive is not None or remote:
        stage_archive(folder, archive, remote, bundle, rows, originals, pending)
    else:
        for row in rows:
            dest = target(row["source"])
            if dest.exists():
                verify(dest, row)
                continue
            staged = folder / row["asset"]
            if assets_dir is None:
                fetch(row["url"], staged, row["bytes"])
            else:
                shutil.copyfile(assets_dir / row["asset"], staged)
            verify(staged, row)
            pending.append((staged, dest))
    # Publish only after the entire set passes. Never replace existing files.
    for src, dest in pending:
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dest)


def stage_archive(folder, archive, remote, bundle, rows, originals, pending):
    source = folder / "bundle.zip"
    if remote:
        fetch(os.environ["IRSTD_AUTHORIZED_URL"], source, bundle["bytes"])
    else:
        original = archive or ASSETS
        verify(original, bundle)
        shutil.copyfile(original, source)
    verify(source, bundle)
    if not ASSETS.exists():
        pending.append((source, ASSETS))
    with ZipFile(source) as z:
        if json.loads(z.read("ASSET_MANIFEST.json"))["checkpoints"] != originals:
            raise ValueError("Unexpected ZIP roster")
        for row in rows:
            member = row["member"]
            if member != f"weights/{row['id']}.pt" or z.namelist().count(member) != 1:
                raise ValueError("Invalid archive member")
            if z.getinfo(member).file_size != row["bytes"]:
                raise ValueError("Invalid member length")
            dest = target(row["source"])
            if not dest.exists():
                staged = folder / dest.name
                with z.open(member) as src, staged.open("xb") as out:
                    shutil.copyfileobj(src, out)
                verify(staged, row)
                pending.append((staged, dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--assets-dir", type=Path, help="Directory of eight original release assets")
    mode.add_argument("--archive", type=Path, help="Authorized original ZIP")
    mode.add_argument("--from-env", action="store_true", help="Direct HTTPS via IRSTD_AUTHORIZED_URL")
    mode.add_argument("--check", action="store_true", help="Verify installed files offline")
    args = parser.parse_args()
    with TemporaryDirectory(dir=PROJECT, prefix=".weights-") as tmp:
        install(Path(tmp), args.archive, args.from_env, args.check, args.assets_dir)
    print("Verified all eight v1.0.0 checkpoints.")
