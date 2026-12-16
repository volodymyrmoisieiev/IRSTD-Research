"""Ownership-aware Drive fencing overlay for U-Net E01."""

import re
import time

from drive_conditional import ConditionalDriveFile, DriveWriteError, version_label
from e01_colab_production import HEAD_KEY, WRITER_KEY, DriveWriter


VERSION = "unet-drive-fence-v1"
RETRYABLE = {"stale_precondition", "ambiguous_write_outcome", "transient_backend_failure", "writer_conflict"}
BACKOFF = (0.2, 0.4, 0.8)


class FenceConflict(PermissionError):
    pass


def watermark(reference, owner):
    if (not isinstance(owner, str) or not re.fullmatch(r"[0-9a-f]{32}", owner)
            or not isinstance(reference["id"], str) or not re.fullmatch(r"[0-9a-f]{32}", reference["id"])
            or type(reference["sequence"]) is not int or reference["sequence"] < 1):
        raise ValueError("Invalid checkpoint watermark.")
    return f"{reference['sequence']}:{reference['id']}:{owner}"


def canonical_pair(values):
    return values.get(WRITER_KEY), values.get(HEAD_KEY)


def committed_reference(records, head, owner):
    """Only the explicitly committed journal watermark is eligible for resume."""
    matches = [ref for record in records for ref in record["refs"].values() if watermark(ref, owner) == head]
    if not matches or any(ref != matches[0] for ref in matches):
        raise FenceConflict("The canonical U-Net watermark has no unique verified journal reference.")
    sequence = matches[0]["sequence"]
    ahead = sorted({ref["id"] for record in records for ref in record["refs"].values()
                    if ref["sequence"] > sequence})
    if ahead:
        raise FenceConflict("Unpublished U-Net journal generation(s): " + ", ".join(ahead)
                            + ". Preserve and reconcile before resuming.")
    return matches[0]


class ReconciledWriter(DriveWriter):
    def __init__(self, http, file_id, **options):
        super().__init__(http, file_id, **options)
        self.transition = ConditionalDriveFile(http, file_id, **(options | {"attempts": 1}))

    def reconcile(self, expected, intended, *, operation):
        """Every PATCH uses a freshly checked strong ETag and the same logical fence."""
        keys = (WRITER_KEY, HEAD_KEY)
        changes = {key: after for key, before, after in zip(keys, expected, intended) if before != after}
        if any(not isinstance(value, str) for value in changes.values()):
            raise ValueError("A fence transition must write explicit values.")
        sleep = self.transport_options.get("sleep", time.sleep)
        last_error = None
        for attempt in range(len(BACKOFF) + 1):
            etag, properties, values = self.read()
            current = canonical_pair(values)
            if current == intended:
                return "already_committed"
            if current != expected:
                changed = "writer ownership" if current[0] != expected[0] else "checkpoint parent"
                raise FenceConflict(f"{operation} stopped because {changed} changed.") from last_error
            try:
                self.transition.update(etag, properties, changes, operation=operation)
                return "committed"
            except DriveWriteError as error:
                if error.category not in RETRYABLE or error.status in {403, 429}:
                    raise
                last_error = error
                if attempt < len(BACKOFF):
                    self.transport.diagnostic({"event": "drive_fence_retry", "operation": operation,
                                               "status": error.status, "category": error.category,
                                               "version_before": version_label(etag), "attempt": attempt + 1,
                                               "delay_seconds": BACKOFF[attempt]})
                    sleep(BACKOFF[attempt])
        _, _, values = self.read()
        current = canonical_pair(values)
        if current == intended:
            return "already_committed"
        if current != expected:
            changed = "writer ownership" if current[0] != expected[0] else "checkpoint parent"
            raise FenceConflict(f"{operation} stopped because {changed} changed.") from last_error
        raise FenceConflict(f"{operation} reached the bounded retry limit ({last_error.category}).") from last_error

    def checkpoint(self, reference, owner):
        if not self.owner or not self.owner.endswith(":held") or not self.capability_verified:
            raise FenceConflict("Checkpoint publication requires a verified held writer.")
        intended = watermark(reference, owner)
        if self.head is not None and self.head != intended:
            sequence, _, lineage = self.head.split(":")
            if lineage != owner or reference["sequence"] <= int(sequence):
                raise FenceConflict("Checkpoint publication must advance the verified lineage.")
        result = self.reconcile((self.owner, self.head), (self.owner, intended),
                                operation="publish_checkpoint_watermark")
        self.head = intended
        self.checked_at = time.monotonic()
        return result

    def release(self):
        if not self.owner or not self.owner.endswith(":held"):
            raise FenceConflict("Writer release requires the attempt's held token.")
        released = self.owner.removesuffix(":held") + ":released"
        self.reconcile((self.owner, self.head), (released, self.head), operation="release_writer")
        self.owner = None
