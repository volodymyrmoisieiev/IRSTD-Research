from datetime import datetime, timezone
from os.path import ismount
from pathlib import Path
import re

import google.auth
from google.auth.transport.requests import AuthorizedSession

file_id = __import__("os").getenv("IRSTD_DNANET_NOTEBOOK_ID", "")
mount = Path("/content/drive")
root = mount / "MyDrive/IRSTD-Research/IRSTD-Full/E01"
run = root / "runs/full-e01-dnanet-reference-ds-s2026"
if not ismount(mount) or not root.is_dir():
    raise RuntimeError("The existing E01 Drive mount is unavailable.")

credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive.metadata.readonly"])
with AuthorizedSession(credentials, max_refresh_attempts=0) as http:
    response = http.get(
        f"https://www.googleapis.com/drive/v2/files/{file_id}",
        params={"fields": "id,etag,properties(key,value,visibility)"},
        headers={"Cache-Control": "no-cache"}, timeout=10, allow_redirects=False,
    )
if response.status_code != 200:
    raise RuntimeError(f"Canonical Drive metadata GET returned HTTP {response.status_code}.")
metadata = response.json()
header_etag, body_etag = response.headers.get("ETag"), metadata.get("etag")
if (metadata.get("id") != file_id
        or not re.fullmatch(r'"[\x21\x23-\x7e\x80-\xff]+"', header_etag or body_etag or "")
        or (header_etag and body_etag and header_etag != body_etag)):
    raise RuntimeError("Canonical Drive file identity or ETag could not be verified.")

keys = ("e01_full_writer_v1", "e01_full_head_v1")
props = {}
for item in metadata.get("properties", []):
    key = item["key"]
    if item["visibility"] == "PUBLIC" and key in keys:
        if key in props or not isinstance(item.get("value"), str) or not item["value"]:
            raise RuntimeError(f"Invalid canonical writer metadata for {key}.")
        props[key] = item["value"]
try:
    run.lstat()
except FileNotFoundError:
    run_exists = False
else:
    run_exists = True

parent_exists = run.parent.is_dir()
print({
    "checked_utc": datetime.now(timezone.utc).isoformat(),
    "canonical_file_id": file_id,
    "writer": props.get(keys[0]),
    "checkpoint_watermark": props.get(keys[1]),
    "run_path": str(run),
    "runs_directory_exists": parent_exists,
    "run_path_exists": run_exists,
    "scratch_preconditions_observed": parent_exists and not run_exists and not props,
})
