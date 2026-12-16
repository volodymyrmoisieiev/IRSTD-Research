"""Version and integrity checks for the E01 shared package."""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


VERSION = "1.1.1"
PACKAGE = f"irstd-e01-full-colab-v{VERSION}.zip"
MANIFEST = "PACKAGE_MANIFEST.json"


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_install(archive, expected_sha256, destination, *, version=VERSION, package=PACKAGE):
    archive, destination = Path(archive), Path(destination)
    if (not isinstance(expected_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", expected_sha256)
            or digest(archive) != expected_sha256):
        raise ValueError("Package SHA-256 verification failed.")
    with ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read(MANIFEST))
        if manifest["version"] != version or manifest["package"] != package:
            raise ValueError("Package version differs.")
        names = bundle.namelist()
        if len(names) != len(set(names)) or set(names) != set(manifest["files"]) | {MANIFEST}:
            raise ValueError("Package inventory differs.")
        for name, info in manifest["files"].items():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                raise ValueError("Unexpected package path.")
            content = bundle.read(name)
            if len(content) != info["bytes"] or hashlib.sha256(content).hexdigest() != info["sha256"]:
                raise ValueError(f"Package file integrity failure: {name}")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Use a fresh local directory for a verified package.")
        destination.mkdir(parents=True)
        bundle.extractall(destination)
    return manifest
