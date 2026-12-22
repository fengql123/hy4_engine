"""Verify the shipped F4s files in place and atomically publish their location."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from . import assembly


def install(directory):
    root = directory.resolve(strict=True)
    manifest = assembly.read_manifest(root)
    before = assembly.inventory(root, manifest)
    for entry in manifest["files"]:
        path = root / entry["path"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise assembly.ModelError(f"{path}: SHA-256 mismatch")
    if before != assembly.inventory(root, assembly.read_manifest(root)):
        raise assembly.ModelError("F4s files changed during verification")
    descriptor = assembly.DESCRIPTOR
    descriptor.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=descriptor.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            json.dump({"root": str(root), "manifest_sha256": assembly.MANIFEST_SHA256,
                       "files": before}, tmp)
            tmp.write("\n")
            tmp.close()
            pending.replace(descriptor)
        finally:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        install(args.directory)
    except (OSError, assembly.ModelError) as error:
        parser.error(str(error))
    print(f"Verified F4s, wrote {assembly.DESCRIPTOR}")


if __name__ == "__main__":
    main()
