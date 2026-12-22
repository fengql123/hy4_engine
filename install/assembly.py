# Derived from Splash (Apache-2.0): install/assembly.py at upstream commit d40c250f. Modified for the Hy4 F4s engine.
"""Local Hy4 installation. The native loader checks the tensor directory."""
from dataclasses import dataclass
from pathlib import Path
import json
import stat

from server.chat_format import HY4


class ModelError(ValueError):
    pass


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.9
    top_p: float = 1.0
    top_k: int = 0


@dataclass(frozen=True)
class Hy4:
    name: str
    chat_format = HY4
    sampling = Sampling()


# manifest.json of the public weights, https://huggingface.co/fql/Hy4-flash-1.9bit-Metal
MANIFEST_SHA256 = "245aa66efde612b81880c9d380618dd39d3e9d000a668dddf93ca114d16eb804"
DESCRIPTOR = Path(__file__).resolve().parents[1] / "build" / "f4s.json"


def read_manifest(root):
    from hashlib import sha256

    data = (root / "manifest.json").read_bytes()
    if sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ModelError("Expected the installed F4s manifest")
    manifest = json.loads(data)
    if manifest["name"] != "f4s":
        raise ModelError("Invalid F4s manifest identity")
    return manifest


def inventory(root, manifest):
    """Match the native loader's canonical path rules before opening payloads."""
    files = {}
    for entry in manifest["files"]:
        name = entry["path"]
        path = root / name
        if (not name.startswith("pack/") or name in files or
                path.resolve(strict=True) != path or not path.is_relative_to(root)):
            raise ModelError(f"{name}: invalid payload path")
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != entry["bytes"]:
            raise ModelError(f"{name}: invalid payload or size")
        files[name] = [info.st_size, info.st_mtime_ns, info.st_ino, info.st_dev]
    if len(files) != manifest["parts"] or sum(v[0] for v in files.values()) != manifest["total_bytes"]:
        raise ModelError("Incomplete F4s file set")
    return files


def inspect():
    try:
        descriptor = json.loads(DESCRIPTOR.read_bytes())
        if descriptor["manifest_sha256"] != MANIFEST_SHA256:
            raise ModelError("Installation descriptor is not for F4s")
        root = Path(descriptor["root"]).resolve(strict=True)
        manifest = read_manifest(root)
        if descriptor["files"] != inventory(root, manifest):
            raise ModelError("Installed F4s payloads changed, verify the installation again")
        tokenizer = json.loads((root / "tokenizer/tokenizer.json").read_bytes())
        ids = set(tokenizer["model"]["vocab"].values())
        ids.update(t["id"] for t in tokenizer["added_tokens"])
        config = json.loads((root / "tokenizer/config.json").read_bytes())["text_config"]
        if not ids or min(ids) < 0 or max(ids) >= config["vocab_size"]:
            raise ModelError("Tokenizer exceeds the model vocabulary")
        return root, Hy4(manifest["name"]), config["vocab_size"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ModelError(f"Invalid Hy4 installation in {DESCRIPTOR}: {error}") from error
