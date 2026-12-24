# Derived from Splash (Apache-2.0): install/assembly.py at upstream commit d40c250f. Modified for the Hy4 engine.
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


# manifest.json of the weights this engine reads, https://huggingface.co/fql/Hy4-flash-1.9bit-Metal
MANIFEST_SHA256 = "332bb9e8b9bed863e04def94193512acc9c8a08f673a6b2b30611e22caa639c9"
DESCRIPTOR = Path(__file__).resolve().parents[1] / "build" / "hy4.json"


def read_manifest(root):
    from hashlib import sha256

    data = (root / "manifest.json").read_bytes()
    if sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ModelError("These are not the weights this engine reads. Download the current files of "
                         "https://huggingface.co/fql/Hy4-flash-1.9bit-Metal, an earlier version does not load.")
    manifest = json.loads(data)
    if manifest["name"] != "hy4-flash-packed":
        raise ModelError("Invalid Hy4 manifest identity")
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
        raise ModelError("Incomplete Hy4 file set")
    return files


def inspect():
    try:
        descriptor = json.loads(DESCRIPTOR.read_bytes())
        if descriptor["manifest_sha256"] != MANIFEST_SHA256:
            raise ModelError("Run python -m install with the directory of the Hy4-flash weights")
        root = Path(descriptor["root"]).resolve(strict=True)
        manifest = read_manifest(root)
        if descriptor["files"] != inventory(root, manifest):
            raise ModelError("Installed Hy4 payloads changed, verify the installation again")
        tokenizer = json.loads((root / "tokenizer/tokenizer.json").read_bytes())
        ids = set(tokenizer["model"]["vocab"].values())
        ids.update(t["id"] for t in tokenizer["added_tokens"])
        config = json.loads((root / "tokenizer/config.json").read_bytes())["text_config"]
        if not ids or min(ids) < 0 or max(ids) >= config["vocab_size"]:
            raise ModelError("Tokenizer exceeds the model vocabulary")
        return root, Hy4(manifest["name"]), config["vocab_size"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ModelError(f"Invalid Hy4 installation in {DESCRIPTOR}: {error}") from error
