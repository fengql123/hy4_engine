import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from install import assembly
from install.__main__ import install


class InstallTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).parent)))
        self.descriptor = self.root / "build/hy4.json"
        self.enterContext(patch.object(assembly, "DESCRIPTOR", self.descriptor))
        self.payload = self.root / "pack/expert"
        self.payload.parent.mkdir()
        self.payload.write_bytes(b"abc")
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({
            "name": "hy4-flash-packed", "parts": 1, "total_bytes": 3,
            "files": [{"path": "pack/expert", "bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}]
        }))
        digest = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        self.enterContext(patch.object(assembly, "MANIFEST_SHA256", digest))
        tok = self.root / "tokenizer"
        tok.mkdir()
        (tok / "tokenizer.json").write_text('{"model":{"vocab":{"a":0}},"added_tokens":[]}')
        (tok / "config.json").write_text('{"text_config":{"vocab_size":1}}')

    def test_publish_and_refuse_changed_payload(self):
        install(self.root)
        root, identity, size = assembly.inspect()
        self.assertEqual((root, identity.name, size), (self.root, "hy4-flash-packed", 1))
        prior = self.descriptor.read_bytes()
        self.payload.write_bytes(b"bad")
        with self.assertRaisesRegex(assembly.ModelError, "SHA-256"):
            install(self.root)
        self.assertEqual(self.descriptor.read_bytes(), prior)
        self.payload.write_bytes(b"short")
        with self.assertRaises(assembly.ModelError):
            assembly.inspect()

    def test_reject_unpinned_manifest(self):
        install(self.root)
        self.manifest.write_bytes(self.manifest.read_bytes() + b" ")
        with self.assertRaises(assembly.ModelError):
            assembly.inspect()
        with self.assertRaises(assembly.ModelError):
            install(self.root)

    def test_require_packed_identity_even_with_matching_digest(self):
        data = json.loads(self.manifest.read_bytes())
        data["name"] = "other"
        self.manifest.write_text(json.dumps(data))
        digest = hashlib.sha256(self.manifest.read_bytes()).hexdigest()
        with patch.object(assembly, "MANIFEST_SHA256", digest):
            with self.assertRaisesRegex(assembly.ModelError, "identity"):
                install(self.root)
        self.assertFalse(self.descriptor.exists())

    def test_reject_link(self):
        self.payload.rename(self.root / "elsewhere")
        self.payload.symlink_to(self.root / "elsewhere")
        with self.assertRaises(assembly.ModelError):
            install(self.root)
        self.assertFalse(self.descriptor.exists())
