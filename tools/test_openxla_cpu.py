"""CPU release checks run without credentials or a live GitHub release."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import openxla_cpu as cpu

REV = "c" * 40
DIGEST = "b" * 64


class Package(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name, value in (("OUTPUT", self.root / "out/libopenxla.so"),
                            ("PIN", self.root / "pin.json")):
            p = patch.object(cpu, name, value)
            p.start()
            self.addCleanup(p.stop)
        for name, value in (("source", (REV, DIGEST)), ("supported", (2, 38, 0)),
                            ("header_abi", (19, 16))):
            p = patch.object(cpu, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        self.lib = self.root / "libopenxla.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", self.lib],
                       text=True, check=True,
                       input="static unsigned long table[] = {16, 0};\n"
                             "void *ocaml_openxla_get_api(int v) { return v == 19 ? table : 0; }\n")
        digest = hashlib.sha256(self.lib.read_bytes()).hexdigest()
        self.info = dict(sha256=digest, size=self.lib.stat().st_size, glibc="2.38.0",
                         platform="ubuntu-24.04", recipe=cpu.RECIPE, revision=REV, abi=19)
        self.commit()
        self.release = dict(immutable=True, draft=False, tag_name=cpu.tag(self.info),
                            target_commitish=REV, assets=[
                                dict(name="manifest.json", digest="sha256:" + self.sha()),
                                dict(name="libopenxla.so", digest="sha256:" + digest)])
        (self.root / "release.json").write_text(json.dumps(self.release))
        originals = cpu.download

        def download(url, path, expected=None):
            fake = self.root / path.name
            self.assertIn(cpu.tag(dict(abi=19, revision=REV)), url)
            with patch.object(cpu.subprocess, "run",
                              side_effect=lambda *args, **kw: path.write_bytes(fake.read_bytes())):
                originals(url, path, expected)

        p = patch.object(cpu, "download", side_effect=download)
        p.start()
        self.addCleanup(p.stop)

    def sha(self):
        return hashlib.sha256((self.root / "manifest.json").read_bytes()).hexdigest()

    def commit(self, **overrides):
        (self.root / "manifest.json").write_text(json.dumps(self.info))
        pin = dict(abi=19, api_size=16, revision=REV, source_sha256=DIGEST,
                   manifest_sha256=self.sha())
        cpu.PIN.write_text(json.dumps({**pin, **overrides}))

    def test_pin_then_fetch(self):
        work = self.root / "work"
        work.mkdir()
        cpu.PIN.unlink()
        self.assertFalse(cpu.fetch())
        cpu.pin_release(work)
        self.assertTrue(cpu.fetch())
        self.assertEqual(cpu.OUTPUT.read_bytes(), self.lib.read_bytes())
        self.release["immutable"] = False
        (self.root / "release.json").write_text(json.dumps(self.release))
        with self.assertRaisesRegex(SystemExit, "immutable"):
            cpu.pin_release(work)

    def test_fallback(self):
        with patch.object(cpu, "supported", return_value=None):
            self.assertFalse(cpu.fetch())
        self.info["glibc"] = "2.39.0"
        self.commit()
        self.assertFalse(cpu.fetch())
        self.assertFalse(cpu.OUTPUT.exists())

    def test_wrong_digest(self):
        cpu.OUTPUT.parent.mkdir()
        cpu.OUTPUT.write_bytes(b"old")
        self.commit(manifest_sha256=DIGEST)
        with self.assertRaisesRegex(SystemExit, "manifest.json"):
            cpu.fetch()
        self.commit()
        self.lib.write_bytes(b"invalid bytes")
        with self.assertRaisesRegex(SystemExit, "libopenxla.so"):
            cpu.fetch()
        self.assertEqual(cpu.OUTPUT.read_bytes(), b"old")

    def test_identity(self):
        self.commit(revision="a" * 40)
        with self.assertRaisesRegex(SystemExit, "stale"):
            cpu.fetch()
        for key in ("revision", "recipe", "platform", "abi"):
            with self.subTest(key=key), patch.dict(self.info, {key: "wrong"}):
                self.commit()
                with self.assertRaisesRegex(SystemExit, key):
                    cpu.fetch()
        self.commit(api_size=24)
        with self.assertRaisesRegex(SystemExit, "ABI mismatch"):
            cpu.fetch()
        with self.assertRaisesRegex(SystemExit, "ABI mismatch"):
            cpu.check_abi(self.lib, {"abi": 17, "api_size": 16})


if __name__ == "__main__":
    unittest.main()
