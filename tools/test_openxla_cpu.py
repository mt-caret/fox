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
                                dict(name="manifest.json", state="uploaded", digest="sha256:" + self.sha(),
                                     size=(self.root / "manifest.json").stat().st_size),
                                dict(name="libopenxla.so", state="uploaded", digest="sha256:" + digest,
                                     size=self.info["size"])])
        (self.root / "release.json").write_text(json.dumps(self.release))
        def request(url, path):
            self.assertIn(cpu.tag(dict(abi=19, revision=REV)), url)
            path.write_bytes((self.root / path.name).read_bytes())

        p = patch.object(cpu, "request", side_effect=request)
        self.request = p.start()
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

    def test_malformed_pin(self):
        for key, bad in (("manifest_sha256", None), ("manifest_sha256", 1),
                         ("abi", "../other"), ("abi", True), ("abi", 0),
                         ("abi", 2**32 + 19), ("api_size", 16.0)):
            with self.subTest(key=key, bad=bad):
                self.commit(**{key: bad})
                with self.assertRaisesRegex(SystemExit, "Invalid CPU pin"):
                    cpu.fetch()
        self.request.assert_not_called()

    def test_malformed_manifest(self):
        for key, bad in (("sha256", 10**63), ("glibc", 2), ("size", True),
                         ("size", -1), ("abi", 19.0)):
            with self.subTest(key=key), patch.dict(self.info, {key: bad}):
                self.commit()
                with self.assertRaises(SystemExit):
                    cpu.fetch()
        self.info = []
        self.commit()
        with self.assertRaisesRegex(SystemExit, "manifest object"):
            cpu.fetch()
        self.assertFalse(cpu.OUTPUT.exists())

    def test_release_assets(self):
        work = self.root / "work"
        work.mkdir()
        cpu.PIN.unlink()
        for asset in self.release["assets"]:
            for key, bad in (("size", 1), ("state", "starter"), ("digest", None)):
                with self.subTest(name=asset["name"], key=key), patch.dict(asset, {key: bad}):
                    (self.root / "release.json").write_text(json.dumps(self.release))
                    with self.assertRaises(SystemExit):
                        cpu.pin_release(work)
        self.assertFalse(cpu.PIN.exists())

    def test_wrong_pin_platform(self):
        with patch.object(cpu.platform, "machine", return_value="aarch64"):
            with self.assertRaisesRegex(SystemExit, "Linux x86-64"):
                cpu.pin_release(self.root)
        self.request.assert_not_called()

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
