"""CPU release checks run without credentials or a live GitHub release."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import openxla_cpu as cpu

DIGEST = "b" * 64


class Package(unittest.TestCase):
    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        source = self.root / "openxla"
        self.native = source / "native"
        self.native.mkdir(parents=True)
        (self.native / "pins.json").write_text('{"bazel_version":"8.8.2"}')
        (self.native / "build-flags.json").write_text('["--opt"]')
        (self.native / "openxla.h").write_text("#define OX_ABI_VERSION 19\n"
                                               "typedef struct { long fields[2]; } ox_api;\n")
        (self.root / ".gitmodules").write_text('[submodule "openxla/vendor/openxla"]\n'
                                               '\tpath = openxla/vendor/openxla\n'
                                               '\turl = https://github.com/openxla/xla.git\n')
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.invalid")
        self.git("config", "user.name", "Test")
        self.git("add", ".gitmodules", "openxla/native")
        self.git("commit", "-qm", "base")
        self.xla = self.git("rev-parse", "HEAD")
        self.git("update-index", "--add", "--cacheinfo",
                 "160000," + self.xla + ",openxla/vendor/openxla")
        (source / "vendor/openxla").mkdir(parents=True)
        self.git("commit", "-qm", "pin")
        self.rev = self.git("rev-parse", "HEAD")
        for obj, name, value in [(cpu, "OUTPUT", source / "ci-inputs/libopenxla.so"),
                                 (cpu, "PIN", source / "cpu-release.json"),
                                 (cpu.cpu_ci, "ROOT", source),
                                 (cpu.cpu_ci.common, "NATIVE", self.native)]:
            p = patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)
        for obj, name, value in [(cpu, "supported", (2, 38, 0)),
                                 (cpu.platform, "system", "Linux"),
                                 (cpu.platform, "machine", "x86_64")]:
            p = patch.object(obj, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)
        self.inputs = cpu.cpu_ci.native_input_id()
        self.lib = self.root / "libopenxla.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", self.lib],
                       text=True, check=True,
                       input="static unsigned long table[] = {16, 0};\n"
                             "void *ocaml_openxla_get_api(int v) { return v == 19 ? table : 0; }\n")
        digest = hashlib.sha256(self.lib.read_bytes()).hexdigest()
        self.info = dict(sha256=digest, size=self.lib.stat().st_size, glibc="2.38.0",
                         platform="ubuntu-24.04", recipe=cpu.cpu_ci.RECIPE, revision=self.rev,
                         image="earlier-image", clang=["clang version 22"], bazel_version="8.8.2",
                         pins=dict(bazel_version="8.8.2"), flags=cpu.cpu_ci.flags(),
                         native_inputs=self.inputs, openxla=self.xla, build_revision=self.rev, abi=19)
        self.commit()
        self.release = dict(immutable=True, draft=False, prerelease=True, tag_name=cpu.tag(self.info),
                            target_commitish=self.rev, assets=[
                                dict(name="manifest.json", state="uploaded", digest="sha256:" + self.sha(),
                                     size=(self.root / "manifest.json").stat().st_size),
                                dict(name="libopenxla.so", state="uploaded", digest="sha256:" + digest,
                                     size=self.info["size"])])
        (self.root / "release.json").write_text(json.dumps(self.release))
        (self.root / "ref.json").write_text(json.dumps({"object": {"type": "commit", "sha": self.rev}}))

        def request(url, path):
            self.assertIn("github.com/", url)
            self.assertIn("/mt-caret/fox/", url)
            self.assertIn(cpu.tag(dict(abi=19, revision=self.rev)), url)
            path.write_bytes((self.root / path.name).read_bytes())

        p = patch.object(cpu, "request", side_effect=request)
        self.request = p.start()
        self.addCleanup(p.stop)

    def sha(self):
        return hashlib.sha256((self.root / "manifest.json").read_bytes()).hexdigest()

    def commit(self, **overrides):
        (self.root / "manifest.json").write_text(json.dumps(self.info))
        pin = dict(abi=19, api_size=16, revision=self.rev, native_inputs=self.inputs,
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

    def test_matching_ancestor(self):
        (self.root / "fox.ml").touch()
        self.git("add", "fox.ml")
        self.git("commit", "-qm", "Fox change")
        work = self.root / "work"
        work.mkdir()
        cpu.pin_release(work, self.rev)
        self.assertEqual(json.loads(cpu.PIN.read_bytes())["revision"], self.rev)
        self.assertTrue(cpu.fetch())

    @patch.object(cpu.cpu_ci, "inspect_elf", return_value=dict(clang=["clang version 22"], glibc="2.38.0"))
    def test_ci_handoff(self, inspect):
        self.git("commit", "--allow-empty", "-qm", "Fox change")
        self.assertTrue(cpu.fetch(ci=True))
        receipt = cpu.OUTPUT.with_name("release-manifest.json")
        original = (self.root / "manifest.json").read_bytes()
        self.assertEqual(receipt.read_bytes(), original)
        self.assertFalse(cpu.OUTPUT.with_name("build.json").exists())
        self.assertFalse(cpu.OUTPUT.with_name("manifest.json").exists())

        self.request.reset_mock()
        cpu.check_release()
        self.assertEqual(inspect.call_count, 2)
        receipt.write_bytes(original + b" ")
        with self.assertRaisesRegex(SystemExit, "SHA-256"):
            cpu.check_release()
        receipt.write_bytes(original)
        self.commit(native_inputs=DIGEST)
        with self.assertRaisesRegex(SystemExit, "matching CPU release pin"):
            cpu.check_release()
        self.commit()
        # Replace the inode rather than writing to a loaded shared library.
        damaged = self.root / "damaged"
        damaged.write_bytes(self.lib.read_bytes()[:-1] + b"x")
        damaged.replace(cpu.OUTPUT)
        with self.assertRaisesRegex(SystemExit, "sha256"):
            cpu.check_release()
        self.request.assert_not_called()

    def test_ci_rejects_bad_build_metadata(self):
        self.info["flags"] = ["--other"]
        self.commit()
        with self.assertRaisesRegex(SystemExit, "flags"):
            cpu.fetch(ci=True)
        self.assertFalse(cpu.OUTPUT.exists())
        self.assertFalse(cpu.OUTPUT.with_name("release-manifest.json").exists())

    def test_reject_unrelated_revision(self):
        self.git("commit", "--allow-empty", "-qm", "not an ancestor")
        other = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "--detach", self.rev)
        with self.assertRaisesRegex(SystemExit, "ancestor"):
            cpu.pin_release(self.root, other)
        self.request.assert_not_called()

    def test_changed_native_inputs(self):
        (self.native / "openxla.cc").touch()
        self.assertFalse(cpu.fetch())
        self.git("add", "openxla/native/openxla.cc")
        self.assertFalse(cpu.fetch())
        self.git("commit", "-qm", "Native change")
        self.assertFalse(cpu.fetch())
        with self.assertRaisesRegex(SystemExit, "different native inputs"):
            cpu.pin_release(self.root, self.rev)
        self.request.assert_not_called()

    def test_wrong_tag(self):
        work = self.root / "work"
        work.mkdir()
        cpu.PIN.unlink()
        for obj in [{"type": "commit", "sha": self.xla}, {"type": "tag", "sha": self.rev}]:
            (self.root / "ref.json").write_text(json.dumps({"object": obj}))
            with self.assertRaisesRegex(SystemExit, "tag"):
                cpu.pin_release(work)
        self.assertFalse(cpu.PIN.exists())

    def test_malformed_pin(self):
        for key, bad in (("manifest_sha256", None), ("manifest_sha256", 1),
                         ("revision", "../other"), ("native_inputs", None),
                         ("abi", "../other"), ("abi", True), ("abi", 0),
                         ("abi", 2**32 + 19), ("api_size", 16.0)):
            with self.subTest(key=key, bad=bad):
                self.commit(**{key: bad})
                with self.assertRaisesRegex(SystemExit, "Invalid CPU pin"):
                    cpu.fetch()
        self.request.assert_not_called()

    def test_malformed_manifest(self):
        for key, bad in (("sha256", 10**63), ("glibc", 2), ("size", True),
                         ("size", -1), ("abi", 19.0), ("image", ""), ("image", 123)):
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
        for system, machine in (("Linux", "aarch64"), ("Darwin", "arm64")):
            with self.subTest(system=system, machine=machine), \
                    patch.object(cpu.platform, "system", return_value=system), \
                    patch.object(cpu.platform, "machine", return_value=machine):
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
            cpu.fetch(ci=True)
        self.commit()
        self.lib.write_bytes(b"invalid bytes")
        with self.assertRaisesRegex(SystemExit, "libopenxla.so"):
            cpu.fetch(ci=True)
        self.assertEqual(cpu.OUTPUT.read_bytes(), b"old")

    def test_identity(self):
        self.commit(native_inputs=DIGEST)
        self.assertFalse(cpu.fetch())
        self.request.assert_not_called()
        for key in ("revision", "recipe", "platform", "abi", "native_inputs", "openxla", "build_revision"):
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
