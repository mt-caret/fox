"""Keep the CPU package identity independent of OCaml-only changes."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cpu_ci


class Inputs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "openxla"
        self.root.mkdir()
        for obj, name, value in [(cpu_ci, "ROOT", self.root),
                                 (cpu_ci.common, "NATIVE", self.root / "native")]:
            swap = patch.object(obj, name, value)
            swap.start()
            self.addCleanup(swap.stop)
        self.git("init", "-q", "..")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        self.change("../.gitmodules", '[submodule "openxla/vendor/openxla"]\n'
                                      '\tpath = openxla/vendor/openxla\n'
                                      '\turl = https://github.com/openxla/xla.git\n')
        self.git("update-index", "--add", "--cacheinfo",
                 "160000," + cpu_ci.git("rev-parse", "HEAD") + ",openxla/vendor/openxla")
        (self.root / "vendor/openxla").mkdir(parents=True)
        self.change("native/pins.json", '{"bazel_sha256": "test"}')
        self.change("native/openxla.h", "#define OX_ABI_VERSION 33\n")
        self.change("native/build-flags.json", json.dumps(["--jobs=100", "--opt"]))

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True)

    def change(self, name, contents):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
        self.git("add", name)
        self.git("commit", "-qm", "update " + name)

    def test_reuse(self):
        key = cpu_ci.fingerprint("one")
        inputs = cpu_ci.native_input_id()
        self.change("lib/openxla.ml", "(* Bindings only. *)")
        self.change("../lib/fox.ml", "(* Fox only. *)")
        self.assertEqual(inputs, cpu_ci.native_input_id())
        self.assertEqual(key, cpu_ci.fingerprint("one"))
        self.assertNotEqual(key, cpu_ci.fingerprint("two"))
        for name in ("native/openxla.cc", "native/fix.patch", "native/BUILD.bazel",
                     "native/build-flags.json", "native/pins.json", "tools/common.py",
                     "tools/prepare.py", "tools/cpu_ci.py", "tools/build.py"):
            self.change(name, "changed")
            new_inputs = cpu_ci.native_input_id()
            self.assertNotEqual(inputs, new_inputs, name)
            inputs = new_inputs
            new_key = cpu_ci.fingerprint("one")
            self.assertNotEqual(key, new_key, name)
            key = new_key
        self.git("update-index", "--add", "--cacheinfo",
                 "160000," + cpu_ci.git("rev-parse", "HEAD") + ",openxla/vendor/openxla")
        self.git("commit", "-qm", "new XLA revision")
        self.assertNotEqual(inputs, cpu_ci.native_input_id())
        self.assertNotEqual(key, cpu_ci.fingerprint("one"))

    def test_root_gitmodules(self):
        inputs = cpu_ci.native_input_id()
        path = self.root.parent / ".gitmodules"
        contents = path.read_text().replace("xla.git", "fork.git")
        path.write_text(contents)
        with self.assertRaisesRegex(SystemExit, "differ from HEAD"):
            cpu_ci.native_input_id()
        self.change("../.gitmodules", contents)
        self.assertNotEqual(inputs, cpu_ci.native_input_id())
        self.git("rm", "-q", "../.gitmodules")
        self.git("commit", "-qm", "missing submodule config")
        with self.assertRaisesRegex(SystemExit, "Missing .gitmodules"):
            cpu_ci.native_input_id()

    def test_dirty_input(self):
        key = cpu_ci.fingerprint("one")
        (self.root / "bindings.ml").touch()
        self.assertEqual(key, cpu_ci.fingerprint("one"))
        (self.root / "native/openxla.h").write_text("#define OX_ABI_VERSION 34\n")
        for staged in [False, True]:
            if staged:
                self.git("add", "native/openxla.h")
            with self.assertRaisesRegex(SystemExit, "differ from HEAD"):
                cpu_ci.fingerprint("one")

    def test_wrong_gitlink(self):
        self.git("rm", "-q", "--cached", "vendor/openxla")
        self.git("update-index", "--add", "--cacheinfo",
                 "160000," + cpu_ci.git("rev-parse", "HEAD") + ",openxla/native/other")
        (self.root / "native/other").mkdir()
        self.git("commit", "-qm", "wrong gitlink")
        with self.assertRaisesRegex(SystemExit, "Missing vendor/openxla"):
            cpu_ci.fingerprint("one")

    def test_wrong_receipt_or_bytes(self):
        path = self.root / "library"
        path.write_bytes(b"abc")
        target = {"clang": ["clang version 22"], "glibc": "2.38.0"}
        info = dict(recipe=cpu_ci.RECIPE, platform=cpu_ci.PLATFORM, image="one", abi=33,
                    build_revision=cpu_ci.git("rev-parse", "HEAD"),
                    pins={"bazel_sha256": "test"}, bazel_version="8.8.2",
                    flags=cpu_ci.flags(), native_inputs=cpu_ci.native_input_id(),
                    openxla=cpu_ci.git("rev-parse", "HEAD:openxla/vendor/openxla"), size=3,
                    sha256=cpu_ci.common.digest(path), **target)
        with patch.object(cpu_ci, "inspect_elf", return_value=target):
            self.change("../lib/fox.ml", "(* Reuse an earlier release. *)")
            cpu_ci.verify(info, path, "one")
            with self.assertRaisesRegex(SystemExit, "image"):
                cpu_ci.verify(info, path, "two")
            for field in info:
                with self.subTest(field=field), self.assertRaises(SystemExit):
                    cpu_ci.verify({**info, field: None}, path, "one")
        path.write_bytes(b"abd")
        with self.assertRaisesRegex(SystemExit, "sha256"):
            cpu_ci.verify(info, path, "one")

    def test_baseline(self):
        self.assertEqual(cpu_ci.flags(), ["--opt", "--jobs=4",
                                          "--copt=-march=x86-64-v3", "--host_copt=-march=x86-64-v3"])


if __name__ == "__main__":
    unittest.main()
