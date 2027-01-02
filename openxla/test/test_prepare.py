"""Fast regression tests for the portability bugs found during the experiment."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).absolute().parent.parent / "tools"))
from common import copy_source, dependency_digest, digest, host_platform, manifest, overlay_cuda
from prepare import build_cpu_online, prepare_bazel, relocate_vendor_links


class SourceTests(unittest.TestCase):
    def test_online_build_uses_local_sources_in_a_disposable_checkout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkout = root / "xla"
            native = root / "native"
            checkout.mkdir()
            native.mkdir()
            (checkout / ".git").write_text("checkout metadata")
            (native / "coordinator.patch").write_text(
                "--- a/input\n+++ b/input\n@@ -1 +1 @@\n-base\n+patched\n")
            (checkout / "input").write_text("base\n")
            for name in ("BUILD.bazel", "openxla.cc", "openxla.h"):
                (native / name).write_text("local edit")

            def bazel(path, pins):
                self.assertEqual(pins, {"version": "pinned"})
                path.write_text("""#!/bin/sh
set -eu
test ! -e .git
test "$(cat input)" = patched
test "$(cat ocaml_openxla/openxla.cc)" = "local edit"
mkdir -p bazel-bin/adapter
printf '%s\n' "$@" > bazel-bin/adapter/libopenxla.so
""")

            output = root / "out" / "libopenxla.so"
            config = {"pins": {"version": "pinned"}, "target": "//adapter:libopenxla.so"}
            with patch("common.OPENXLA", checkout), patch("common.NATIVE", native), \
                    patch("prepare.prepare_bazel", bazel):
                build_cpu_online(output, config, flags=["--jobs=3"], cache=root / "cache")
            args = output.read_text().splitlines()
            self.assertIn("--jobs=3", args)
            self.assertIn(f"--disk_cache={root / 'cache'}", args)
            self.assertEqual(args[-1], config["target"])
            self.assertEqual((checkout / "input").read_text(), "base\n")
            self.assertFalse((checkout / "ocaml_openxla").exists())

    def test_patch_change_invalidates_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary)
            llvm = checkout / "third_party" / "llvm"
            llvm.mkdir(parents=True)
            with patch("common.OPENXLA", checkout):
                (llvm / "fix.patch").write_text("first")
                original = dependency_digest()
                (llvm / ".github").mkdir()
                (llvm / ".github" / "workflow").write_text("ignored")
                self.assertEqual(original, dependency_digest())
                (llvm / "fix.patch").write_text("second")
                self.assertNotEqual(original, dependency_digest())

    def test_cuda_override_on_read_only_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkout = root / "checkout"
            checkout.mkdir()
            module = checkout / "MODULE.bazel"
            text = 'archive_override(\n    module_name = "rules_ml_toolchain",\n)\n'
            module.write_text(text)
            module.chmod(0o444)
            metadata = root / "cudnn-redist.patch"
            metadata.write_text("metadata patch")
            metadata.chmod(0o444)
            source = root / "work"
            with patch("common.OPENXLA", checkout), patch("common.NATIVE", root):
                # Repeat preparation in the same work directory.
                for _ in range(2):
                    copy_source(source)
                    overlay_cuda(source)
            self.assertEqual(module.read_text(), text)
            self.assertIn('"//:cudnn-redist.patch"', (source / "MODULE.bazel").read_text())
            self.assertEqual((source / "cudnn-redist.patch").read_text(), "metadata patch")

    def test_reuse_verified_bazel(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            installed = work / "installed"
            installed.write_bytes(b"pinned binary")
            dest = work / "bazel"
            with patch("prepare.shutil.which", return_value=str(installed)), \
                    patch("prepare.run") as run:
                prepare_bazel(dest, {"bazel_sha256": digest(installed)})
                run.assert_not_called()
            self.assertEqual(dest.read_bytes(), installed.read_bytes())

    def test_platform_manifest_and_bazel_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkout = root / "xla"
            native = root / "native"
            (checkout / "third_party").mkdir(parents=True)
            native.mkdir()
            (checkout / ".bazelversion").write_text("8.8.2\n")
            (checkout / "MODULE.bazel").write_text("module(name = \"xla\")\n")
            (native / "BUILD.bazel").write_text("# build\n")
            (native / "build-flags.json").write_text('["--jobs=4"]')
            (native / "macos-flags.json").write_text('["--config=macos_arm64"]')
            (native / "pins.json").write_text(
                '{"bazel_sha256":{"darwin-arm64":"mac-sha","linux-x86_64":"linux-sha"}}')
            with patch("common.OPENXLA", checkout), patch("common.NATIVE", native):
                with patch("common.platform.system", return_value="Darwin"), \
                        patch("common.platform.machine", return_value="arm64"):
                    self.assertEqual(host_platform(), "darwin-arm64")
                    mac = manifest(cuda=False)
                    self.assertEqual(mac["flags"], ["--jobs=4", "--config=macos_arm64"])
                    self.assertEqual(mac["pins"]["bazel_sha256"], "mac-sha")
                    self.assertEqual(mac["pins"]["platform"], "darwin-arm64")
                    with self.assertRaisesRegex(SystemExit, "Linux x86-64"):
                        manifest(cuda=True)
                with patch("common.platform.system", return_value="Linux"), \
                        patch("common.platform.machine", return_value="x86_64"):
                    self.assertEqual(host_platform(), "linux-x86_64")
                    linux = manifest(cuda=False)
                    self.assertEqual(linux["flags"], ["--jobs=4"])
                    self.assertEqual(linux["pins"]["bazel_sha256"], "linux-sha")
                with patch("common.platform.system", return_value="Darwin"), \
                        patch("common.platform.machine", return_value="x86_64"):
                    with self.assertRaisesRegex(SystemExit, "Linux x86-64 or macOS arm64"):
                        host_platform()

            dest = root / "bazel"
            payload = b"darwin bazel binary"

            def fake_curl(cmd, **_kwargs):
                self.assertIn("bazel-8.8.2-darwin-arm64", cmd[-1])
                Path(cmd[cmd.index("--output") + 1]).write_bytes(payload)

            with patch("prepare.shutil.which", return_value=None), \
                    patch("prepare.run", side_effect=fake_curl):
                prepare_bazel(dest, {
                    "bazel_version": "8.8.2",
                    "platform": "darwin-arm64",
                    "bazel_sha256": hashlib.sha256(payload).hexdigest(),
                })
            self.assertEqual(dest.read_bytes(), payload)

    def test_copy_source_preserves_prepared_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            checkout, work = parent / "checkout", parent / "work"
            checkout.mkdir()
            work.mkdir()
            (checkout / ".git").write_text("gitdir: elsewhere")
            (checkout / ".bazelrc").write_text("options")
            (checkout / "bazel-bin").symlink_to(parent / "missing")
            (checkout / "MODULE.bazel.lock").write_text("unrelated")
            (work / "MODULE.bazel.lock").write_text("prepared")
            with patch("common.OPENXLA", checkout):
                copy_source(work)
            self.assertEqual((work / "MODULE.bazel.lock").read_text(), "prepared")
            self.assertEqual((work / ".bazelrc").read_text(), "options")
            self.assertFalse((work / ".git").exists())
            self.assertFalse(os.path.lexists(work / "bazel-bin"))


class VendorRelocationTests(unittest.TestCase):
    def test_main_repo_link_survives_move(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            work = parent / "original"
            source = work / "xla"
            vendor = work / "vendor"
            source.mkdir(parents=True)
            vendor.mkdir()
            (source / "BUILD").write_text("source input\n")
            (vendor / "BUILD").symlink_to(source / "BUILD")
            (vendor / "bazel-external").symlink_to(work / "old-output-base")
            relocate_vendor_links(work)
            moved = parent / "moved"
            work.rename(moved)
            self.assertEqual((moved / "vendor/BUILD").read_text(), "source input\n")
            self.assertFalse(os.path.lexists(moved / "vendor/bazel-external"))

    def test_python_bytecode_cache_is_disposable(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            (work / "vendor").mkdir()
            cache = work / "vendor/__pycache__"
            cache.symlink_to("/tmp/rules_python_pycache/example/__pycache__")
            relocate_vendor_links(work)
            self.assertFalse(cache.is_symlink())
            self.assertTrue(cache.is_dir())

    def test_unknown_absolute_link_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            (work / "vendor").mkdir()
            (work / "vendor/input").symlink_to("/undeclared/source")
            with self.assertRaisesRegex(SystemExit, "Non-portable vendor link"):
                relocate_vendor_links(work)


if __name__ == "__main__":
    unittest.main()
