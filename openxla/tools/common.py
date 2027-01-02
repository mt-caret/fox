"""Shared configuration for the Linux x86-64 and macOS arm64 build drivers."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

# Do not resolve symlinks: Dune's symlink sandbox must remain the working root.
ROOT = Path(__file__).absolute().parent.parent
NATIVE = ROOT / "native"
OPENXLA = ROOT / "vendor" / "openxla"
TARGET = "//ocaml_openxla:libopenxla.so"
CUDA_TARGET = "//xla/pjrt/c:pjrt_c_api_gpu_plugin.so"


def read_json(name):
    return json.loads((NATIVE / name).read_text())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


SUPPORTED_PLATFORMS = {
    ("Linux", "x86_64"): "linux-x86_64",
    ("Darwin", "arm64"): "darwin-arm64",
}


def host_platform():
    key = SUPPORTED_PLATFORMS.get((platform.system(), platform.machine()))
    if key is None:
        raise SystemExit("This build currently requires Linux x86-64 or macOS arm64.")
    return key


def require_platform():
    return host_platform()


def require_linux_x86_64():
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("This command currently requires Linux x86-64.")


def bazel_sha256(pins, target=None):
    expected = pins["bazel_sha256"]
    if isinstance(expected, dict):
        key = target or host_platform()
        if key not in expected:
            raise SystemExit(f"No pinned Bazel SHA-256 for {key}.")
        return expected[key]
    return expected


def environment(work):
    # Keep both phases independent of user Bazel, Python and compiler settings.
    for name in ("home", "tmp"):
        (work / name).mkdir(parents=True, exist_ok=True)
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(work / "home"),
        "TMPDIR": str(work / "tmp"),
        "USER": str(os.getuid()),
        "LANG": "C.UTF-8",
    }


def dependency_digest():
    """Include upstream Bazel configuration, dependency rules and patches."""
    paths = [*OPENXLA.glob("*.bazelrc"), *OPENXLA.glob("workspace*.bzl"),
             *OPENXLA.glob("requirements_lock*.txt"),
             *(OPENXLA / "third_party").rglob("*")]
    h = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(OPENXLA)
        # Dune omits dot-directories such as third_party/tsl/.github.
        if path.is_file() and not any(p.startswith(".") for p in relative.parts[:-1]):
            h.update(relative.as_posix().encode() + b"\0")
            h.update(bytes.fromhex(digest(path)))
    return h.hexdigest()


def manifest(cuda):
    target = host_platform()
    if cuda and target != "linux-x86_64":
        raise SystemExit("CUDA builds currently require Linux x86-64.")
    if not (OPENXLA / ".bazelversion").is_file():
        raise SystemExit("Run git submodule update --init vendor/openxla first.")
    flags = read_json("build-flags.json")
    if target == "darwin-arm64":
        flags += read_json("macos-flags.json")
    if cuda:
        flags += read_json("cuda-flags.json")
    pins = read_json("pins.json")
    pins["bazel_sha256"] = bazel_sha256(pins, target)
    pins["platform"] = target
    pins["bazel_version"] = (OPENXLA / ".bazelversion").read_text().strip()
    pins["module_sha256"] = digest(OPENXLA / "MODULE.bazel")
    result = {"pins": pins, "flags": flags,
              "dependencies_sha256": dependency_digest(),
              "target": CUDA_TARGET if cuda else TARGET}
    if cuda:
        result["cudnn_redist_sha256"] = digest(NATIVE / "cudnn-redist.patch")
    else:
        result["build_file_sha256"] = digest(NATIVE / "BUILD.bazel")
    return result


def bazel_command(bazel, work, command, config):
    return [str(bazel), "--batch", "--nosystem_rc", "--nohome_rc",
            "--output_user_root=" + str(work / "bazel-state"), command,
            "--vendor_dir=" + str(work / "vendor"),
            *config["flags"]]


def run(command, **kwargs):
    print("Running:", " ".join(map(str, command)), flush=True)
    subprocess.run(command, check=True, **kwargs)


def copy_source(source):
    # Bazel creates output links and a module lockfile. Keep the submodule
    # and Dune's read-only inputs untouched.
    shutil.copytree(OPENXLA, source, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".git", "bazel-*", "MODULE.bazel.lock"))


def overlay_cuda(source):
    # The pinned rules_ml_toolchain predates cuDNN 9.29. Teach Bazel about
    # the same NVIDIA redistribution in the vendor and offline builds.
    module = source / "MODULE.bazel"
    text = module.read_text()
    anchor = '    module_name = "rules_ml_toolchain",'
    if text.count(anchor) != 1:
        raise SystemExit("Expected one rules_ml_toolchain archive override")
    # Reusing the preparation directory can leave a read-only patch here.
    metadata = source / "cudnn-redist.patch"
    metadata.unlink(missing_ok=True)
    shutil.copy2(NATIVE / metadata.name, metadata)
    override = anchor + '\n    patches = ["//:cudnn-redist.patch"],\n    patch_strip = 1,'
    # Dune stages read-only inputs. Replace the module in this private copy.
    module.unlink()
    module.write_text(text.replace(anchor, override))


def overlay_adapter(source):
    # Both Dune's offline build and Fox's online build use this adapter.
    run(["patch", "--batch", "--forward", "-p1", "--fuzz=0",
         "-i", str(NATIVE / "coordinator.patch")], cwd=source)
    destination = source / "ocaml_openxla"
    destination.mkdir(exist_ok=True)
    for name in ("BUILD.bazel", "openxla.cc", "openxla.h"):
        shutil.copy2(NATIVE / name, destination / name)
