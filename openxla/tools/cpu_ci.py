#!/usr/bin/env python3
"""Build and check the Linux CPU package used by binding CI."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import common
from prepare import prepare_bazel

ROOT = common.ROOT
PACKAGE = ROOT / "ci-inputs"
LIBRARY = "libopenxla.so"
RECIPE = "cpu-v1-linux-x86_64-v3"
PLATFORM = "ubuntu-24.04"
# Git records the gitlink even when CI has not yet populated the submodule.
INPUTS = ("native", "vendor/openxla", "../.gitmodules", "tools/cpu_ci.py",
          "tools/build.py", "tools/common.py", "tools/prepare.py")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


class DirtyInputs(SystemExit):
    pass


def ensure_clean_inputs():
    if git("status", "--porcelain", "--ignore-submodules=none", "--", *INPUTS):
        raise DirtyInputs("Native build inputs differ from HEAD")


def native_input_id(revision="HEAD"):
    """Identify the adapter sources shared by CI and pinned Fox releases."""
    ensure_clean_inputs()
    records = git("ls-tree", "-rz", revision, "--", *INPUTS)
    if not any(re.fullmatch(r"160000 commit [0-9a-f]{40}\tvendor/openxla", entry)
               for entry in records.split("\0")):
        raise SystemExit("Missing vendor/openxla gitlink")
    if not any(entry.endswith("\t../.gitmodules") for entry in records.split("\0")):
        raise SystemExit("Missing .gitmodules at the repository root")
    return hashlib.sha256("\0".join([RECIPE, PLATFORM, records]).encode()).hexdigest()


def fingerprint(image):
    # Each runner image has its own build cache even when the sources match.
    return hashlib.sha256(f"{native_input_id()}\0{image}".encode()).hexdigest()


def xla_revision():
    # Git's HEAD:path normally starts at the repository root.
    return git("rev-parse", "HEAD:./vendor/openxla")


def abi():
    header = (common.NATIVE / "openxla.h").read_text()
    return int(re.search(r"^#define OX_ABI_VERSION (\d+)$", header, re.M)[1])


def flags():
    return [s for s in common.read_json("build-flags.json") if not s.startswith("--jobs=")] + [
        "--jobs=4", "--copt=-march=x86-64-v3", "--host_copt=-march=x86-64-v3",
    ]


def inspect_elf(library):
    def read(*args):
        return subprocess.check_output(["readelf", *args, library], text=True,
                                       env={**os.environ, "LC_ALL": "C"})

    with library.open("rb") as stream:
        prefix = stream.read(6)
    if prefix != b"\x7fELF\x02\x01":
        raise SystemExit("Expected a 64-bit little-endian ELF file")
    if "Advanced Micro Devices X86-64" not in read("-h"):
        raise SystemExit("Expected an x86-64 CPU adapter")
    comments = read("-p", ".comment")
    compilers = sorted(set(re.findall(r"clang version [^\n]+", comments)))
    versions = re.findall(r"\bGLIBC_(\d+)\.(\d+)(?:\.(\d+))?\b", read("-VW"))
    if not compilers or not versions:
        raise SystemExit("Cannot identify the compiler or glibc version")
    minimum = max(tuple(int(n or 0) for n in v) for v in versions)
    return {"clang": compilers, "glibc": ".".join(map(str, minimum))}


def build(image):
    if git("-C", "vendor/openxla", "rev-parse", "HEAD") != xla_revision():
        raise SystemExit("Expected the pinned vendor/openxla checkout")
    ensure_clean_inputs()
    config = common.manifest(cuda=False)
    with tempfile.TemporaryDirectory(prefix="openxla-cpu-") as tmp:
        work = Path(tmp)
        source = work / "xla"
        common.copy_source(source)
        common.overlay_adapter(source)
        bazel = work / "bazel"
        prepare_bazel(bazel, config["pins"])
        bazel.chmod(0o755)
        cache = ROOT / "_bazel"
        cache.mkdir(exist_ok=True)
        common.run([str(bazel), "--batch", "--nosystem_rc", "--nohome_rc",
                    f"--output_user_root={work}/state", "build", "--repository_cache=",
                    "--repo_contents_cache=", f"--disk_cache={cache}", *flags(), config["target"]],
                   cwd=source, env=common.environment(work))
        package, name = config["target"].removeprefix("//").split(":")
        PACKAGE.mkdir(exist_ok=True)
        library = PACKAGE / LIBRARY
        shutil.copy2(source / "bazel-bin" / package / name, library)
        metadata = dict(recipe=RECIPE, platform=PLATFORM, image=image, abi=abi(),
                        native_inputs=native_input_id(), openxla=xla_revision(),
                        build_revision=git("rev-parse", "HEAD"), flags=flags(), pins=common.read_json("pins.json"),
                        bazel_version=config["pins"]["bazel_version"],
                        sha256=common.digest(library), size=library.stat().st_size, **inspect_elf(library))
        (PACKAGE / "build.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def verify(metadata, library, image):
    # The original build may come from a cache for a different binding revision.
    # Its native inputs, including the exact XLA gitlink, must still match.
    if not re.fullmatch(r"[0-9a-f]{40}", str(metadata.get("build_revision", ""))):
        raise SystemExit("Wrong build_revision in CPU adapter package")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", str(metadata.get("bazel_version", ""))):
        raise SystemExit("Wrong bazel_version in CPU adapter package")
    expected = dict(recipe=RECIPE, platform=PLATFORM, image=image, abi=abi(),
                    pins=common.read_json("pins.json"),
                    native_inputs=native_input_id(), openxla=xla_revision(),
                    flags=flags(), size=library.stat().st_size, sha256=common.digest(library))
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise SystemExit(f"Wrong {key} in CPU adapter package")
    for key, value in inspect_elf(library).items():
        if metadata.get(key) != value:
            raise SystemExit(f"Wrong {key} in CPU adapter package")


def main():
    common.require_platform()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["key", "build", "check", "package"])
    parser.add_argument("--image", default=os.environ.get("ImageVersion"))
    args = parser.parse_args()
    if not args.image:
        parser.error("Pass the exact runner --image revision or set ImageVersion")
    if args.command == "key":
        print(fingerprint(args.image))
    elif args.command == "build":
        build(args.image)
    else:
        key = "build" if args.command == "package" else "manifest"
        manifest = json.loads((PACKAGE / f"{key}.json").read_text())
        verify(manifest, PACKAGE / LIBRARY, args.image)
        revision = git("rev-parse", "HEAD")
        if args.command == "package":
            # Reuse a binary only after checking the exact native build inputs.
            manifest["revision"] = revision
            receipt = PACKAGE / "manifest.json"
            receipt.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            print(f"Manifest SHA256 {common.digest(receipt)}")
        elif manifest.get("revision") != revision:
            raise SystemExit("Wrong binding revision in CPU adapter package")
        print(f"{revision} ABI {abi()} SHA256 {manifest['sha256']}")


if __name__ == "__main__":
    main()
