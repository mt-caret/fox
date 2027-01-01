"""Consume an immutable OCaml OpenXLA CPU release pinned in Fox."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / "opam-overlay"
OUTPUT = ROOT / "_openxla/libopenxla.so"
REPO = "mt-caret/ocaml-openxla"
RECIPE = "cpu-v1-linux-x86_64-v3"
PIN = OVERLAY / "openxla-cpu.json"


def source():
    packages = list((OVERLAY / "packages/openxla").glob("*/opam"))
    if len(packages) != 1:
        raise SystemExit("Expected one OpenXLA package in opam-overlay")
    text = packages[0].read_text()
    pin = re.search(r'src:\s*"https://codeload\.github\.com/mt-caret/ocaml-openxla/tar\.gz/'
                    r'([0-9a-f]{40})"', text)
    digest = re.search(r'checksum:\s*"sha256=([0-9a-f]{64})"', text)
    if not pin or not digest:
        raise SystemExit(f"Expected a revision and source checksum in {packages[0]}")
    return pin[1], digest[1]


def positive(value):
    return type(value) is int and value > 0


def is_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def request(url, path):
    subprocess.run(["curl", "-q", "--proto", "=https", "--fail", "--location",
                    "--retry", "3", "--silent", "--show-error", "-o", path, url], check=True)


def download(url, path, expected):
    if not is_digest(expected):
        raise SystemExit(f"Missing SHA-256 for {path.name}")
    request(url, path)
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    if sha.hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch for {path.name}")


def version(text):
    if not isinstance(text, str) or not re.fullmatch(r"[0-9]+\.[0-9]+(\.[0-9]+)?", text):
        raise SystemExit("Invalid glibc version")
    return (tuple(map(int, text.split("."))) + (0,))[:3]


def supported():
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        return None
    loader = Path("/lib64/ld-linux-x86-64.so.2")
    if not loader.exists():
        return None
    result = subprocess.run([loader, "--help"], text=True, capture_output=True,
                            env={**os.environ, "LC_ALL": "C"})
    if result.returncode or "x86-64-v3 (supported, searched)" not in result.stdout:
        return None
    return version(os.confstr("CS_GNU_LIBC_VERSION").split()[1])


def tag(pin):
    return f"{RECIPE}-abi{pin['abi']}-{pin['revision']}"


def asset(pin, name):
    return f"https://github.com/{REPO}/releases/download/{tag(pin)}/{name}"


def manifest(work, pin):
    path = work / "manifest.json"
    download(asset(pin, path.name), path, pin["manifest_sha256"])
    result = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise SystemExit("Expected a CPU manifest object")
    for field, expected in (("revision", pin["revision"]), ("abi", pin["abi"]),
                            ("recipe", RECIPE), ("platform", "ubuntu-24.04")):
        if type(result.get(field)) is not type(expected) or result[field] != expected:
            raise SystemExit(f"Unexpected CPU package {field}")
    if not positive(result.get("size")):
        raise SystemExit("Invalid CPU library size")
    if not is_digest(result.get("sha256")):
        raise SystemExit("Missing CPU library SHA-256")
    version(result.get("glibc"))
    return result


def check_abi(library, pin):
    # The table starts with size_t size. The OCaml loader checks this again at use.
    get = ctypes.CDLL(str(library)).ocaml_openxla_get_api
    get.argtypes = [ctypes.c_int]
    get.restype = ctypes.POINTER(ctypes.c_size_t)
    table = get(pin["abi"])
    if not table or table.contents.value != pin["api_size"]:
        raise SystemExit("OpenXLA backend ABI mismatch")


def fetch():
    if not PIN.exists():
        print("No CPU release pinned for this checkout", file=sys.stderr)
        return False
    pin = json.loads(PIN.read_bytes())
    revision, digest = source()
    if (not isinstance(pin, dict) or not positive(pin.get("abi")) or pin["abi"] > 2**31 - 1
            or not positive(pin.get("api_size")) or not is_digest(pin.get("manifest_sha256"))):
        raise SystemExit(f"Invalid CPU pin in {PIN.name}")
    if pin.get("revision") != revision or pin.get("source_sha256") != digest:
        raise SystemExit(f"Update or remove stale {PIN.name} after changing the source pin")
    glibc = supported()
    if not glibc:
        print("Host does not advertise x86-64-v3 with glibc", file=sys.stderr)
        return False
    OUTPUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        work = Path(tmp)
        info = manifest(work, pin)
        if glibc < version(info["glibc"]):
            print("The release requires a newer glibc", file=sys.stderr)
            return False
        library = work / OUTPUT.name
        download(asset(pin, library.name), library, info["sha256"])
        if library.stat().st_size != info["size"]:
            raise SystemExit("CPU library size mismatch")
        check_abi(library, pin)
        library.replace(OUTPUT)
    print(f"Verified {OUTPUT} from {tag(pin)}")
    return True


def header_abi(work, revision, digest):
    # Only the maintainer updating the lock needs a C compiler and source archive.
    archive = work / "source.tar.gz"
    download(f"https://codeload.github.com/{REPO}/tar.gz/{revision}", archive, digest)
    with tarfile.open(archive) as tar:
        name = f"ocaml-openxla-{revision}/native/openxla.h"
        (work / "openxla.h").write_bytes(tar.extractfile(name).read())
    probe = work / "size"
    subprocess.run(["cc", "-x", "c", "-", "-o", probe], cwd=work, check=True, text=True,
                   input='#include "openxla.h"\n#include <stdio.h>\n'
                         'int main(void) { printf("%d %zu", OX_ABI_VERSION, sizeof(ox_api)); }\n')
    return map(int, subprocess.check_output([probe]).split())


def release_asset(release, name):
    assets = release.get("assets")
    if not isinstance(assets, list) or not all(isinstance(a, dict) for a in assets):
        raise SystemExit("Missing CPU release assets")
    matches = [a for a in assets if a.get("name") == name]
    if len(matches) != 1:
        raise SystemExit(f"Expected one CPU release asset named {name}")
    asset = matches[0]
    digest = asset.get("digest")
    if (asset.get("state") != "uploaded" or not positive(asset.get("size"))
            or not isinstance(digest, str) or not re.fullmatch("sha256:[0-9a-f]{64}", digest)):
        raise SystemExit(f"Invalid CPU release asset {name}")
    return digest.removeprefix("sha256:"), asset["size"]


def pin_release(work):
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("Generate CPU pins on Linux x86-64")
    revision, digest = source()
    abi, size = header_abi(work, revision, digest)
    pin = dict(revision=revision, source_sha256=digest, abi=abi, api_size=size)
    path = work / "release.json"
    request(f"https://api.github.com/repos/{REPO}/releases/tags/{tag(pin)}", path)
    release = json.loads(path.read_bytes())
    if (not isinstance(release, dict) or release.get("immutable") is not True
            or release.get("draft") is not False or release.get("tag_name") != tag(pin)
            or release.get("target_commitish") != revision):
        raise SystemExit("Expected an immutable CPU release for the pinned revision")
    pin["manifest_sha256"], manifest_size = release_asset(release, "manifest.json")
    library = release_asset(release, OUTPUT.name)
    info = manifest(work, pin)
    if (work / "manifest.json").stat().st_size != manifest_size:
        raise SystemExit("CPU manifest size does not match GitHub")
    if library != (info["sha256"], info["size"]):
        raise SystemExit("CPU library digest or size does not match GitHub")
    PIN.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
    print(f"Pinned {tag(pin)} in {PIN}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pin", "fetch"])
    if parser.parse_args().command == "pin":
        with tempfile.TemporaryDirectory() as tmp:
            pin_release(Path(tmp))
    elif not fetch():
        sys.exit(3)
