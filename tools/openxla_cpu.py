"""Consume an immutable OCaml OpenXLA CPU release pinned in Fox."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "openxla" / "tools"))
import cpu_ci
import publish_cpu

OUTPUT = cpu_ci.PACKAGE / cpu_ci.LIBRARY
PIN = cpu_ci.ROOT / "cpu-release.json"


def is_revision(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{40}", value) is not None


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
    if cpu_ci.common.digest(path) != expected:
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
    return f"{cpu_ci.RECIPE}-abi{pin['abi']}-{pin['revision']}"


def asset(pin, name):
    return f"https://github.com/{publish_cpu.REPO}/releases/download/{tag(pin)}/{name}"


def manifest(work, pin):
    path = work / "manifest.json"
    download(asset(pin, path.name), path, pin["manifest_sha256"])
    return read_manifest(path, pin)


def read_manifest(path, pin):
    result = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise SystemExit("Expected a CPU manifest object")
    for field, expected in (("revision", pin["revision"]), ("abi", pin["abi"]),
                            ("recipe", cpu_ci.RECIPE), ("platform", cpu_ci.PLATFORM),
                            ("native_inputs", pin["native_inputs"]),
                            ("openxla", cpu_ci.xla_revision())):
        if type(result.get(field)) is not type(expected) or result[field] != expected:
            raise SystemExit(f"Unexpected CPU package {field}")
    if not is_revision(result.get("build_revision")):
        raise SystemExit("Invalid CPU build_revision")
    if not isinstance(result.get("image"), str) or not result["image"]:
        raise SystemExit("Invalid CPU build image")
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


def compatible_pin():
    if not PIN.exists():
        print("No CPU release pinned for this checkout", file=sys.stderr)
        return None
    pin = json.loads(PIN.read_bytes())
    if (not isinstance(pin, dict) or not positive(pin.get("abi")) or pin["abi"] > 2**31 - 1
            or not positive(pin.get("api_size")) or not is_digest(pin.get("manifest_sha256"))
            or not is_digest(pin.get("native_inputs")) or not is_revision(pin.get("revision"))):
        raise SystemExit(f"Invalid CPU pin in {PIN.name}")
    # Fetching needs only HEAD, including on a shallow CI checkout. Pinning
    # checks the published ancestor while the full Git history is available.
    try:
        inputs = cpu_ci.native_input_id()
    except cpu_ci.DirtyInputs as exc:
        print(exc, file=sys.stderr)
        return None
    if pin["native_inputs"] != inputs:
        print(f"Stale {PIN.name} for these native inputs", file=sys.stderr)
        return None
    if pin["abi"] != cpu_ci.abi():
        raise SystemExit("CPU pin ABI does not match the native header")
    glibc = supported()
    if not glibc:
        print("Host does not advertise x86-64-v3 with glibc", file=sys.stderr)
        return None
    return pin, glibc


def fetch(*, ci=False):
    candidate = compatible_pin()
    if candidate is None:
        return False
    pin, glibc = candidate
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
        if ci:
            cpu_ci.verify(info, library, info["image"])
        check_abi(library, pin)
        library.replace(OUTPUT)
        if ci:
            # Preserve the exact published receipt. Only a source build can
            # produce build.json or be packaged against a new Fox revision.
            (work / "manifest.json").replace(OUTPUT.with_name(publish_cpu.RELEASE_MANIFEST))
    print(f"Verified {OUTPUT} from {tag(pin)}")
    return True


def check_release():
    """Verify a CI handoff against this checkout without network access."""
    candidate = compatible_pin()
    if candidate is None:
        raise SystemExit("Expected a matching CPU release pin on this runner")
    pin, glibc = candidate
    receipt = OUTPUT.with_name(publish_cpu.RELEASE_MANIFEST)
    if any(not p.is_file() or p.is_symlink() for p in (receipt, OUTPUT)):
        raise SystemExit("Expected two regular files from the CPU job")
    if cpu_ci.common.digest(receipt) != pin["manifest_sha256"]:
        raise SystemExit("SHA-256 mismatch for the pinned CPU manifest")
    info = read_manifest(receipt, pin)
    if glibc < version(info["glibc"]):
        raise SystemExit("The release requires a newer glibc")
    cpu_ci.verify(info, OUTPUT, info["image"])
    check_abi(OUTPUT, pin)
    print(f"Verified {tag(pin)} built at {info['build_revision']} on image {info['image']}")


def header_abi(work):
    # Only the maintainer generating the pin needs a C compiler.
    probe = work / "size"
    subprocess.run(["cc", "-I", cpu_ci.common.NATIVE, "-x", "c", "-", "-o", probe],
                   cwd=work, check=True, text=True,
                   input='#include <openxla.h>\n#include <stdio.h>\n'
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


def pin_release(work, revision="HEAD"):
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("Generate CPU pins on Linux x86-64")
    try:
        revision = cpu_ci.git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
        cpu_ci.git("merge-base", "--is-ancestor", revision, "HEAD")
    except subprocess.CalledProcessError:
        raise SystemExit("Expected HEAD or an ancestor of this checkout") from None
    inputs = cpu_ci.native_input_id()
    if inputs != cpu_ci.native_input_id(revision):
        raise SystemExit("The requested revision has different native inputs")
    abi, size = header_abi(work)
    pin = dict(revision=revision, native_inputs=inputs, abi=abi, api_size=size)
    path = work / "release.json"
    api = f"https://api.github.com/repos/{publish_cpu.REPO}"
    request(f"{api}/releases/tags/{tag(pin)}", path)
    release = json.loads(path.read_bytes())
    if (not isinstance(release, dict) or release.get("immutable") is not True
            or release.get("draft") is not False or release.get("tag_name") != tag(pin)
            or release.get("prerelease") is not True or release.get("target_commitish") != revision):
        raise SystemExit("Expected an immutable CPU release for the pinned revision")
    ref = work / "ref.json"
    request(f"{api}/git/ref/tags/{tag(pin)}", ref)
    target = json.loads(ref.read_bytes())
    obj = target.get("object") if isinstance(target, dict) else None
    if not isinstance(obj, dict) or obj.get("type") != "commit" or obj.get("sha") != revision:
        raise SystemExit("CPU release tag does not name the requested commit")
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
    commands = parser.add_subparsers(dest="command", required=True)
    pin = commands.add_parser("pin")
    pin.add_argument("--revision", default="HEAD", help="Published ancestor to pin (default HEAD)")
    fetch_cmd = commands.add_parser("fetch")
    fetch_cmd.add_argument("--ci", action="store_true", help="Check the ELF and save the release receipt")
    commands.add_parser("check-release", help="Verify a release downloaded by the CPU job")
    args = parser.parse_args()
    if args.command == "pin":
        with tempfile.TemporaryDirectory() as tmp:
            pin_release(Path(tmp), args.revision)
    elif args.command == "check-release":
        check_release()
    elif not fetch(ci=args.ci):
        sys.exit(3)
