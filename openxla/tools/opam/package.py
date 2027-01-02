"""Stage a reproducible bindings-only source archive in the locked developer switch."""
import argparse
import gzip
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = ROOT / "_build" / "default"


def stage(dest, version):
    for name in ("dune-project", "openxla.opam.template", "lib/dune", "test/dune", "test/smoke.ml"):
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / "package" / name, dest / name)
    with (dest / "dune-project").open("a") as project:
        project.write(f"\n(version {version})\n")
    for source in ("LICENSE", "lib/interop.h", "lib/openxla.mli", "lib/raw.mli"):
        shutil.copyfile(ROOT / source, dest / source)
    lib = dest / "lib"
    shutil.copyfile(ROOT / "native/openxla.h", lib / "openxla.h")
    shutil.copyfile(BUILD / "lib/raw_stubs.c", lib / "raw_stubs.c")
    # Keep raw.ml's basename, which determines C symbols. Omit the development
    # module timer so the generated library needs only Base at runtime.
    for name in ("raw.ml", "openxla.ml"):
        expanded = subprocess.check_output(
            [BUILD / "tools/opam/expand.exe", "-dont-apply", "module_timer", "-impl", name],
            cwd=ROOT / "lib")
        (lib / name).write_bytes(expanded)
    subprocess.run(["dune", "build", "--root", ".", "openxla.opam"], cwd=dest, check=True)
    subprocess.run(["opam", "lint", "openxla.opam"], cwd=dest, check=True)


def archive(dest, output):
    with output.open("wb") as out, gzip.GzipFile(
        filename="", fileobj=out, mode="wb", mtime=0
    ) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
        for path in sorted(dest.rglob("*")):
            relative = path.relative_to(dest)
            if relative.parts[0] == "_build" or not path.is_file():
                continue
            info = tarfile.TarInfo(f"{dest.name}/{relative.as_posix()}")
            info.size = path.stat().st_size
            with path.open("rb") as src:
                tar.addfile(info, src)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="opam version, for example 0.0.0~probe")
    version = parser.parse_args().version
    if not re.fullmatch(r"[0-9][a-zA-Z0-9.~+_-]*", version):
        parser.error("expected an opam version starting with a digit")
    subprocess.run(["dune", "build", "--root", ".", "tools/opam/expand.exe", "lib/raw_stubs.c"],
                   cwd=ROOT, check=True)
    name = "openxla-" + version
    output = ROOT / "_build" / (name + ".tar.gz")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / name
        stage(dest, version)
        archive(dest, output)
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output)


if __name__ == "__main__":
    main()
