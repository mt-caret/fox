#!/usr/bin/env python3
"""Network-enabled preparation; never invoked implicitly by dune build."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from common import (OPENXLA, ROOT, bazel_command, bazel_sha256, copy_source, digest,
                    environment, host_platform, manifest, overlay_adapter, overlay_cuda,
                    require_linux_x86_64, run)


def relocate_vendor_links(work):
    """Bazel rewrites external-repo links but not links into the main repo."""
    vendor = work / "vendor"
    (vendor / "bazel-external").unlink(missing_ok=True)
    for directory, dirs, files in os.walk(vendor):
        for name in dirs + files:
            path = Path(directory) / name
            if not path.is_symlink():
                continue
            target = Path(os.readlink(path))
            if not target.is_absolute():
                continue
            if name == "__pycache__" and target.is_relative_to("/tmp/rules_python_pycache"):
                # rules_python puts disposable bytecode outside the repository.
                # No bytecode is a source input; give the build its own directory.
                path.unlink()
                path.mkdir()
                continue
            if not (target.is_relative_to(work / "xla") or
                    target.is_relative_to(vendor)):
                raise SystemExit(f"Non-portable vendor link: {path} -> {target}")
            path.unlink()
            path.symlink_to(os.path.relpath(target, path.parent))


def prepare_bazel(destination, pins):
    target = pins.get("platform")
    expected = bazel_sha256(pins, target)
    if destination.is_file() and digest(destination) == expected:
        return
    installed = shutil.which("bazel")
    if installed and digest(installed) == expected:
        shutil.copyfile(installed, destination)
        return
    version = pins["bazel_version"]
    target = target or host_platform()
    url = f"https://releases.bazel.build/{version}/release/bazel-{version}-{target}"
    temporary = destination.with_suffix(".download")
    run(["curl", "--fail", "--location", "--retry", "2",
         "--output", str(temporary), url])
    if digest(temporary) != expected:
        temporary.unlink()
        raise SystemExit("Checksum mismatch for " + url)
    temporary.replace(destination)


def submodule_revision():
    if not (OPENXLA / ".bazelversion").is_file():
        run(["git", "submodule", "update", "--init", "vendor/openxla"], cwd=ROOT)
    def revision(path, ref):
        return subprocess.check_output(["git", "rev-parse", ref], cwd=path, text=True).strip()
    commit = revision(ROOT, ":./vendor/openxla")
    if revision(OPENXLA, "HEAD") != commit:
        raise SystemExit("OpenXLA checkout differs from the gitlink. Run git submodule update.")
    return commit


def build_cpu_online(output, config, *, flags, cache=None):
    """Build in a private source copy, without creating an offline vendor bundle."""
    with tempfile.TemporaryDirectory(prefix="openxla-cpu-") as tmp:
        work = Path(tmp)
        source = work / "xla"
        copy_source(source)
        overlay_adapter(source)
        bazel = work / "bazel"
        prepare_bazel(bazel, config["pins"])
        bazel.chmod(0o755)
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
            flags = [*flags, f"--disk_cache={cache}"]
        run([str(bazel), "--batch", "--nosystem_rc", "--nohome_rc",
             f"--output_user_root={work}/state", "build", "--repository_cache=",
             "--repo_contents_cache=", *flags, config["target"]],
            cwd=source, env=environment(work))
        package, name = config["target"].removeprefix("//").split(":")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as stage:
            staged = Path(stage) / name
            shutil.copy2(source / "bazel-bin" / package / name, staged)
            staged.replace(output)


def main():
    require_linux_x86_64()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true",
                        help="Prepare the optional CUDA PJRT plugin separately")
    parser.add_argument("--work-dir", type=Path,
                        help="Dedicated preparation directory; retained for retries")
    args = parser.parse_args()
    commit = submodule_revision()
    default = Path.home() / ".cache" / "ocaml-openxla" / commit / ("cuda" if args.cuda else "cpu")
    work = (args.work_dir or default).resolve()
    if work.is_relative_to(ROOT) or ROOT.is_relative_to(work):
        raise SystemExit("Use a dedicated preparation directory outside the checkout.")
    work.mkdir(parents=True, exist_ok=True)
    config = manifest(args.cuda)
    pins = config["pins"]
    # Refuse to accidentally reuse a workspace from a different source pin.
    stamp = work / "pins.json"
    identity = {**pins, "xla_commit": commit}
    if stamp.exists() and json.loads(stamp.read_text()) != identity:
        raise SystemExit("Pins changed; use a fresh --work-dir.")
    stamp.write_text(json.dumps(identity))
    target_stamp = work / "target"
    if target_stamp.exists() and target_stamp.read_text() != config["target"]:
        raise SystemExit("Use separate --work-dir directories for the CPU library and CUDA plugin.")
    target_stamp.write_text(config["target"])
    prepared = ROOT / "prepared"
    if args.cuda:
        prepared = prepared / "cuda"
    prepared.mkdir(parents=True, exist_ok=True)
    # Do not leave an old bundle available after an unsuccessful re-preparation.
    (prepared / "bundle.tar").unlink(missing_ok=True)
    bazel = work / "bazel"
    prepare_bazel(bazel, pins)
    bazel.chmod(0o755)
    source = work / "xla"
    copy_source(source)
    if args.cuda:
        overlay_cuda(source)
    else:
        overlay_adapter(source)
    run([*bazel_command(bazel, work, "vendor", config), config["target"]],
        cwd=source, env=environment(work))

    # Configuration repos are regenerated by Bazel. The vendor redirect symlink
    # must be regenerated against the new output base in the build sandbox.
    relocate_vendor_links(work)
    (work / "manifest.json").write_text(json.dumps({**config, "xla_commit": commit}, indent=2) + "\n")

    # A single declared, immutable input avoids hidden dependencies on ~/.cache.
    temporary = prepared / "bundle.tar.tmp"
    run(["tar", "-cf", str(temporary), "xla/MODULE.bazel.lock", "vendor", "manifest.json"],
        cwd=work)
    shutil.copy2(bazel, prepared / "bazel")
    temporary.replace(prepared / "bundle.tar")
    print("Prepared", prepared / "bundle.tar", flush=True)


if __name__ == "__main__":
    main()
