#!/usr/bin/env python3
"""Build from prepared inputs in a fresh workspace with networking disabled."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from common import (ROOT, NATIVE, bazel_command, copy_source, digest, environment, manifest,
                    overlay_adapter, overlay_cuda, require_linux_x86_64, run)


def main():
    require_linux_x86_64()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    cuda = parser.parse_args().cuda
    config = manifest(cuda)
    prepared = ROOT / "prepared"
    if cuda:
        prepared = prepared / "cuda"
    prepare = "tools/prepare.py" + (" --cuda" if cuda else "")
    if not (prepared / "bundle.tar").is_file():
        raise SystemExit(f"Run {prepare} --work-dir <dedicated-directory> first.")
    if digest(prepared / "bazel") != config["pins"]["bazel_sha256"]:
        raise SystemExit(f"Prepared Bazel checksum mismatch. Run {prepare} again.")
    if not shutil.which("bwrap"):
        raise SystemExit("Install bubblewrap for the offline build.")
    with tempfile.TemporaryDirectory(prefix="xla-work-", dir=ROOT) as temporary:
        work = Path(temporary)
        # This is a locally produced bundle, not an untrusted source download.
        # Vendor mode includes symlinks between external repositories.
        run(["tar", "-xf", str(prepared / "bundle.tar")], cwd=work)
        recorded = json.loads((work / "manifest.json").read_text())
        commit = recorded.pop("xla_commit", None)
        if not commit or recorded != config:
            raise SystemExit(f"Prepared configuration is stale. Run {prepare} again.")
        source = work / "xla"
        copy_source(source)
        if cuda:
            overlay_cuda(source)
            for patch in ("packed-attention.patch", "nvfp4-store.patch"):
                run(["patch", "--batch", "--forward", "-p1", "--fuzz=0",
                     "-i", str(NATIVE / patch)], cwd=source)
        else:
            overlay_adapter(source)
        command = [*bazel_command(prepared / "bazel", work, "build", config),
                   "--repository_disable_download", config["target"]]
        # An optional action cache accelerates retries. Sources and repository
        # metadata still come exclusively from the declared bundle.
        cache = os.environ.get("OPENXLA_BAZEL_CACHE")
        if cache:
            cache = Path(cache).expanduser().resolve()
            if cache.is_relative_to("/tmp"):
                raise SystemExit("OPENXLA_BAZEL_CACHE must be outside the private /tmp.")
            cache.mkdir(parents=True, exist_ok=True)
            command.insert(-1, "--disk_cache=" + str(cache))
        # Batch mode prevents reuse of a Bazel server outside the network
        # namespace. Standalone spawn strategy avoids nested Linux sandboxes;
        # Dune stages files and this namespace blocks network for all subprocesses.
        run(["bwrap", "--die-with-parent", "--unshare-net", "--bind", "/", "/",
             "--dev-bind", "/dev", "/dev", "--tmpfs", "/tmp",
             *command], cwd=source, env=environment(work))
        package, library = config["target"].removeprefix("//").split(":")
        shutil.copy2(source / "bazel-bin" / package / library, NATIVE / library)
        report = "cuda-build-report.json" if cuda else "build-report.json"
        (NATIVE / report).write_text(json.dumps({
            **config, "prepared_for_xla_commit": commit,
            "network": "disabled by bubblewrap", "fresh_bazel_state": True,
            "library_sha256": digest(NATIVE / library),
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
