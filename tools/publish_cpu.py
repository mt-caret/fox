#!/usr/bin/env python3
"""Check a successful CPU run on main and optionally publish its exact files."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import common
import cpu_ci

REPO = "mt-caret/ocaml-openxla"
WORKFLOW = ".github/workflows/cpu.yml"


def api(path, method="GET", body=None):
    args = ["gh", "api", "--hostname", "github.com", "-X", method, f"repos/{REPO}/{path}"]
    if body is not None:
        args += ["--input", "-"]
    return json.loads(subprocess.check_output(args, input=json.dumps(body) if body else None,
                                              text=True))


def check_run(run_id, revision):
    run = api(f"actions/runs/{run_id}")
    if (run["path"] != WORKFLOW or run["head_branch"] != "main"
            or run["head_sha"] != revision or run["conclusion"] != "success"
            or run["event"] not in ("push", "workflow_dispatch")
            or (run["head_repository"] or {}).get("full_name") != REPO):
        raise SystemExit("Expected a successful Linux CPU build of this exact commit on main")
    jobs = api(f"actions/runs/{run_id}/jobs")["jobs"]
    for name in ("native", "bindings"):
        if not any(job["name"] == name and job["conclusion"] == "success" for job in jobs):
            raise SystemExit(f"Missing successful {name} job")


def check_package(folder, revision):
    receipt = folder / "manifest.json"
    library = folder / cpu_ci.LIBRARY
    if any(not path.is_file() or path.is_symlink() for path in (receipt, library)):
        raise SystemExit("Expected two regular files from the CPU job")
    manifest = json.loads(receipt.read_bytes())
    if manifest.get("revision") != revision or not manifest.get("image"):
        raise SystemExit("CPU artifact does not match this checkout")
    cpu_ci.verify(manifest, library, manifest["image"])
    return {receipt: common.digest(receipt), library: manifest["sha256"]}


def tag_for(revision):
    return f"{cpu_ci.RECIPE}-abi{cpu_ci.abi()}-{revision}"


def check_assets(release, files, revision, draft):
    if (release["tag_name"] != tag_for(revision) or release["draft"] != draft
            or release["target_commitish"] != revision or not release["prerelease"]):
        raise SystemExit("Unexpected release identity")
    if not draft and release.get("immutable") is not True:
        raise SystemExit("GitHub did not confirm release immutability")
    actual = {asset["name"]: (asset["digest"], asset["size"], asset["state"])
              for asset in release["assets"]}
    expected = {p.name: ("sha256:" + digest, p.stat().st_size, "uploaded")
                for p, digest in files.items()}
    if len(release["assets"]) != len(files) or actual != expected:
        raise SystemExit("GitHub release assets do not match the tested CPU package")


def publish(files, revision, run_id):
    tag = tag_for(revision)
    if api("immutable-releases").get("enabled") is not True:
        raise SystemExit(f"Enable immutable releases for {REPO} before publishing")
    if api(f"git/matching-refs/tags/{tag}"):
        raise SystemExit(f"Refusing to replace tag {tag}")
    sums = "\n".join(f"{digest}  {p.name}" for p, digest in files.items())
    notes = (f"CPU adapter for {revision}. [CI run](https://github.com/{REPO}/actions/runs/"
             f"{run_id})\n\nSHA-256\n\n```\n{sums}\n```")
    draft = api("releases", "POST", dict(tag_name=tag, name=tag, target_commitish=revision,
                                        draft=True, prerelease=True, body=notes))
    endpoint = f"releases/{draft['id']}"
    print(f"Created draft {draft['id']}. If publishing fails, inspect the draft before retrying.")
    subprocess.run(["gh", "release", "upload", tag, *files, "--repo", f"github.com/{REPO}"],
                   check=True)
    check_assets(api(endpoint), files, revision, draft=True)
    if api("immutable-releases").get("enabled") is not True:
        raise SystemExit("Immutable releases were disabled while staging the draft")
    api(endpoint, "PATCH", {"draft": False, "make_latest": "false"})
    result = api(endpoint)
    check_assets(result, files, revision, draft=False)
    if api(f"git/ref/tags/{tag}")["object"]["sha"] != revision:
        raise SystemExit("Published tag does not point to the checked revision")
    print(result["html_url"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int, help="ID of a successful CPU workflow run on main")
    parser.add_argument("--publish", action="store_true", help="Create an immutable prerelease")
    args = parser.parse_args()
    revision = cpu_ci.git("rev-parse", "HEAD")
    check_run(args.run, revision)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["gh", "run", "download", str(args.run), "--repo", f"github.com/{REPO}",
                        "--name", "openxla-cpu", "--dir", tmp], check=True)
        files = check_package(Path(tmp), revision)
        print(tag_for(revision))
        for path, digest in files.items():
            print(digest, path.name)
        if args.publish:
            publish(files, revision, args.run)


if __name__ == "__main__":
    main()
