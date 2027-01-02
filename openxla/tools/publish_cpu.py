#!/usr/bin/env python3
"""Check a successful CPU run on main and optionally publish its exact files."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

import common
import cpu_ci

REPO = "mt-caret/fox"
WORKFLOW = ".github/workflows/build.yml"
RELEASE_MANIFEST = "release-manifest.json"


def api(path, method="GET", body=None):
    args = ["gh", "api", "--hostname", "github.com", "-X", method, f"repos/{REPO}/{path}"]
    if body is not None:
        args += ["--input", "-"]
    return json.loads(subprocess.check_output(args, input=json.dumps(body) if body is not None else None,
                                              text=True))


def collect(path, query):
    return subprocess.check_output(
        ["gh", "api", "--hostname", "github.com", "--paginate", "--jq", query,
         f"repos/{REPO}/{path}"], text=True).splitlines()


def check_run(run_id, revision):
    run = api(f"actions/runs/{run_id}")
    if (run["path"] != WORKFLOW or run["head_branch"] != "main"
            or run["head_sha"] != revision or run["conclusion"] != "success"
            or run["event"] not in ("push", "workflow_dispatch")
            or (run["head_repository"] or {}).get("full_name") != REPO):
        raise SystemExit("Expected a successful Linux CPU build of this exact commit on main")
    jobs = api(f"actions/runs/{run_id}/jobs")["jobs"]
    for name in ("openxla", "build"):
        if not any(job["name"] == name and job["conclusion"] == "success" for job in jobs):
            raise SystemExit(f"Missing successful {name} job")


def download_run(run_id, folder):
    matches = collect(f"actions/runs/{run_id}/artifacts?per_page=100",
                      '.artifacts[] | select(.name == "openxla-cpu" and .expired == false) | .id')
    if len(matches) != 1 or not matches[0].isdecimal():
        raise SystemExit("Expected exactly one unexpired openxla-cpu artifact")
    # Fetch by ID so another run attempt cannot replace an artifact between requests.
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["gh", "api", "--hostname", "github.com",
                        f"repos/{REPO}/actions/artifacts/{matches[0]}/zip"],
                       check=True, stdout=archive)
        with ZipFile(archive) as files:
            if RELEASE_MANIFEST in files.namelist():
                raise SystemExit("This run reused a pinned release. Dispatch with source=true to publish.")
            if sorted(files.namelist()) != [cpu_ci.LIBRARY, "manifest.json"]:
                raise SystemExit("Unexpected CPU artifact contents")
            files.extractall(folder)


def check_package(folder, revision):
    receipt = folder / "manifest.json"
    library = folder / cpu_ci.LIBRARY
    if any(not path.is_file() or path.is_symlink() for path in (receipt, library)):
        raise SystemExit("Expected two regular files from the CPU job")
    manifest = json.loads(receipt.read_bytes())
    if (not isinstance(manifest, dict) or manifest.get("revision") != revision
            or not isinstance(manifest.get("image"), str) or not manifest["image"]):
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
    refs = api(f"git/matching-refs/tags/{tag}")
    if any(ref["ref"] == f"refs/tags/{tag}" for ref in refs):
        raise SystemExit(f"Refusing to replace tag {tag}")
    if tag in collect("releases?per_page=100", ".[].tag_name"):
        raise SystemExit(f"Refusing to replace an existing draft or release for {tag}")
    sums = "\n".join(f"{digest}  {p.name}" for p, digest in files.items())
    notes = (f"CPU adapter for {revision}. [CI run](https://github.com/{REPO}/actions/runs/"
             f"{run_id})\n\nSHA-256\n\n```\n{sums}\n```")
    draft = api("releases", "POST", dict(tag_name=tag, name=tag, target_commitish=revision,
                                        draft=True, prerelease=True, body=notes))
    endpoint = f"releases/{draft['id']}"
    print(f"Created draft {draft['id']}. If publishing fails, inspect the draft before retrying.")
    # A draft need not have a Git tag. Upload by its unique release ID.
    upload_url = draft["upload_url"].split("{", 1)[0]
    if upload_url != f"https://uploads.github.com/repos/{REPO}/{endpoint}/assets":
        raise SystemExit("Unexpected release upload endpoint")
    for path in files:
        subprocess.run(["gh", "api", "--hostname", "github.com", "-X", "POST",
                        f"{upload_url}?name={path.name}", "-H", "Content-Type: application/octet-stream",
                        "--input", path, "--silent"], check=True)
    check_assets(api(endpoint), files, revision, draft=True)
    if api("immutable-releases").get("enabled") is not True:
        raise SystemExit("Immutable releases were disabled while staging the draft")
    api(endpoint, "PATCH", {"draft": False, "make_latest": "false"})
    result = api(endpoint)
    check_assets(result, files, revision, draft=False)
    target = api(f"git/ref/tags/{tag}")["object"]
    if target["type"] != "commit" or target["sha"] != revision:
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
        download_run(args.run, Path(tmp))
        files = check_package(Path(tmp), revision)
        print(tag_for(revision))
        for path, digest in files.items():
            print(digest, path.name)
        if args.publish:
            publish(files, revision, args.run)


if __name__ == "__main__":
    main()
