"""Exercise the publication gates without credentials or network access."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import publish_cpu as release

REV = "b" * 40
RUN = dict(path=".github/workflows/build.yml", head_repository={"full_name": "mt-caret/fox"},
           head_branch="main", head_sha=REV, event="push", conclusion="success")
JOBS = [dict(name=n, conclusion="success") for n in ("openxla", "build")]


class Publication(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.receipt = self.folder / "manifest.json"
        self.receipt.write_text(json.dumps({"revision": REV, "image": "one", "sha256": "c" * 64}))
        self.library = self.folder / "libopenxla.so"
        self.library.write_bytes(b"lib")
        self.files = {p: release.common.digest(p) for p in (self.library, self.receipt)}
        abi = patch.object(release.cpu_ci, "abi", return_value=16)
        abi.start()
        self.addCleanup(abi.stop)
        self.tag = release.tag_for(REV)
        self.assets = [dict(name=p.name, state="uploaded", size=p.stat().st_size,
                            digest="sha256:" + h) for p, h in self.files.items()]
        self.url = f"https://uploads.github.com/repos/{release.REPO}/releases/15/assets"
        self.draft = dict(id=15, target_commitish=REV, tag_name=self.tag,
                          upload_url=self.url + "{?name,label}",
                          draft=True, prerelease=True, assets=self.assets)

    @patch.object(release, "api")
    def test_origin(self, api):
        api.side_effect = [RUN, {"jobs": JOBS}]
        release.check_run(7, REV)
        for field, value in (("path", ".github/workflows/cpu.yml"),
                             ("head_repository", {"full_name": "mt-caret/ocaml-openxla"}),
                             ("head_branch", "branch"),
                             ("head_sha", "a" * 40), ("event", "pull_request"),
                             ("head_repository", None), ("conclusion", "cancelled")):
            api.side_effect = [{**RUN, field: value}]
            with self.subTest(field=field), self.assertRaises(SystemExit):
                release.check_run(7, REV)
        api.side_effect = [RUN, {"jobs": [JOBS[0], dict(name="build", conclusion="skipped")]}]
        with self.assertRaisesRegex(SystemExit, "build"):
            release.check_run(7, REV)

    @patch.object(release, "collect")
    @patch.object(release.subprocess, "run")
    def test_artifact(self, cli, collect):
        for matches in ([], ["1", "2"]):
            collect.return_value = matches
            with self.assertRaisesRegex(SystemExit, "exactly one"):
                release.download_run(7, self.folder)
        cli.assert_not_called()

        def download(args, stdout, check):
            self.assertIn(f"repos/{release.REPO}/actions/artifacts/19/zip", args)
            with ZipFile(stdout, "w") as files:
                files.writestr(receipt, "{}")
                files.writestr("libopenxla.so", "library")

        receipt = "manifest.json"
        collect.return_value = ["19"]
        cli.side_effect = download
        release.download_run(7, self.folder)
        self.assertEqual(self.library.read_text(), "library")
        receipt = "release-manifest.json"
        with self.assertRaisesRegex(SystemExit, "pinned release"):
            release.download_run(7, self.folder)
        self.assertFalse((self.folder / receipt).exists())

    @patch.object(release.cpu_ci, "verify")
    def test_package(self, verify):
        files = release.check_package(self.folder, REV)
        verify.assert_called_once_with(json.loads(self.receipt.read_bytes()), self.library, "one")
        self.assertEqual(set(files), {self.library, self.receipt})
        with self.assertRaisesRegex(SystemExit, "checkout"):
            release.check_package(self.folder, "0" * 40)
        self.library.unlink()
        self.library.symlink_to(self.receipt)
        with self.assertRaisesRegex(SystemExit, "regular files"):
            release.check_package(self.folder, REV)

    @patch.object(release.subprocess, "run")
    @patch.object(release, "api")
    @patch.object(release, "collect", return_value=[])
    def test_publish(self, collect, api, cli):
        enabled = {"enabled": True}
        published = {**self.draft, "draft": False, "immutable": True, "html_url": "test"}
        api.side_effect = [enabled, [], self.draft, self.draft, enabled, published,
                           published, {"object": {"type": "commit", "sha": REV}}]
        release.publish(self.files, REV, 7)
        self.assertEqual([call.args[0][6] for call in cli.call_args_list],
                         [f"{self.url}?name={p.name}" for p in self.files])
        self.assertEqual(api.call_args_list[5].args, ("releases/15", "PATCH",
                                                     {"draft": False, "make_latest": "false"}))

    @patch.object(release.subprocess, "run")
    @patch.object(release, "api")
    @patch.object(release, "collect", return_value=[])
    def test_refuse_publication(self, collect, api, cli):
        enabled = {"enabled": True}
        collect.return_value = [self.tag]
        api.side_effect = [enabled, []]
        with self.assertRaisesRegex(SystemExit, "draft"):
            release.publish(self.files, REV, 7)
        cli.assert_not_called()
        collect.return_value = []
        for replies in [[{}], [enabled, [{"ref": f"refs/tags/{self.tag}"}]],
                        [enabled, [], self.draft, self.draft, {"enabled": False}],
                        [enabled, [], self.draft, {**self.draft, "assets": []}],
                        [enabled, [], self.draft, {**self.draft, "target_commitish": "main"}]]:
            api.reset_mock()
            api.side_effect = replies
            with self.assertRaises(SystemExit):
                release.publish(self.files, REV, 7)
            for call in api.call_args_list:
                self.assertNotIn("PATCH", call.args)
        for field, value in (("state", "new"), ("size", 0), ("digest", "sha256:wrong")):
            assets = [self.assets[0], {**self.assets[1], field: value}]
            with self.subTest(field=field), self.assertRaisesRegex(SystemExit, "assets"):
                release.check_assets({**self.draft, "assets": assets}, self.files, REV, True)
        with self.assertRaisesRegex(SystemExit, "immutability"):
            release.check_assets({**self.draft, "draft": False}, self.files, REV, False)


if __name__ == "__main__":
    unittest.main()
