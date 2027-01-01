"""Exercise the publication gates without credentials or network access."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import publish_cpu as release

REV = "b" * 40
RUN = dict(path=release.WORKFLOW, head_repository={"full_name": release.REPO},
           head_branch="main", head_sha=REV, event="push", conclusion="success")
JOBS = [dict(name=n, conclusion="success") for n in ("native", "bindings")]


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
        self.draft = dict(id=15, target_commitish=REV, tag_name=self.tag,
                          draft=True, prerelease=True, assets=self.assets)

    @patch.object(release, "api")
    def test_origin(self, api):
        api.side_effect = [RUN, {"jobs": JOBS}]
        release.check_run(7, REV)
        for field, value in (("path", "another.yml"), ("head_branch", "branch"),
                             ("head_sha", "a" * 40), ("event", "pull_request"),
                             ("head_repository", None), ("conclusion", "cancelled")):
            api.side_effect = [{**RUN, field: value}]
            with self.subTest(field=field), self.assertRaises(SystemExit):
                release.check_run(7, REV)
        api.side_effect = [RUN, {"jobs": [JOBS[0], dict(name="bindings", conclusion="skipped")]}]
        with self.assertRaisesRegex(SystemExit, "bindings"):
            release.check_run(7, REV)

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
    def test_publish(self, api, cli):
        enabled = {"enabled": True}
        published = {**self.draft, "draft": False, "immutable": True, "html_url": "test"}
        api.side_effect = [enabled, [], self.draft, self.draft, enabled, published,
                           published, {"object": {"sha": REV}}]
        release.publish(self.files, REV, 7)
        self.assertEqual(cli.call_args.args[0][:4], ["gh", "release", "upload", self.tag])
        self.assertEqual(api.call_args_list[5].args, ("releases/15", "PATCH",
                                                     {"draft": False, "make_latest": "false"}))

    @patch.object(release.subprocess, "run")
    @patch.object(release, "api")
    def test_refuse_publication(self, api, cli):
        enabled = {"enabled": True}
        for replies in [[{}], [enabled, [{"existing": True}]],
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
