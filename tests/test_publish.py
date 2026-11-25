import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import publish_dataset as pub


class PublishTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        names = ["README.md", "meta/info.json", "meta/stats.json", "meta/tasks.parquet",
                 "meta/episodes/chunk-000/file-000.parquet", "data/chunk-000/file-000.parquet",
                 "videos/observation.images.wrist/chunk-000/file-000.mp4"]
        for name in names:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (self.root / "meta/info.json").write_text(json.dumps(dict(codebase_version="v3.0", total_episodes=1, total_frames=99)))

    def run_cli(self, *args):
        with patch.object(sys, "argv", ["publish", "--root", str(self.root), *args]), patch("builtins.print"):
            pub.main()

    def test_preview_never_constructs_hub_client(self):
        with patch("huggingface_hub.HfApi") as api:
            self.run_cli()
            api.assert_not_called()

    def test_rejects_sidecars_and_symlinks(self):
        path = self.root / "secret.env"
        path.touch()
        with self.assertRaises(ValueError):
            pub.manifest(self.root)
        path.unlink()
        (self.root / "meta/extra").symlink_to(self.root / "README.md")
        with self.assertRaises(ValueError):
            pub.manifest(self.root)

    def test_private_repo_and_tag_point_to_reviewed_commit(self):
        with patch("huggingface_hub.HfApi") as factory:
            api = factory.return_value
            api.dataset_info.return_value = SimpleNamespace(private=True, sha="abc")
            api.create_commit.return_value = SimpleNamespace(oid="abc")
            self.run_cli("--repo-id", "example/test", "--upload-private")
            api.create_repo.assert_called_once_with(repo_id="example/test", repo_type="dataset", private=True, exist_ok=False)
            api.create_tag.assert_called_once_with(repo_id="example/test", repo_type="dataset", tag="v3.0", revision="abc")
            self.assertEqual(sorted(o.path_in_repo for o in api.create_commit.call_args.kwargs["operations"]), pub.manifest(self.root))

    def test_public_or_existing_repo_never_receives_files(self):
        with patch("huggingface_hub.HfApi") as factory:
            api = factory.return_value
            api.dataset_info.return_value = SimpleNamespace(private=False)
            with self.assertRaises(RuntimeError):
                self.run_cli("--repo-id", "example/test", "--upload-private")
            api.create_repo.side_effect = RuntimeError("already exists")
            with self.assertRaises(RuntimeError):
                self.run_cli("--repo-id", "example/test", "--upload-private")
            api.create_commit.assert_not_called()
