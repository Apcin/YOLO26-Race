from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from ultralytics.cfg import get_save_dir
from ultralytics.utils import ROOT


class TestSaveDir(TestCase):
    @staticmethod
    def _args(project):
        return SimpleNamespace(project=project, name="unit-exp", task="detect", mode="train", exist_ok=True)

    def test_relative_project_is_anchored_to_current_checkout(self):
        stale_runs_dir = "/tmp/a-different-ultralytics-checkout/runs"
        with patch("ultralytics.cfg.SETTINGS", {"runs_dir": stale_runs_dir}):
            save_dir = get_save_dir(self._args("runs/competition25"))

        expected = ROOT.parent / "runs/detect/runs/competition25/unit-exp"
        self.assertEqual(save_dir, expected.resolve())

    def test_absolute_project_is_preserved(self):
        project = ROOT.parent / "custom-results"
        self.assertEqual(get_save_dir(self._args(project)), (project / "unit-exp").resolve())
