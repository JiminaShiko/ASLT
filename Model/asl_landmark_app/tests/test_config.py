import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import config  # noqa: E402


class TestLetterConfig(unittest.TestCase):
    def test_static_letters_exclude_motion_letters(self):
        self.assertEqual(len(config.LABELS), 24)
        self.assertNotIn("J", config.LABELS)
        self.assertNotIn("Z", config.LABELS)
        self.assertEqual(config.MOTION_LETTERS, {"J", "Z"})

    def test_label_maps_round_trip(self):
        for label, index in config.LABEL_TO_INDEX.items():
            self.assertEqual(config.INDEX_TO_LABEL[index], label)
        self.assertEqual(len(config.LABEL_TO_INDEX), len(config.LABELS))

    def test_all_letters_and_profile(self):
        self.assertEqual(len(config.ALL_LETTERS), 26)
        self.assertEqual(config.profile(), "all")
        self.assertIn("all", config.PROFILES)

    def test_model_path_is_under_models_dir(self):
        path = config.model_path()
        self.assertTrue(str(path).endswith("asl_all.pt"))
        self.assertEqual(path.parent, config.MODELS_DIR)


if __name__ == "__main__":
    unittest.main()
