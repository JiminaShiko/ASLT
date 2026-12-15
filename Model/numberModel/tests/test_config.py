import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import config  # noqa: E402


class TestNumberConfig(unittest.TestCase):
    def test_ten_digit_labels(self):
        self.assertEqual(config.LABELS, [str(i) for i in range(10)])
        self.assertEqual(len(config.LABEL_TO_INDEX), 10)

    def test_label_maps_round_trip(self):
        for label, index in config.LABEL_TO_INDEX.items():
            self.assertEqual(config.INDEX_TO_LABEL[index], label)

    def test_profile_and_paths(self):
        self.assertEqual(config.profile(), "numbers")
        self.assertIn("numbers", config.PROFILES)
        path = config.model_path()
        self.assertTrue(str(path).endswith("asl_numbers.pt"))
        self.assertEqual(path.parent, config.MODELS_DIR)


if __name__ == "__main__":
    unittest.main()
