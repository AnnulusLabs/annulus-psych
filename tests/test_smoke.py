from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from annulus_psych import list_contexts, list_domains, list_instruments


class AnnulusPsychSmokeTest(unittest.TestCase):
    def test_catalogs_are_available(self) -> None:
        self.assertIn("mental_health", list_contexts())
        self.assertIn("training", list_domains())
        self.assertIn("GAD-7", list_instruments())


if __name__ == "__main__":
    unittest.main()
