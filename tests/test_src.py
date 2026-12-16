"""Unit tests for shared inference modules: src.rfm_utils and src.recommender."""

from __future__ import annotations

import sys
import unittest
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recommender import load_recommender_artifacts, recommend_products
from src.rfm_utils import load_rfm_artifacts, predict_segment


class TestRFMUtils(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.artifacts = load_rfm_artifacts()

    def test_all_four_segments_no_warnings(self) -> None:
        cases = [
            ((5, 25, 8000.0), "High-Value"),
            ((50, 4, 900.0), "Regular"),
            ((51, 2, 656.0), "Regular"),
            ((15, 1, 250.0), "Occasional"),
            ((300, 1, 100.0), "At-Risk"),
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for (r, f, m), expected in cases:
                res = predict_segment(r, f, m, artifacts=self.artifacts)
                self.assertEqual(res["segment"], expected)
                self.assertIn("recency_mean", res["profile"])
        sklearn_warns = [w for w in caught if "sklearn" in str(w.filename)]
        self.assertEqual(len(sklearn_warns), 0, f"Unexpected sklearn warnings: {sklearn_warns}")


class TestRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.artifacts = load_recommender_artifacts()

    def test_exact_match(self) -> None:
        res = recommend_products("REGENCY CAKESTAND 3 TIER", n=5, artifacts=self.artifacts)
        self.assertEqual(res["match_type"], "exact")
        self.assertEqual(res["matched_name"], "REGENCY CAKESTAND 3 TIER")
        self.assertEqual(len(res["recommendations"]), 5)
        self.assertTrue(all(name != res["matched_name"] for name, _ in res["recommendations"]))

    def test_substring_match_picks_most_popular(self) -> None:
        res = recommend_products("regency teacup", n=5, artifacts=self.artifacts)
        self.assertEqual(res["match_type"], "substring")
        self.assertEqual(res["matched_name"], "ROSES REGENCY TEACUP AND SAUCER")
        self.assertEqual(len(res["recommendations"]), 5)

    def test_fuzzy_match(self) -> None:
        res = recommend_products("white hangng heart t-light holdr", n=5, artifacts=self.artifacts)
        self.assertEqual(res["match_type"], "fuzzy")
        self.assertEqual(res["matched_name"], "WHITE HANGING HEART T-LIGHT HOLDER")
        self.assertEqual(len(res["recommendations"]), 5)

    def test_unknown_product(self) -> None:
        res = recommend_products("ZZZ NONSENSE QUANTUM WIDGET", n=5, artifacts=self.artifacts)
        self.assertEqual(res["match_type"], "none")
        self.assertIsNone(res["matched_name"])
        self.assertEqual(res["recommendations"], [])
        self.assertGreater(len(res["suggestions"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
