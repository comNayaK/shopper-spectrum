"""Streamlit UI integration tests using streamlit.testing.v1.AppTest."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestShopperSpectrumApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Warm up heavy ML/data imports once before AppTest worker thread starts
        import sys
        root = str(Path(__file__).resolve().parent.parent)
        if root not in sys.path:
            sys.path.insert(0, root)
        from src.recommender import load_recommender_artifacts
        from src.rfm_utils import load_rfm_artifacts
        load_rfm_artifacts()
        load_recommender_artifacts()

    def _new_app(self) -> AppTest:
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"App raised exceptions on startup: {at.exception}")
        return at

    def test_01_rec_empty_input(self) -> None:
        at = self._new_app()
        at.text_input(key="rec_text_input").set_value("")
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        warnings_text = " ".join(w.value for w in at.warning)
        self.assertIn("Please enter a product name", warnings_text)

    def test_02_rec_exact_product(self) -> None:
        at = self._new_app()
        at.text_input(key="rec_text_input").set_value("REGENCY CAKESTAND 3 TIER")
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        success_text = " ".join(s.value for s in at.success)
        self.assertIn("REGENCY CAKESTAND 3 TIER", success_text)
        md_all = " ".join(m.value for m in at.markdown)
        self.assertIn("ROSES REGENCY TEACUP AND SAUCER", md_all)

    def test_03_rec_fuzzy_product(self) -> None:
        at = self._new_app()
        at.text_input(key="rec_text_input").set_value("white hangng heart t-light holdr")
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        info_text = " ".join(i.value for i in at.info)
        self.assertIn("WHITE HANGING HEART T-LIGHT HOLDER", info_text)
        md_all = " ".join(m.value for m in at.markdown)
        self.assertIn("matched as: WHITE HANGING HEART T-LIGHT HOLDER (fuzzy)", md_all)

    def test_04_rec_unknown_product(self) -> None:
        at = self._new_app()
        at.text_input(key="rec_text_input").set_value("ZZZ NONSENSE QUANTUM WIDGET")
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        warnings_text = " ".join(w.value for w in at.warning)
        self.assertIn("No matching product was found", warnings_text)

    def test_05_rec_dropdown_and_textbox_priority(self) -> None:
        at = self._new_app()
        # Select from dropdown only
        at.selectbox(key="rec_dropdown").select("PARTY BUNTING")
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertIn("PARTY BUNTING", " ".join(s.value for s in at.success))

        # Fill text box too -> text box must win over dropdown
        at.text_input(key="rec_text_input").set_value("REGENCY CAKESTAND 3 TIER")
        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertIn("REGENCY CAKESTAND 3 TIER", " ".join(s.value for s in at.success))

    def test_06_seg_all_four_segments(self) -> None:
        cases = [
            ((5, 25, 8000.0), "High-Value"),
            ((50, 4, 900.0), "Regular"),
            ((15, 1, 250.0), "Occasional"),
            ((300, 1, 100.0), "At-Risk"),
        ]
        for (r, f, m), expected_label in cases:
            with self.subTest(inputs=(r, f, m), expected=expected_label):
                at = self._new_app()
                at.number_input(key="seg_recency").set_value(r)
                at.number_input(key="seg_frequency").set_value(f)
                at.number_input(key="seg_monetary").set_value(m)
                at.button[1].click().run()
                self.assertEqual(len(at.exception), 0)
                md_all = " ".join(x.value for x in at.markdown)
                self.assertIn(expected_label, md_all)

    def test_07_seg_invalid_zero_frequency_and_monetary(self) -> None:
        # Frequency = 0
        at = self._new_app()
        at.number_input(key="seg_recency").set_value(30)
        at.number_input(key="seg_frequency").set_value(0)
        at.number_input(key="seg_monetary").set_value(500.0)
        at.button[1].click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertIn("Frequency must be at least 1", " ".join(e.value for e in at.error))

        # Monetary = 0.0
        at2 = self._new_app()
        at2.number_input(key="seg_recency").set_value(30)
        at2.number_input(key="seg_frequency").set_value(2)
        at2.number_input(key="seg_monetary").set_value(0.0)
        at2.button[1].click().run()
        self.assertEqual(len(at2.exception), 0)
        self.assertIn("Monetary total spend must be greater than", " ".join(e.value for e in at2.error))

    def test_08_seg_extreme_values_warns_and_predicts(self) -> None:
        at = self._new_app()
        at.number_input(key="seg_recency").set_value(1000)
        at.number_input(key="seg_frequency").set_value(500)
        at.number_input(key="seg_monetary").set_value(500000.0)
        at.button[1].click().run()
        self.assertEqual(len(at.exception), 0)
        warnings_text = " ".join(w.value for w in at.warning)
        self.assertIn("outside the training range", warnings_text)
        md_all = " ".join(x.value for x in at.markdown)
        self.assertIn("Cluster", md_all)

    def test_09_edge_cases_logic(self) -> None:
        from app import run_product_recommendation, validate_rfm_inputs
        from src.recommender import load_recommender_artifacts

        rec_arts = load_recommender_artifacts()
        # Whitespace-only -> None
        self.assertIsNone(run_product_recommendation("   \t  ", "-- Select a popular product --", rec_arts))
        # Very long text & special chars/emojis -> graceful 'none'
        long_res = run_product_recommendation("A" * 500, "-- Select a popular product --", rec_arts)
        self.assertEqual(long_res["match_type"], "none")
        emoji_res = run_product_recommendation("!!!@@@🛒🔥✨", "-- Select a popular product --", rec_arts)
        self.assertEqual(emoji_res["match_type"], "none")
        # Lowercase & uppercase exact parity
        low = run_product_recommendation("regency cakestand 3 tier", "-- Select a popular product --", rec_arts)
        high = run_product_recommendation("REGENCY CAKESTAND 3 TIER", "-- Select a popular product --", rec_arts)
        self.assertEqual(low["matched_name"], high["matched_name"])
        self.assertEqual(len(low["recommendations"]), 5)

        # RFM boundary & float-for-int validation
        errs, warns = validate_rfm_inputs(0, 1, 0.01)
        self.assertEqual(errs, [])
        errs, warns = validate_rfm_inputs(0, 1, 1e9)
        self.assertEqual(errs, [])
        self.assertEqual(len(warns), 1)
        errs, warns = validate_rfm_inputs(10000, 1, 100.0)
        self.assertEqual(errs, [])
        self.assertEqual(len(warns), 1)
        errs, _ = validate_rfm_inputs(10.5, 2.7, 500.0)
        self.assertEqual(len(errs), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
