"""Tests for Colab checkpoint notebook structure and public Streamlit app."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "colab_train_checkpoint.ipynb"
APP_PATH = PROJECT_ROOT / "v1_public" / "app.py"


class TestAppAndNotebook(unittest.TestCase):
    def test_colab_notebook_structure_and_guardrails(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.exists(), "Expected colab_train_checkpoint.ipynb to exist")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)

        code_source = "\n".join(
            "".join(cell.get("source", []))
            for cell in nb.get("cells", [])
            if cell.get("cell_type") == "code"
        )
        self.assertIn("REFIT_ON_VAL_BEFORE_TEST = False", code_source)
        self.assertIn("checkpoint_state.json", code_source)
        self.assertIn("train_single_series", code_source)
        self.assertNotIn("private/", code_source)
        self.assertNotIn("private_signals", code_source)

    def test_streamlit_app_renders_cleanly_in_synthetic_demo_mode(self) -> None:
        self.assertTrue(APP_PATH.exists(), "Expected v1_public/app.py to exist")
        at = AppTest.from_file(str(APP_PATH))
        at.run(timeout=30)
        self.assertFalse(at.exception, f"Streamlit app raised exception: {at.exception}")
        warnings_text = " ".join(w.value for w in at.warning)
        self.assertIn("SYNTHETIC DEMO MODE", warnings_text)


if __name__ == "__main__":
    unittest.main()
