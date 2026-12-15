"""Runs the dashboard in demo mode and presses Generate."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_demo_generates_and_scores_data():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=600).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    page = " ".join(m.value for m in app.markdown)
    assert "Membership attack AUC" in page
    assert "safe to share" not in page
