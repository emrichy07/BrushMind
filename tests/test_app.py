"""Smoke test: the Streamlit app starts and asks for an upload."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
WEIGHTS = PROJECT_ROOT / "models" / "brushmind_resnet18.pt"


@pytest.mark.skipif(not WEIGHTS.exists(), reason="trained weights not available")
def test_app_starts_and_asks_for_an_upload():
    app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert not app.exception
    assert any("Upload a painting" in info.value for info in app.info)