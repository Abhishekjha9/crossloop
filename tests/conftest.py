import json
from pathlib import Path

import pytest

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


@pytest.fixture
def sample_puzzle_dict() -> dict:
    return json.loads((ASSETS_DIR / "sample_puzzle.json").read_text(encoding="utf-8"))
