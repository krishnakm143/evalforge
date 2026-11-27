from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ["LLM_OFFLINE"] = "1"  # tests never hit the network, even when a key is present

ROOT = Path(__file__).resolve().parents[1]
SUITES = ROOT / "data" / "suites"


@pytest.fixture
def support_suite():
    from evalforge import load_suite

    return load_suite(SUITES / "support_bot.yaml")


@pytest.fixture
def extraction_suite():
    from evalforge import load_suite

    return load_suite(SUITES / "json_extraction.yaml")
