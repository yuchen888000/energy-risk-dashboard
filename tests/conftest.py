"""Shared test set-up: the headline fetcher (news_data) keeps its last answers in a file under data/ and remembers
failures for 10 minutes; each test gets an empty memory and a file of its own, so no test writes into the repository
or sees another test's answers."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import news_data  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_news_state(tmp_path, monkeypatch):
    monkeypatch.setattr(news_data, "LAST_GOOD_FILE", tmp_path / "news_last_good.json")
    monkeypatch.setattr(news_data, "_last_good", {})
    monkeypatch.setattr(news_data, "_failed", {})
