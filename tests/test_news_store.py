from datetime import date

import pytest

from crossloop.schemas.news import AcquisitionStats, NewsAcquisitionResult
from crossloop.storage.news_store import EvalDateAccessError, NewsStore


def _result(news_date: date) -> NewsAcquisitionResult:
    return NewsAcquisitionResult(
        news_date=news_date,
        articles=[],
        skipped_articles=[],
        stats=AcquisitionStats(news_date=news_date),
    )


def test_cache_round_trips(tmp_path):
    store = NewsStore(tmp_path)
    d = date(2024, 1, 1)
    assert not store.has_articles(d)
    store.save_acquisition(_result(d))
    assert store.has_articles(d)
    loaded = store.load_acquisition(d)
    assert loaded.news_date == d


def test_dates_are_isolated_on_disk(tmp_path):
    store = NewsStore(tmp_path)
    d1, d2 = date(2024, 1, 1), date(2024, 1, 2)
    store.save_acquisition(_result(d1))
    assert store.has_articles(d1)
    assert not store.has_articles(d2)
    assert set(p.name for p in (tmp_path / "news").iterdir()) == {"2024-01-01"}


def test_held_out_eval_date_blocked_without_opt_in(tmp_path):
    store = NewsStore(tmp_path, held_out_eval_dates=["2099-01-01"])
    d = date(2099, 1, 1)
    with pytest.raises(EvalDateAccessError):
        store.save_acquisition(_result(d))
    with pytest.raises(EvalDateAccessError):
        store.load_acquisition(d)


def test_held_out_eval_date_allowed_with_explicit_opt_in(tmp_path):
    store = NewsStore(tmp_path, held_out_eval_dates=["2099-01-01"])
    d = date(2099, 1, 1)
    store.save_acquisition(_result(d), allow_eval_access=True)
    assert store.load_acquisition(d, allow_eval_access=True).news_date == d


def test_non_held_out_dates_unaffected_by_eval_list(tmp_path):
    store = NewsStore(tmp_path, held_out_eval_dates=["2099-01-01"])
    d = date(2024, 1, 1)
    store.save_acquisition(_result(d))
    assert store.load_acquisition(d) is not None
