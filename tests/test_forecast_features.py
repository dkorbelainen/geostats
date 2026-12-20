from dataclasses import replace

import numpy as np
import pytest

from geostats.stats.forecast_features import FEATURES, History, features, legacy_summary

DAY = 86400.0


def _history(ratings: list[float], games: list[float] | None = None) -> History:
    n = len(ratings)
    played = np.array(games if games is not None else [100.0 + 10 * i for i in range(n)])
    return History(
        times=np.arange(n, dtype=np.float64) * DAY,
        ratings=np.array(ratings, dtype=np.float64),
        games_played=played,
        games_won=played / 2,
        win_streak=np.full(n, 3.0),
        guessed_first_rate=np.full(n, 0.5),
        avg_guess_distance_km=np.full(n, 800.0),
    )


def _named(history: History) -> dict[str, float]:
    return dict(zip(FEATURES, features(history), strict=True))


def test_every_feature_has_a_name() -> None:
    assert features(_history([1000.0] * 10)).shape == (len(FEATURES),)


def test_the_legacy_rating_is_measured_against_the_current_one() -> None:
    legacy = legacy_summary(np.array([900.0, 1500.0, np.nan]), np.array([40.0, 60.0, 80.0]))
    f = _named(replace(_history([1000.0] * 10), legacy=legacy))
    assert f["legacy_last"] == 500.0
    assert f["legacy_peak"] == 500.0
    assert f["legacy_spread"] == 300.0
    assert f["legacy_games"] == 60.0


def test_an_account_without_a_legacy_rating_has_missing_features() -> None:
    assert np.isnan(legacy_summary(np.array([np.nan]), np.array([5.0]))).all()
    f = _named(_history([1000.0] * 10))
    assert np.isnan([f["legacy_last"], f["legacy_peak"], f["legacy_games"]]).all()


def test_changes_are_measured_against_the_rating_that_many_days_ago() -> None:
    f = _named(_history([1000.0 + 10 * i for i in range(40)]))
    assert f["rating"] == 1390.0
    assert f["change_3d"] == 30.0
    assert f["change_7d"] == 70.0
    assert f["change_30d"] == 300.0


def test_a_short_history_measures_change_against_its_first_snapshot() -> None:
    f = _named(_history([1000.0, 1010.0, 1030.0]))
    assert f["change_30d"] == 30.0


def test_distance_to_peak_low_and_mean() -> None:
    f = _named(_history([1000.0, 1200.0, 1100.0]))
    assert f["below_peak"] == -100.0
    assert f["above_low"] == 100.0
    assert f["above_mean"] == pytest.approx(0.0)
    assert f["above_mean_7d"] == pytest.approx(0.0)


def test_games_in_window_and_win_rate() -> None:
    f = _named(_history([1000.0] * 10))
    assert f["games_7d"] == 70.0
    assert f["games_30d"] == 90.0
    assert f["win_rate"] == 0.5
    assert f["log_games"] == pytest.approx(np.log1p(190.0))


def test_missing_stats_stay_missing() -> None:
    f = _named(_history([1000.0] * 5, games=[float("nan")] * 5))
    assert np.isnan(f["games_7d"])
    assert np.isnan(f["win_rate"])
    assert f["rating"] == 1000.0


def test_features_ignore_snapshots_after_the_cut() -> None:
    full = _history([1000.0 + ((i * 37) % 90) for i in range(30)])
    longer = _history([1000.0 + ((i * 37) % 90) for i in range(30)] + [5000.0, 10.0])
    np.testing.assert_array_equal(features(full), features(longer.until(30)))
