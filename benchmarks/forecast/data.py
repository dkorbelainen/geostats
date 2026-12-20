from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from geostats.stats.forecast_features import Floats, History, legacy_summary

SERIES: dict[str, str] = {
    "overall": "rating",
    "moving": "rating_moving",
    "nomove": "rating_nomove",
    "nmpz": "rating_nmpz",
}
_STATS = ("games_played", "games_won", "win_streak", "guessed_first_rate", "avg_guess_distance_km")


@dataclass(frozen=True, slots=True)
class Account:
    times: Floats
    ratings: dict[str, Floats]
    stats: dict[str, Floats]
    legacy: dict[str, Floats] = field(default_factory=dict)

    def history(self, series: str) -> History:
        """Snapshots that carry a rating for the series."""
        rated = ~np.isnan(self.ratings[series])
        return History(
            self.times[rated],
            self.ratings[series][rated],
            *(self.stats[name][rated] for name in _STATS),
            self.legacy.get(series, np.full(4, np.nan)),
        )


def _number(raw: str) -> float:
    return float(raw) if raw else float("nan")


def load(path: Path, since: datetime, until: datetime) -> dict[str, Account]:
    """Read an export, keeping snapshots captured in [since, until).

    Earlier ones belong to the previous rating system and are kept as a summary only.
    """
    rows: dict[str, list[tuple[float, ...]]] = {}
    earlier: dict[str, list[tuple[float, ...]]] = {}
    with gzip.open(path, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            captured = datetime.fromisoformat(row["captured_at"])
            if captured >= until:
                continue
            (rows if captured >= since else earlier).setdefault(row["account_id"], []).append(
                (
                    captured.timestamp(),
                    *(_number(row[column]) for column in SERIES.values()),
                    *(_number(row[name]) for name in _STATS),
                )
            )
    accounts: dict[str, Account] = {}
    for account_id, values in rows.items():
        table = np.array(sorted(values), dtype=np.float64)
        old = np.array(sorted(earlier.get(account_id, [])), dtype=np.float64)
        games = 1 + len(SERIES) + _STATS.index("games_played")
        accounts[account_id] = Account(
            times=table[:, 0],
            ratings={name: table[:, 1 + i] for i, name in enumerate(SERIES)},
            stats={name: table[:, 1 + len(SERIES) + i] for i, name in enumerate(_STATS)},
            legacy={
                name: legacy_summary(old[:, 1 + i], old[:, games])
                for i, name in enumerate(SERIES)
                if old.size
            },
        )
    return accounts
