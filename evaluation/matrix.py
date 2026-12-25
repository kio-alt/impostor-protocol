"""Crew x impostor strategy matrix: per-cell outcomes and a dominance check."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from evaluation.episode_logger import EpisodeRecord
from evaluation.utils import mean, rate

# Column name -> environment win_reason.
WIN_REASON_COLUMNS: dict[str, str] = {
    "mission": "mission_complete",
    "sabotage": "sabotage_threshold",
    "vote_correct": "impostor_identified",
    "vote_wrong": "crewmate_identified",
    "round_limit": "round_limit",
}
Row = dict[str, float | str]


def matrix_row(crew: str, impostor: str, records: Sequence[EpisodeRecord]) -> Row:
    """Outcome summary of one (crew, impostor) cell."""
    n = len(records)
    row: Row = {
        "crew": crew,
        "impostor": impostor,
        "episodes": n,
        "crew_win_rate": rate(sum(r.winner == "crewmates" for r in records), n),
        "impostor_win_rate": rate(sum(r.winner == "impostor" for r in records), n),
    }
    for column, reason in WIN_REASON_COLUMNS.items():
        row[column] = rate(sum(r.win_reason == reason for r in records), n)
    row["mean_episode_length"] = mean([r.episode_length for r in records])
    return row


def _win_rate(rows: Sequence[Row], crew: str, impostor: str, role: str) -> float:
    for row in rows:
        if row["crew"] == crew and row["impostor"] == impostor:
            return float(row[f"{role}_win_rate"])
    raise KeyError((crew, impostor))


def dominant_strategies(rows: Sequence[Row], role: str) -> list[str]:
    """Strategies of ``role`` ('crew' or 'impostor') that weakly dominate all alternatives.

    A strategy dominates if its team's win rate is >= every alternative's against
    every opponent strategy, and strictly greater for each alternative somewhere.
    """
    other = "impostor" if role == "crew" else "crew"
    mine = list(dict.fromkeys(str(r[role]) for r in rows))
    theirs = list(dict.fromkeys(str(r[other]) for r in rows))

    def value(s: str, o: str) -> float:
        cell = {role: s, other: o}
        return _win_rate(rows, cell["crew"], cell["impostor"], role)

    def dominates(s: str, alt: str) -> bool:
        diffs = [value(s, o) - value(alt, o) for o in theirs]
        return all(d >= 0 for d in diffs) and any(d > 0 for d in diffs)

    return [s for s in mine if all(dominates(s, alt) for alt in mine if alt != s)]


def format_matrix(rows: Sequence[Row]) -> str:
    """Aligned plain-text table."""
    headers = list(rows[0])
    cells = [[f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values()] for row in rows]
    widths = [max(len(h), *(len(c[i]) for c in cells)) for i, h in enumerate(headers)]
    lines = [" | ".join(h.ljust(w) for h, w in zip(headers, widths)), "-+-".join("-" * w for w in widths)]
    lines += [" | ".join(c.ljust(w) for c, w in zip(row, widths)) for row in cells]
    return "\n".join(lines)


def save_matrix_csv(path: str | Path, rows: Sequence[Row]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
