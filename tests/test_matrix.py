"""Tests for evaluation.matrix and scripts.run_matrix."""

from __future__ import annotations

import pytest

from evaluation.matrix import dominant_strategies, format_matrix, matrix_row
from scripts.run_matrix import MatrixConfig, main
from tests.episode_factory import record_a, record_b


def rows_from(crew_win: dict[tuple[str, str], float]) -> list[dict]:
    return [
        {"crew": c, "impostor": i, "crew_win_rate": w, "impostor_win_rate": 1 - w}
        for (c, i), w in crew_win.items()
    ]


def test_matrix_row_on_hand_built_records():
    row = matrix_row("c", "i", [record_a(), record_b()])
    assert row["crew_win_rate"] == 1.0 and row["impostor_win_rate"] == 0.0
    assert row["vote_correct"] == 0.5 and row["mission"] == 0.5
    assert row["vote_wrong"] == row["sabotage"] == row["round_limit"] == 0.0
    assert row["mean_episode_length"] == 3.5


def test_dominance_detects_dominant_crew_and_none_for_impostor():
    rows = rows_from({("a", "x"): 0.9, ("a", "y"): 0.6, ("b", "x"): 0.5, ("b", "y"): 0.4})
    assert dominant_strategies(rows, "crew") == ["a"]
    assert dominant_strategies(rows, "impostor") == ["y"]


def test_no_dominance_when_strategies_cross():
    rows = rows_from({("a", "x"): 0.9, ("a", "y"): 0.2, ("b", "x"): 0.3, ("b", "y"): 0.8})
    assert dominant_strategies(rows, "crew") == []
    assert dominant_strategies(rows, "impostor") == []


def test_identical_strategies_do_not_dominate_each_other():
    rows = rows_from({("a", "x"): 0.5, ("b", "x"): 0.5})
    assert dominant_strategies(rows, "crew") == []


def test_run_matrix_script_small(tmp_path, capsys):
    rows = main(["--episodes", "20", "--seed", "2", "--out-dir", str(tmp_path)])
    defaults = MatrixConfig()
    assert len(rows) == len(defaults.crews) * len(defaults.impostors)
    for row in rows:
        assert row["crew_win_rate"] + row["impostor_win_rate"] == pytest.approx(1.0)
        reasons = sum(row[k] for k in ("mission", "sabotage", "vote_correct", "vote_wrong", "round_limit"))
        assert reasons == pytest.approx(1.0)
    csv_text = (tmp_path / "matrix_seed2.csv").read_text()
    assert csv_text.splitlines()[0].startswith("crew,impostor,episodes,crew_win_rate")
    assert "Dominant crew strategy" in capsys.readouterr().out
    assert format_matrix(rows).count("\n") == len(rows) + 1
    assert main(["--episodes", "20", "--seed", "2", "--out-dir", str(tmp_path)]) == rows
