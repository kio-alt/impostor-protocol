"""Tests for evaluation.seeds and the baseline script's reproducibility."""

from __future__ import annotations

import pytest

from evaluation.episode_logger import load_records
from evaluation.metrics import summarize
from evaluation.seeds import SeedRanges, episode_seeds, policy_seeds, split_of
from scripts.run_random_baseline import main


def test_train_and_eval_seeds_are_disjoint_and_distinct():
    train = episode_seeds(0, 5000, "train")
    evaluation = episode_seeds(0, 5000, "eval")
    assert len(set(train)) == len(train) and len(set(evaluation)) == len(evaluation)
    assert not set(train) & set(evaluation)
    assert all(split_of(s) == "train" for s in train)
    assert all(split_of(s) == "eval" for s in evaluation)


def test_seeds_are_deterministic_per_run_seed():
    assert episode_seeds(3, 100, "eval") == episode_seeds(3, 100, "eval")
    assert episode_seeds(3, 100, "eval") != episode_seeds(4, 100, "eval")
    assert policy_seeds(3, 6) == policy_seeds(3, 6)


def test_overlapping_ranges_are_rejected():
    with pytest.raises(ValueError):
        SeedRanges(size=10, train_start=0, eval_start=5)
    with pytest.raises(ValueError):
        episode_seeds(0, 1, "test")  # type: ignore[arg-type]


def test_baseline_script_is_reproducible(tmp_path, capsys):
    args = ["--episodes", "25", "--seed", "5", "--out-dir"]
    summary_a = main([*args, str(tmp_path / "a")])
    summary_b = main([*args, str(tmp_path / "b")])
    log_a = (tmp_path / "a" / "random_vs_random_seed5.jsonl").read_text()
    assert log_a == (tmp_path / "b" / "random_vs_random_seed5.jsonl").read_text()
    records = load_records(tmp_path / "a" / "random_vs_random_seed5.jsonl")
    assert len(records) == 25
    assert all(split_of(r.seed) == "eval" for r in records)
    assert summarize(records).keys() == summary_a.keys()
    assert str(summary_a) == str(summary_b)  # nan-safe equality
    assert "crew_win_rate" in capsys.readouterr().out
