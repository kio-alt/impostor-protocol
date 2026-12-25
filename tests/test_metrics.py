"""Metric values on hand-built episodes A and B (see tests/episode_factory.py)."""

from __future__ import annotations
import math
import pytest
from evaluation.metrics import (
    accusation_metrics,
    communication_metrics,
    cooperation_metrics,
    detection_metrics,
    outcome_metrics,
    sabotage_metrics,
    summarize,
)
from evaluation.summary import format_summary, save_summary_csv
from tests.episode_factory import record_a, record_b

RECORDS = [record_a(), record_b()]


def test_outcome_metrics():
    m = outcome_metrics(RECORDS)
    assert m["episodes"] == 2
    assert m["crew_win_rate"] == 1.0 and m["impostor_win_rate"] == 0.0
    assert m["win_reason/impostor_identified"] == 0.5
    assert m["win_reason/mission_complete"] == 0.5
    assert m["win_reason/round_limit"] == 0.0
    assert m["mean_return/crewmate"] == pytest.approx((12 + 11 + 13 + 13) / 4)
    assert m["mean_return/impostor"] == pytest.approx((-11 - 13) / 2)
    assert m["mean_mission_progress"] == 2.0
    assert m["mean_episode_length"] == 3.5
    assert m["mean_rounds_played"] == 1.5


def test_sabotage_and_detection_metrics():
    s = sabotage_metrics(RECORDS)
    assert s["sabotages_per_episode"] == 0.5
    assert s["sabotage_rate"] == pytest.approx(1 / 3)  # 1 sabotage over 3 impostor ACTION phases.
    d = detection_metrics(RECORDS)
    assert d["impostor_detection_rate"] == 0.5
    assert d["crewmate_misidentification_rate"] == 0.0


def test_accusation_metrics():
    m = accusation_metrics(RECORDS)
    # Crew votes: a0->a2 (R0), a0->a2, a1->a2 (R1) = 3 correct; formal ACCUSE a1->a0 = 1 false.
    assert m["crew_accusations_per_episode"] == 2.0
    assert m["accusation_correct_rate"] == 0.75
    assert m["accusation_false_rate"] == 0.25
    assert m["vote_correct_rate"] == 1.0
    assert m["formal_accuse_correct_rate"] == 0.0
    assert m["signal_accuse_correct_rate"] == 1.0


def test_cooperation_metrics():
    m = cooperation_metrics(RECORDS)
    assert m["task_cooperation_rate"] == pytest.approx(1 / 3)  # Only episode B's round.
    assert m["vote_cooperation_rate"] == 0.5  # R0 {a2, skip} no; R1 {a2, a2} yes.


def test_communication_metrics():
    m = communication_metrics(RECORDS)
    assert m["communication_rate"] == pytest.approx(5 / 6)
    assert m["communication_rate/crewmate"] == 1.0
    assert m["communication_rate/impostor"] == 0.5
    assert m["share_clue_rate"] == pytest.approx(1 / 9)
    assert m["share_clue_rate_when_available"] == 1.0


def test_rates_are_nan_without_opportunities():
    m = accusation_metrics([record_b()])
    assert math.isnan(m["accusation_correct_rate"])
    assert math.isnan(communication_metrics([record_b()])["communication_rate"])


def test_summarize_merges_everything_and_formats(tmp_path):
    summary = summarize(RECORDS)
    assert summary["crew_win_rate"] == 1.0
    assert "deception/impostor/contradiction_rate" in summary
    text = format_summary(summary, "title")
    assert text.splitlines()[0] == "title"
    assert "n/a" not in text
    assert "n/a" in format_summary(summarize([record_b()]))  # Undefined rates render as n/a.
    save_summary_csv(tmp_path / "s.csv", summary)
    assert (tmp_path / "s.csv").read_text().startswith("metric,value")
