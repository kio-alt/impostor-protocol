"""Formatting and saving of metric summaries."""

from __future__ import annotations
import csv
import math
from collections.abc import Mapping
from pathlib import Path


def format_value(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:.4f}"


def format_summary(summary: Mapping[str, float], title: str = "") -> str:
    """Two-column plain-text table."""
    width = max(len(k) for k in summary)
    lines = [title] if title else []
    lines.append(f"{'metric'.ljust(width)} | value")
    lines.append(f"{'-' * width}-+-{'-' * 10}")
    lines += [f"{key.ljust(width)} | {format_value(value)}" for key, value in summary.items()]
    return "\n".join(lines)


def save_summary_csv(path: str | Path, summary: Mapping[str, float]) -> None:
    """Write ``metric,value`` rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        writer.writerows(summary.items())
