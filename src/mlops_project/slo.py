"""slo.yaml: the availability objective, its error budget and the burn-rate threshold."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .config import PROJECT_ROOT


def load_slo(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or PROJECT_ROOT / "slo.yaml").read_text(encoding="utf-8"))


def budget_minutes(target: float, window_days: int) -> float:
    """The failure the target allows over the window, in minutes of total outage."""
    return round((1.0 - target) * window_days * 24 * 60, 6)


def burn_threshold(target: float, burn_rate: float) -> float:
    """The error ratio at which the budget burns `burn_rate` times too fast."""
    return round(burn_rate * (1.0 - target), 6)


def format_budget(slo: dict[str, Any]) -> str:
    objective = slo["objectives"]["availability"]
    target, days = float(objective["target"]), int(objective["window_days"])
    minutes = budget_minutes(target, days)
    lines = [
        f"  availability of {objective['route']}: target {target:.3%} over {days} days",
        f"    valid: {objective['sli']['valid']}",
        f"    good : {objective['sli']['good']}",
        f"  error budget = (1 - {target}) x {days} d x 1440 min/d "
        f"= {1 - target:.4f} x {days * 1440:,} min = {minutes:g} min "
        f"({int(minutes // 60)} h {round(minutes % 60):d} min)",
    ]
    for alert in slo.get("burn_rate_alerts", []):
        lines.append(f"  burn-rate alert {alert['name']}: {alert['burn_rate']}x over "
                     f"{alert['long_window']} and {alert['short_window']} -> error ratio > "
                     f"{burn_threshold(target, float(alert['burn_rate'])):g} ({alert['severity']})")
    return "\n".join(lines)
