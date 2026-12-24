from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Module14Config:
    """Explicit, configurable decision-support assumptions.

    Proximity bands are screening thresholds, not damage probabilities.
    Forecasts are only emitted for horizons covered by Module 13 output.
    """

    project_root: Path = Path(".")
    module13_dir: Path | None = None
    module12_dir: Path | None = None
    input_dir: Path | None = None
    output_dir: Path | None = None
    proximity_critical_m: float = 500.0
    proximity_high_m: float = 2000.0
    forecast_horizons_seconds: tuple[int, ...] = (1800, 3600, 10800, 21600, 43200)
    stale_after_seconds: int = 6 * 3600
    assumptions: tuple[str, ...] = field(default_factory=lambda: (
        "Module 13 outputs are experimental simulations, not validated forecasts.",
        "Exposure means geographic proximity or intersection screening; it does not mean confirmed damage.",
        "Missing population, road, infrastructure, and resource datasets are not replaced with synthetic values.",
        "Routes are not declared safe without current road and hazard information.",
        "Resource allocation is a transparent deterministic greedy baseline and requires human approval.",
    ))

    def __post_init__(self) -> None:
        if self.proximity_critical_m < 0 or self.proximity_high_m < self.proximity_critical_m:
            raise ValueError("proximity thresholds must be non-negative and ordered")
        if self.stale_after_seconds <= 0:
            raise ValueError("stale_after_seconds must be positive")
        if any(h <= 0 for h in self.forecast_horizons_seconds):
            raise ValueError("forecast horizons must be positive")

    @property
    def resolved_module13_dir(self) -> Path:
        return self.module13_dir or self.project_root / "outputs" / "module13"

    @property
    def resolved_module12_dir(self) -> Path:
        return self.module12_dir or self.project_root / "outputs"

    @property
    def resolved_input_dir(self) -> Path:
        return self.input_dir or self.project_root / "data" / "module14"

    @property
    def resolved_output_dir(self) -> Path:
        return self.output_dir or self.project_root / "outputs" / "module14"
