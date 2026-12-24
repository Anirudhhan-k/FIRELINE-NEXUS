"""Shared integration data contract & unit/CRS conversion helpers.

Milestone 1 contract between:
  - Member 1 (Data Engineering exported arrays & metadata)
  - Member 2 (Physics-based SimulationController in core/)
  - Member 3 (Predictive AI in predictive_ai/)
  - Member 4 (Contract documented for Milestone 2; untouched here)

Strict validation rules:
  - Grid shapes must match across every 2D array in a bundle.
  - CRS and resolution must be explicit and finite.
  - Units are normalized strictly at adapter boundaries.
  - Missing/invalid/outdated data are explicitly tracked, never hidden.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Explicit cross-member semantic & unit mappings
# ---------------------------------------------------------------------------

# Member 1 metadata.json vegetation_codes:
#   0=sparse, 1=grassland, 2=shrubland, 3=forest, 4=water
# Member 2 Landscape / FuelEngine fuel_type:
#   0=Non-fuel, 1=Grass, 2=Shrub, 3=Forest, 4=Sparse vegetation
MEMBER1_VEG_TO_MEMBER2_FUEL: dict[int, int] = {
    0: 4,  # sparse -> Sparse vegetation (burnable)
    1: 1,  # grassland -> Grass (burnable)
    2: 2,  # shrubland -> Shrub (burnable)
    3: 3,  # forest -> Forest (burnable)
    4: 0,  # water -> Non-fuel (non-burnable)
}

# Member 2 / Member 3 normalized 0-1 fuel density proxy per Member 2 fuel_type.
# Derived from core.landscape.Landscape.DEFAULT_FUEL_LOADS_KG_M2 / max_load (1.25 kg/m^2).
MEMBER2_FUEL_TYPE_TO_LOAD_KG_M2: dict[int, float] = {
    0: 0.0,
    1: 0.35,
    2: 0.75,
    3: 1.25,
    4: 0.20,
}

# Illustrative initial moisture fraction by Member 2 fuel_type (when Member 1
# does not export fuel moisture separately from atmospheric RH).
MEMBER2_FUEL_TYPE_DEFAULT_MOISTURE: dict[int, float] = {
    0: 0.0,
    1: 0.19,
    2: 0.24,
    3: 0.285,
    4: 0.165,
}

DEFAULT_WIND_DIRECTION_NOTE = (
    "Member 1 weather export omits wind direction; callers must supply an "
    "explicit scenario wind direction (never silently treated as observed)."
)

# Member 3 fire-state encoding (from predictive_ai/visualization.py & risk_model.py)
M3_FIRE_UNBURNED = 0
M3_FIRE_BURNING = 1
M3_FIRE_BURNED = 2
M3_FIRE_EXTINGUISHED = 3
M3_FIRE_NON_BURNABLE = 4

COMPASS_16 = (
    "N", "NNE", "NE", "ENE",
    "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW",
    "W", "WNW", "NW", "NNW",
)


# ---------------------------------------------------------------------------
# Unit, Wind-Convention & Coordinate Conversions
# ---------------------------------------------------------------------------


def kmh_to_ms(value: float | np.ndarray) -> float | np.ndarray:
    """Convert wind speed from km/h to m/s."""
    arr = np.asarray(value, dtype=np.float64)
    if not np.isfinite(arr).all() or np.any(arr < 0):
        raise ValueError("wind speed (km/h) must be finite and non-negative")
    converted = arr / 3.6
    return float(converted) if np.isscalar(value) else converted.astype(np.float32)


def ms_to_kmh(value: float | np.ndarray) -> float | np.ndarray:
    """Convert wind speed from m/s to km/h."""
    arr = np.asarray(value, dtype=np.float64)
    if not np.isfinite(arr).all() or np.any(arr < 0):
        raise ValueError("wind speed (m/s) must be finite and non-negative")
    converted = arr * 3.6
    return float(converted) if np.isscalar(value) else converted.astype(np.float32)


def ccw_east_toward_to_met_from(angle_deg: float | np.ndarray) -> float | np.ndarray:
    """Convert Member 2 wind direction -> Member 3 meteorological FROM direction.

    Member 2 (`core/wind.py`): degrees CCW from East, direction wind blows TOWARD.
        0=E, 90=N, 180=W, 270=S.
    Member 3 (`predictive_ai/risk_model.py`, `spread_prediction.py`):
        meteorological bearing CW from North, direction wind blows FROM.
        0=from N (blowing S), 90=from E (blowing W), 180=from S (blowing N), 270=from W (blowing E).

    Formula:
        toward_cw_north = (90 - toward_ccw_east) % 360
        from_cw_north   = (toward_cw_north + 180) % 360 = (270 - toward_ccw_east) % 360
    """
    arr = np.asarray(angle_deg, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("wind direction must be finite")
    met_from = np.mod(270.0 - arr, 360.0)
    return float(met_from) if np.isscalar(angle_deg) else met_from.astype(np.float32)


def met_from_to_ccw_east_toward(angle_deg: float | np.ndarray) -> float | np.ndarray:
    """Inverse of ``ccw_east_toward_to_met_from`` (exact involution)."""
    arr = np.asarray(angle_deg, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("wind direction must be finite")
    toward_ccw = np.mod(270.0 - arr, 360.0)
    return float(toward_ccw) if np.isscalar(angle_deg) else toward_ccw.astype(np.float32)


def ms_to_compass(met_from_deg: float) -> str:
    """Convert meteorological FROM bearing (CW from North) to 16-point compass string."""
    if not np.isfinite(met_from_deg):
        raise ValueError("bearing must be finite")
    idx = int(round((float(met_from_deg) % 360.0) / 22.5)) % 16
    return COMPASS_16[idx]


def utm43n_to_wgs84(easting_m: float, northing_m: float) -> tuple[float, float]:
    """Analytical WGS-84 inverse Transverse Mercator projection for UTM Zone 43N (EPSG:32643).

    Returns ``(latitude_deg, longitude_deg)``. Accurate to sub-metre without
    requiring ``pyproj``.
    """
    a = 6378137.0
    e2 = 0.00669437999014
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    k0 = 0.9996
    lon0_rad = math.radians(75.0)  # Zone 43 central meridian

    x = float(easting_m) - 500000.0
    y = float(northing_m)
    m = y / k0
    mu = m / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * math.sin(8.0 * mu)
    )
    ep2 = e2 / (1.0 - e2)
    sin_p = math.sin(phi1)
    cos_p = math.cos(phi1)
    tan_p = math.tan(phi1)
    c1 = ep2 * cos_p**2
    t1 = tan_p**2
    n1 = a / math.sqrt(1.0 - e2 * sin_p**2)
    r1 = a * (1.0 - e2) / ((1.0 - e2 * sin_p**2) ** 1.5)
    d = x / (n1 * k0)

    lat = phi1 - (n1 * tan_p / r1) * (
        d**2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1**2 - 9.0 * ep2) * d**4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1**2 - 252.0 * ep2 - 3.0 * c1**2)
        * d**6
        / 720.0
    )
    lon = lon0_rad + (
        d
        - (1.0 + 2.0 * t1 + c1) * d**3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1**2 + 8.0 * ep2 + 24.0 * t1**2)
        * d**5
        / 120.0
    ) / cos_p
    return math.degrees(lat), math.degrees(lon)


# ---------------------------------------------------------------------------
# Strict Array Validation Helpers
# ---------------------------------------------------------------------------


def _require_2d_array(
    name: str,
    array: object,
    expected_shape: tuple[int, int],
    *,
    allow_nan: bool = False,
    expected_dtype_kind: Optional[str] = None,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got {arr.ndim}D with shape {arr.shape}")
    if arr.shape != expected_shape:
        raise ValueError(
            f"{name} shape {arr.shape} does not match expected grid shape {expected_shape}"
        )
    if expected_dtype_kind is not None and arr.dtype.kind not in expected_dtype_kind:
        raise ValueError(
            f"{name} dtype {arr.dtype} (kind='{arr.dtype.kind}') not in allowed kinds '{expected_dtype_kind}'"
        )
    if arr.dtype.kind in ("f", "i", "u"):
        if not allow_nan and not np.isfinite(arr).all():
            bad_count = int(np.count_nonzero(~np.isfinite(arr)))
            raise ValueError(f"{name} contains {bad_count} NaN/infinite value(s)")
        finite = arr[np.isfinite(arr)] if allow_nan else arr
        if finite.size:
            if min_value is not None and float(np.min(finite)) < min_value:
                raise ValueError(
                    f"{name} minimum value {float(np.min(finite))} is below allowed {min_value}"
                )
            if max_value is not None and float(np.max(finite)) > max_value:
                raise ValueError(
                    f"{name} maximum value {float(np.max(finite))} exceeds allowed {max_value}"
                )
    return arr


# ---------------------------------------------------------------------------
# Shared Data Contract Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridSpec:
    """Canonical spatial definition shared across Members 1, 2, and 3."""

    rows: int
    cols: int
    resolution_m: float
    crs: str
    bounds: tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)
    affine_transform: tuple[float, float, float, float, float, float]

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    def validate(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError(f"Grid dimensions must be positive, got ({self.rows}, {self.cols})")
        if not np.isfinite(self.resolution_m) or self.resolution_m <= 0:
            raise ValueError(f"resolution_m must be finite and positive, got {self.resolution_m}")
        if not self.crs or not isinstance(self.crs, str):
            raise ValueError("crs must be a non-empty string (e.g. 'EPSG:32643')")
        if len(self.bounds) != 4 or not all(np.isfinite(b) for b in self.bounds):
            raise ValueError(f"bounds must contain 4 finite numbers, got {self.bounds}")
        xmin, ymin, xmax, ymax = self.bounds
        if xmin >= xmax or ymin >= ymax:
            raise ValueError(f"invalid bounds ordering: {self.bounds}")
        expected_w = xmax - xmin
        expected_h = ymax - ymin
        if abs(expected_w - self.cols * self.resolution_m) > 1e-3:
            raise ValueError(
                f"bounds width {expected_w} does not match cols*resolution_m={self.cols * self.resolution_m}"
            )
        if abs(expected_h - self.rows * self.resolution_m) > 1e-3:
            raise ValueError(
                f"bounds height {expected_h} does not match rows*resolution_m={self.rows * self.resolution_m}"
            )

    def cell_center_crs(self, row: int, col: int) -> tuple[float, float]:
        """Return (x_easting_m, y_northing_m) for the center of grid cell [row, col]."""
        xmin, _ymin, _xmax, ymax = self.bounds
        x = xmin + (col + 0.5) * self.resolution_m
        y = ymax - (row + 0.5) * self.resolution_m
        return (float(x), float(y))

    def cell_center_wgs84(self, row: int, col: int) -> tuple[float, float]:
        """Return (lat, lon) in WGS-84 for EPSG:32643 grids."""
        if self.crs.upper() != "EPSG:32643":
            raise ValueError(
                f"WGS-84 conversion implemented for EPSG:32643 only, got '{self.crs}'"
            )
        x, y = self.cell_center_crs(row, col)
        return utm43n_to_wgs84(x, y)

    def crop(self, row_start: int, col_start: int, height: int, width: int) -> "GridSpec":
        """Return an exact sub-grid GridSpec preserving CRS, resolution, and pixel centers."""
        if (
            row_start < 0
            or col_start < 0
            or row_start + height > self.rows
            or col_start + width > self.cols
        ):
            raise ValueError("Crop window exceeds parent GridSpec bounds")
        xmin, _ymin, _xmax, ymax = self.bounds
        new_xmin = xmin + col_start * self.resolution_m
        new_xmax = new_xmin + width * self.resolution_m
        new_ymax = ymax - row_start * self.resolution_m
        new_ymin = new_ymax - height * self.resolution_m
        return GridSpec(
            rows=height,
            cols=width,
            resolution_m=self.resolution_m,
            crs=self.crs,
            bounds=(new_xmin, new_ymin, new_xmax, new_ymax),
            affine_transform=(self.resolution_m, 0.0, new_xmin, 0.0, -self.resolution_m, new_ymax),
        )


@dataclass
class ProvenanceInfo:
    """Explicit data lineage, freshness, and assumption warnings."""

    scenario_id: str
    source: str
    synthetic: bool
    timestamp_utc: str
    age_hours: Optional[float] = None
    outdated: bool = False
    warnings: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)


@dataclass
class EnvironmentBundle:
    """Normalized environmental arrays produced from Member 1 exports.

    Standardized units:
        - elevation_m: float32 (metres)
        - slope_deg: float32 (degrees, 0-90)
        - aspect_deg: float32 (degrees CW from North, uphill direction)
        - fuel_type_m2: uint8 (Member 2 coding: 0=Non-fuel, 1=Grass, 2=Shrub, 3=Forest, 4=Sparse)
        - veg_code_m1: uint8 (Original Member 1 coding: 0=sparse, 1=grass, 2=shrub, 3=forest, 4=water)
        - is_burnable: bool (True where fuel_type_m2 != 0)
        - fuel_load_kg_m2: float32 (kg/m^2, >= 0)
        - fuel_density_norm: float32 (0-1 normalized fuel load proxy for Member 3)
        - fuel_moisture: float32 (0-1 fraction)
        - temperature_c: float32 (degrees Celsius)
        - humidity_pct: float32 (0-100 percent relative humidity)
        - wind_speed_m_s: float32 (m/s, converted from Member 1 km/h)
        - wind_direction_ccw_east_toward: float32 (Member 2 convention, 0=E, 90=N)
        - wind_direction_source: str ('entered_scenario' | 'observed' | 'missing_default')
        - validity_mask: bool (True where all Member 1 inputs were valid)
        - confidence_grid: float32 (Member 1 provenance/freshness score, NOT fire risk)
        - historical_fire: uint8 (separate historical occurrence layer; NOT active fire)
    """

    grid: GridSpec
    provenance: ProvenanceInfo
    elevation_m: np.ndarray
    slope_deg: np.ndarray
    aspect_deg: np.ndarray
    veg_code_m1: np.ndarray
    fuel_type_m2: np.ndarray
    is_burnable: np.ndarray
    fuel_load_kg_m2: np.ndarray
    fuel_density_norm: np.ndarray
    fuel_moisture: np.ndarray
    temperature_c: np.ndarray
    humidity_pct: np.ndarray
    wind_speed_m_s: np.ndarray
    wind_direction_ccw_east_toward: np.ndarray
    wind_direction_source: str
    validity_mask: np.ndarray
    confidence_grid: np.ndarray
    historical_fire: Optional[np.ndarray] = None

    def validate(self) -> None:
        self.grid.validate()
        s = self.grid.shape
        _require_2d_array("elevation_m", self.elevation_m, s, expected_dtype_kind="f")
        _require_2d_array("slope_deg", self.slope_deg, s, expected_dtype_kind="f", min_value=0.0, max_value=90.0)
        _require_2d_array("aspect_deg", self.aspect_deg, s, expected_dtype_kind="f", min_value=0.0, max_value=360.0)
        _require_2d_array("veg_code_m1", self.veg_code_m1, s, expected_dtype_kind="ui", min_value=0, max_value=4)
        _require_2d_array("fuel_type_m2", self.fuel_type_m2, s, expected_dtype_kind="ui", min_value=0, max_value=4)
        _require_2d_array("is_burnable", self.is_burnable, s, expected_dtype_kind="b")
        _require_2d_array("fuel_load_kg_m2", self.fuel_load_kg_m2, s, expected_dtype_kind="f", min_value=0.0)
        _require_2d_array("fuel_density_norm", self.fuel_density_norm, s, expected_dtype_kind="f", min_value=0.0, max_value=1.0)
        _require_2d_array("fuel_moisture", self.fuel_moisture, s, expected_dtype_kind="f", min_value=0.0, max_value=1.0)
        _require_2d_array("temperature_c", self.temperature_c, s, expected_dtype_kind="f", min_value=-100.0, max_value=100.0)
        _require_2d_array("humidity_pct", self.humidity_pct, s, expected_dtype_kind="f", min_value=0.0, max_value=100.0)
        _require_2d_array("wind_speed_m_s", self.wind_speed_m_s, s, expected_dtype_kind="f", min_value=0.0)
        _require_2d_array(
            "wind_direction_ccw_east_toward",
            self.wind_direction_ccw_east_toward,
            s,
            expected_dtype_kind="f",
            min_value=0.0,
            max_value=360.0,
        )
        _require_2d_array("validity_mask", self.validity_mask, s, expected_dtype_kind="b")
        _require_2d_array("confidence_grid", self.confidence_grid, s, expected_dtype_kind="f", min_value=0.0, max_value=1.0)
        if self.historical_fire is not None:
            _require_2d_array("historical_fire", self.historical_fire, s, expected_dtype_kind="ui")
        if np.any(self.is_burnable != (self.fuel_type_m2 != 0)):
            raise ValueError("is_burnable must equal (fuel_type_m2 != 0)")
        if np.any(self.fuel_load_kg_m2[~self.is_burnable] != 0.0):
            raise ValueError("non-burnable cells must have zero fuel_load_kg_m2")


@dataclass
class FireStateSnapshot:
    """Validated output snapshot from Member 2 (`SimulationController`)."""

    scenario_id: str
    grid: GridSpec
    simulation_time_s: float
    fire_state_m2: np.ndarray  # uint8: 0=UNBURNED, 1=BURNING, 2=BURNED
    fire_state_m3: np.ndarray  # uint8: 0=UNBURNED, 1=BURNING, 2=BURNED, 4=NON_BURNABLE
    is_burnable: np.ndarray
    remaining_fuel_kg_m2: np.ndarray
    fuel_moisture: np.ndarray
    intensity_norm: np.ndarray
    fireline_intensity_kw_m: np.ndarray
    active_fire_count: int
    burned_area_cells: int
    burned_area_ha: float
    perimeter_length_m: float
    spread_rate_m2_s: float
    temperature_c: float
    humidity_pct: float
    rainfall_mm_hr: float
    wind_speed_m_s: float
    wind_direction_ccw_east_toward: float

    def validate(self) -> None:
        self.grid.validate()
        s = self.grid.shape
        if not np.isfinite(self.simulation_time_s) or self.simulation_time_s < 0:
            raise ValueError("simulation_time_s must be finite and non-negative")
        _require_2d_array("fire_state_m2", self.fire_state_m2, s, expected_dtype_kind="ui", min_value=0, max_value=2)
        _require_2d_array("fire_state_m3", self.fire_state_m3, s, expected_dtype_kind="ui", min_value=0, max_value=4)
        _require_2d_array("is_burnable", self.is_burnable, s, expected_dtype_kind="b")
        _require_2d_array("remaining_fuel_kg_m2", self.remaining_fuel_kg_m2, s, expected_dtype_kind="f", min_value=0.0)
        _require_2d_array("fuel_moisture", self.fuel_moisture, s, expected_dtype_kind="f", min_value=0.0, max_value=1.0)
        _require_2d_array("intensity_norm", self.intensity_norm, s, expected_dtype_kind="f", min_value=0.0, max_value=1.0)
        _require_2d_array("fireline_intensity_kw_m", self.fireline_intensity_kw_m, s, expected_dtype_kind="f", min_value=0.0)


@dataclass
class PredictionInput:
    """Exact payload contract validated before calling Member 3 (`predictive_ai`)."""

    scenario_id: str
    grid: GridSpec
    environment: dict[str, np.ndarray]  # exact keys expected by predictive_ai
    window_origin: tuple[int, int]  # (row_start, col_start) relative to parent grid
    is_cropped_window: bool
    warnings: list[str] = field(default_factory=list)

    def validate(self) -> None:
        self.grid.validate()
        required_keys = (
            "fuel",
            "moisture",
            "slope",
            "wind_speed",
            "wind_direction",
            "temperature",
            "fire_state",
            "burnable_mask",
        )
        missing = [k for k in required_keys if k not in self.environment]
        if missing:
            raise ValueError(f"PredictionInput missing required key(s): {missing}")
        s = self.grid.shape
        _require_2d_array("fuel", self.environment["fuel"], s, expected_dtype_kind="f", min_value=0.0, max_value=1.0)
        _require_2d_array("moisture", self.environment["moisture"], s, expected_dtype_kind="f", min_value=0.0, max_value=1.0)
        _require_2d_array("slope", self.environment["slope"], s, expected_dtype_kind="f", min_value=0.0, max_value=90.0)
        _require_2d_array("wind_speed", self.environment["wind_speed"], s, expected_dtype_kind="f", min_value=0.0)
        _require_2d_array("wind_direction", self.environment["wind_direction"], s, expected_dtype_kind="f", min_value=0.0, max_value=360.0)
        _require_2d_array("temperature", self.environment["temperature"], s, expected_dtype_kind="f", min_value=-100.0, max_value=100.0)
        _require_2d_array("fire_state", self.environment["fire_state"], s, expected_dtype_kind="ui", min_value=0, max_value=4)
        _require_2d_array("burnable_mask", self.environment["burnable_mask"], s, expected_dtype_kind="b")


@dataclass
class PredictionOutput:
    """Validated real output returned by Member 3 (`predictive_ai`)."""

    scenario_id: str
    grid: GridSpec
    window_grid: Optional[GridSpec]
    window_origin: tuple[int, int]
    risk_map: np.ndarray  # native grid shape; NaN on non-burnable cells
    risk_class: np.ndarray  # native grid shape; string labels
    predicted_fire: dict[int, np.ndarray]  # forecast_minutes -> 64x64 uint8 state
    burn_probability: np.ndarray  # 64x64 float [0,1] from Monte Carlo CA
    uncertainty_map: np.ndarray  # 64x64 Bernoulli variance p*(1-p)
    monte_carlo_statistics: dict[str, Any]
    random_forest_status: dict[str, Any]
    evaluation_metrics: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    data_status: str = "synthetic_prototype_not_calibrated"


@dataclass
class SuppressionIntervention:
    """Validated, commander-approved intervention sent to Member 2.

    Coordinates are always ``(row, col)`` indices on the authoritative physics
    grid.  The intervention is an academic simulation control, not a claim of
    verified real-world suppression effectiveness.
    """

    scenario_id: str
    cells: list[tuple[int, int]]
    approved: bool
    intervention_id: str = ""
    approved_by: str = "incident_commander"
    efficacy: float = 1.0
    rationale: str = ""

    def validate(self, grid: GridSpec) -> None:
        grid.validate()
        if not self.scenario_id:
            raise ValueError("suppression intervention requires scenario_id")
        if not self.approved:
            raise ValueError("only approved suppression interventions may be applied")
        if not self.cells:
            raise ValueError("suppression intervention requires at least one cell")
        if not np.isfinite(self.efficacy) or not 0.0 <= self.efficacy <= 1.0:
            raise ValueError("efficacy must be finite and within [0, 1]")
        for point in self.cells:
            if len(point) != 2:
                raise ValueError(f"intervention cell must be (row, col), got {point}")
            row, col = int(point[0]), int(point[1])
            if not (0 <= row < grid.rows and 0 <= col < grid.cols):
                raise ValueError(f"intervention cell {(row, col)} is outside grid {grid.shape}")


@dataclass
class ResponseCoordination:
    """Normalized result returned by the Member 4 coordination adapter."""

    scenario_id: str
    incident_records: list[dict[str, Any]]
    available_agents: list[dict[str, Any]]
    assignments_by_fire: dict[str, list[dict[str, Any]]]
    all_assignments_by_fire: dict[str, list[dict[str, Any]]]
    resource_availability: dict[str, Any]
    deployment_routes: list[dict[str, Any]]
    mission_feasibility: list[dict[str, Any]]
    response_priorities: list[dict[str, Any]]
    commander_decisions: list[dict[str, Any]]
    data_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "incident_records": self.incident_records,
            "available_agents": self.available_agents,
            "assignments_by_fire": self.assignments_by_fire,
            "all_assignments_by_fire": self.all_assignments_by_fire,
            "resource_availability": self.resource_availability,
            "deployment_routes": self.deployment_routes,
            "mission_feasibility": self.mission_feasibility,
            "response_priorities": self.response_priorities,
            "commander_decisions": self.commander_decisions,
            "data_warnings": self.data_warnings,
        }
