from __future__ import annotations

from enum import IntEnum
from numbers import Integral, Real
from typing import Iterable, Optional, Sequence

import numpy as np


class FireState(IntEnum):
    """Fundamental cell states."""

    UNBURNED = 0
    BURNING = 1
    BURNED = 2


UNBURNED = FireState.UNBURNED
BURNING = FireState.BURNING
BURNED = FireState.BURNED


class FireStateManager:
    """Manage fire-cell lifecycle without implementing fire propagation.

    Grid indexing is ``[row, col]``. Arrays use seconds for time values.
    ``np.inf`` in ``ignition_time`` means a cell has never ignited.
    """

    UNBURNED = FireState.UNBURNED
    BURNING = FireState.BURNING
    BURNED = FireState.BURNED

    def __init__(
        self,
        shape: tuple[int, int] | Sequence[int],
        default_burn_duration: float = 60.0,
        *,
        burnable_mask: Optional[np.ndarray] = None,
        burn_duration: Optional[np.ndarray | float] = None,
        **legacy_options: object,
    ) -> None:
        if "burn_duration_array" in legacy_options:
            if burn_duration is not None:
                raise ValueError(
                    "provide only one of burn_duration and burn_duration_array"
                )
            burn_duration = legacy_options["burn_duration_array"]  # type: ignore[assignment]
        unknown_options = set(legacy_options) - {"burn_duration_array"}
        if unknown_options:
            names = ", ".join(sorted(unknown_options))
            raise ValueError(f"unknown constructor option(s): {names}")

        if isinstance(shape, (str, bytes)):
            raise ValueError("shape must be a two-item (rows, cols) sequence")
        try:
            normalized_shape = tuple(shape)
        except TypeError as exc:
            raise ValueError(
                "shape must be a two-item (rows, cols) sequence"
            ) from exc
        if len(normalized_shape) != 2:
            raise ValueError("shape must be a two-item (rows, cols) sequence")
        rows, cols = normalized_shape
        if (
            not isinstance(rows, Integral)
            or isinstance(rows, bool)
            or not isinstance(cols, Integral)
            or isinstance(cols, bool)
            or rows <= 0
            or cols <= 0
        ):
            raise ValueError("grid dimensions must be positive integers")

        self.shape = (int(rows), int(cols))
        self.default_burn_duration = self._validate_duration_value(
            default_burn_duration,
            "default_burn_duration",
        )

        if burnable_mask is None:
            burnable = np.ones(self.shape, dtype=np.bool_)
        else:
            burnable = np.asarray(burnable_mask)
            if burnable.shape != self.shape:
                raise ValueError(
                    f"burnable_mask shape {burnable.shape} does not match grid shape {self.shape}"
                )
            if burnable.dtype != np.bool_:
                if not np.all(np.isin(burnable, (0, 1))):
                    raise ValueError("burnable_mask must contain only boolean values")
                burnable = burnable.astype(np.bool_)
            else:
                burnable = burnable.copy()
        if burnable.dtype != np.bool_:
            raise ValueError("burnable_mask must contain boolean values")
        self.burnable_mask = burnable

        if burn_duration is None:
            duration = np.full(
                self.shape,
                self.default_burn_duration,
                dtype=np.float32,
            )
        elif np.isscalar(burn_duration):
            scalar_duration = self._validate_duration_value(
                burn_duration, "burn_duration"
            )
            duration = np.full(self.shape, scalar_duration, dtype=np.float32)
        else:
            duration_array = np.asarray(burn_duration)
            if duration_array.shape != self.shape:
                raise ValueError(
                    f"burn_duration shape {duration_array.shape} does not match grid shape {self.shape}"
                )
            if not np.issubdtype(duration_array.dtype, np.number):
                raise ValueError("burn_duration must contain numeric values")
            duration = duration_array.astype(np.float32)
            if np.any(~np.isfinite(duration)) or np.any(duration < 0):
                raise ValueError("burn_duration values must be finite and non-negative")
            if np.any((duration[self.burnable_mask] <= 0)):
                raise ValueError("burnable cells must have positive burn duration")
            if np.any(duration[~self.burnable_mask] != 0):
                raise ValueError("non-fuel cells must have zero burn duration")

        duration[~self.burnable_mask] = 0.0
        if np.any((duration[self.burnable_mask] <= 0)):
            raise ValueError("burnable cells must have positive burn duration")
        self.burn_duration = duration

        self.state = np.full(
            self.shape, FireState.UNBURNED, dtype=np.uint8
        )
        self.burn_time = np.zeros(self.shape, dtype=np.float32)
        self.ignition_time = np.full(
            self.shape, np.inf, dtype=np.float32
        )
        self.simulation_time = 0.0
        self.validate()

    @staticmethod
    def _validate_duration_value(value: object, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a positive finite number")
        duration = float(value)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError(f"{name} must be a positive finite number")
        return duration

    def _validate_coordinate(self, row: int, col: int) -> None:
        if (
            isinstance(row, bool)
            or isinstance(col, bool)
            or not isinstance(row, Integral)
            or not isinstance(col, Integral)
        ):
            raise ValueError("row and col must be integers")
        if row < 0 or row >= self.shape[0] or col < 0 or col >= self.shape[1]:
            raise IndexError(
                f"coordinate ({row}, {col}) is outside grid shape {self.shape}"
            )

    @staticmethod
    def _validate_time(value: object, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite non-negative number")
        timestamp = float(value)
        if not np.isfinite(timestamp) or timestamp < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        if abs(timestamp) > float(np.finfo(np.float32).max):
            raise ValueError(f"{name} is too large for float32 timers")
        float32_timestamp = np.float32(timestamp)
        if timestamp > 0 and float32_timestamp == 0:
            raise ValueError(f"{name} is too small for float32 timers")
        return timestamp

    def ignite(self, row: int, col: int, current_time: float = 0.0) -> bool:
        """Ignite one eligible cell and return whether ignition occurred."""
        self._validate_coordinate(row, col)
        timestamp = self._validate_time(current_time, "current_time")

        if not self.burnable_mask[row, col]:
            return False
        if self.state[row, col] != FireState.UNBURNED:
            return False
        if timestamp < self.simulation_time:
            raise ValueError(
                "current_time cannot be earlier than the current simulation time"
            )

        self.state[row, col] = FireState.BURNING
        self.burn_time[row, col] = 0.0
        self.ignition_time[row, col] = timestamp
        self.simulation_time = max(self.simulation_time, timestamp)
        return True

    def ignite_multiple(
        self,
        points: Iterable[Sequence[int]],
        current_time: float = 0.0,
    ) -> list[tuple[int, int]]:
        """Ignite eligible coordinates and return successful coordinates."""
        timestamp = self._validate_time(current_time, "current_time")
        successful: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()

        for point in points:
            if not isinstance(point, (tuple, list, np.ndarray)) or len(point) != 2:
                raise ValueError("each ignition point must contain (row, col)")
            row, col = int(point[0]), int(point[1])
            if (
                isinstance(point[0], bool)
                or isinstance(point[1], bool)
                or not isinstance(point[0], Integral)
                or not isinstance(point[1], Integral)
            ):
                raise ValueError("row and col must be integers")
            self._validate_coordinate(row, col)
            coordinate = (row, col)
            if coordinate in seen:
                continue
            seen.add(coordinate)
            if self.ignite(row, col, timestamp):
                successful.append(coordinate)
        return successful

    def update_burning(self, dt: float) -> None:
        """Advance active combustion and simultaneously complete burned cells."""
        interval = self._validate_time(dt, "dt")
        if interval == 0:
            return
        float32_interval = np.float32(interval)
        if not np.isfinite(float32_interval):
            raise ValueError("dt is too large for float32 burn timers")
        next_simulation_time = self.simulation_time + interval
        if not np.isfinite(next_simulation_time):
            raise ValueError("dt would produce an invalid simulation time")

        burning = self.state == FireState.BURNING
        self.burn_time[burning] += float32_interval
        completed = burning & (self.burn_time >= self.burn_duration)
        self.state[completed] = FireState.BURNED
        self.simulation_time = next_simulation_time

    def extinguish(self, mask: np.ndarray) -> int:
        """Mark selected active cells as burned and return their count."""
        selected = np.asarray(mask)
        if selected.shape != self.shape:
            raise ValueError("extinguish mask shape does not match grid")
        if selected.dtype != np.bool_:
            if not np.all(np.isin(selected, (0, 1))):
                raise ValueError("extinguish mask must contain boolean values")
            selected = selected.astype(np.bool_)
        active = selected & (self.state == FireState.BURNING)
        count = int(np.count_nonzero(active))
        self.state[active] = FireState.BURNED
        return count

    def get_burning_mask(self) -> np.ndarray:
        return (self.state == FireState.BURNING).copy()

    def get_burned_mask(self) -> np.ndarray:
        return (self.state == FireState.BURNED).copy()

    def get_unburned_mask(self) -> np.ndarray:
        return (self.state == FireState.UNBURNED).copy()

    def get_state(self) -> np.ndarray:
        """Return a safe copy of the current fire-state grid."""
        return self.state.copy()

    def get_active_fire_count(self) -> int:
        return int(np.count_nonzero(self.state == FireState.BURNING))

    def get_burned_cell_count(self) -> int:
        return int(np.count_nonzero(self.state == FireState.BURNED))

    def get_unburned_cell_count(self) -> int:
        return int(np.count_nonzero(self.state == FireState.UNBURNED))

    def validate(self) -> bool:
        """Validate state, masks and timers; raise ValueError on inconsistency."""
        arrays = (
            ("state", self.state),
            ("burn_time", self.burn_time),
            ("ignition_time", self.ignition_time),
            ("burning_mask", self.get_burning_mask()),
            ("burned_mask", self.get_burned_mask()),
            ("unburned_mask", self.get_unburned_mask()),
            ("burn_duration", self.burn_duration),
            ("burnable_mask", self.burnable_mask),
        )
        for name, array in arrays:
            if array.shape != self.shape:
                raise ValueError(
                    f"{name} shape {array.shape} does not match grid shape {self.shape}"
                )

        if self.state.dtype != np.uint8:
            raise ValueError("state must use uint8 dtype")
        if not np.all(np.isin(self.state, (0, 1, 2))):
            raise ValueError("state contains invalid values")
        if self.burn_time.dtype != np.float32:
            raise ValueError("burn_time must use float32 dtype")
        if self.ignition_time.dtype != np.float32:
            raise ValueError("ignition_time must use float32 dtype")
        if self.burn_duration.dtype != np.float32:
            raise ValueError("burn_duration must use float32 dtype")
        if np.any(~np.isfinite(self.burn_time)) or np.any(self.burn_time < 0):
            raise ValueError("burn_time must contain finite, non-negative values")
        if np.any(~np.isfinite(self.burn_duration)) or np.any(
            self.burn_duration < 0
        ):
            raise ValueError("burn_duration must contain finite, non-negative values")

        burning = self.state == FireState.BURNING
        burned = self.state == FireState.BURNED
        unburned = self.state == FireState.UNBURNED
        if np.any(burning & ~self.burnable_mask):
            raise ValueError("non-fuel cells cannot be burning")
        if np.any(burned & ~self.burnable_mask):
            raise ValueError("non-fuel cells cannot be burned")

        if np.any(self.burn_duration[self.burnable_mask] <= 0):
            raise ValueError("burnable cells must have positive burn duration")
        if np.any(self.burn_duration[~self.burnable_mask] != 0):
            raise ValueError("non-fuel cells must have zero burn duration")

        finite_ignition = np.isfinite(self.ignition_time)
        if np.any(finite_ignition & (self.ignition_time < 0)):
            raise ValueError("ignition_time cannot contain negative timestamps")
        if np.any(unburned & finite_ignition):
            raise ValueError("unburned cells must not have finite ignition times")
        if np.any((burning | burned) & ~finite_ignition):
            raise ValueError("burning and burned cells require finite ignition times")
        if np.any(unburned & (self.burn_time != 0)):
            raise ValueError("unburned cells must have zero burn_time")
        if np.any(
            finite_ignition
            & (self.ignition_time > np.float32(self.simulation_time))
        ):
            raise ValueError("ignition_time cannot exceed simulation_time")

        if not isinstance(self.simulation_time, (float, int)):
            raise ValueError("simulation_time must be numeric")
        if not np.isfinite(self.simulation_time) or self.simulation_time < 0:
            raise ValueError("simulation_time must be finite and non-negative")
        return True

    def reset(self) -> None:
        """Reset all fire state while preserving configuration."""
        self.state.fill(FireState.UNBURNED)
        self.burn_time.fill(0)
        self.ignition_time.fill(np.inf)
        self.simulation_time = 0.0
