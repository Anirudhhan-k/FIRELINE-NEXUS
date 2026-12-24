from __future__ import annotations

import csv
import json
from numbers import Integral, Real
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Union

import numpy as np


class IgnitionManager:
    """Select and initialize ignition points without performing propagation."""

    SCENARIOS = {
        "SINGLE_POINT",
        "MULTIPLE_POINTS",
        "RANDOM_SINGLE",
        "RANDOM_MULTIPLE",
        "USER_DEFINED",
    }

    def __init__(
        self,
        landscape,
        fire_state_manager,
        random_seed: Optional[int] = None,
    ) -> None:
        burnable = getattr(landscape, "is_burnable", None)
        if burnable is None:
            raise ValueError("landscape must provide is_burnable")
        burnable = np.asarray(burnable)
        if burnable.ndim != 2:
            raise ValueError("landscape.is_burnable must be 2D")
        if burnable.dtype != np.bool_:
            if not np.all(np.isin(burnable, (0, 1))):
                raise ValueError("is_burnable must contain boolean values")
            burnable = burnable.astype(np.bool_)

        if random_seed is not None:
            if (
                isinstance(random_seed, bool)
                or not isinstance(random_seed, (int, np.integer))
                or random_seed < 0
            ):
                raise ValueError("random_seed must be a non-negative integer or None")

        state = getattr(fire_state_manager, "state", None)
        if state is None:
            raise ValueError("fire_state_manager must provide a state array")
        state = np.asarray(state)
        if state.shape != burnable.shape:
            raise ValueError("fire-state shape does not match landscape")

        ignite = getattr(fire_state_manager, "ignite", None)
        ignite_multiple = getattr(fire_state_manager, "ignite_multiple", None)
        get_state = getattr(fire_state_manager, "get_state", None)
        if not callable(ignite) or not callable(ignite_multiple):
            raise ValueError(
                "fire_state_manager must provide ignite() and ignite_multiple()"
            )
        if not callable(get_state):
            raise ValueError("fire_state_manager must provide get_state()")

        self.landscape = landscape
        self.fire_state_manager = fire_state_manager
        self.shape = burnable.shape
        self.burnable_mask = burnable.copy()
        self.random_seed = None if random_seed is None else int(random_seed)
        self._rng = np.random.default_rng(self.random_seed)

        fuel_type = getattr(landscape, "fuel_type", None)
        if fuel_type is None:
            fuel_type = np.where(burnable, 1, 0).astype(np.uint8)
        fuel_type = np.asarray(fuel_type)
        if fuel_type.shape != self.shape:
            raise ValueError("fuel_type shape does not match landscape")
        self.fuel_type = fuel_type.copy()

        self.remaining_fuel = getattr(landscape, "fuel_remaining", None)
        if self.remaining_fuel is None:
            self.remaining_fuel = getattr(
                getattr(landscape, "fuel_engine", None),
                "remaining_fuel",
                None,
            )
        if self.remaining_fuel is not None:
            self.remaining_fuel = np.asarray(self.remaining_fuel)
            if self.remaining_fuel.shape != self.shape:
                raise ValueError(
                    "remaining fuel shape does not match landscape"
                )

        self.geospatial_metadata = getattr(
            landscape, "geospatial_metadata", None
        )
        self.ignition_history: list[dict[str, object]] = []
        self.ignition_scenario = "NONE"
        self._total_requested = 0
        self._accepted_points: list[tuple[int, int]] = []
        self._rejected_points: list[dict[str, object]] = []
        self._successful_ignitions: list[tuple[int, int]] = []
        self._failed_ignitions: list[dict[str, object]] = []

    def _coordinate(
        self, row: object, col: object
    ) -> tuple[int, int]:
        if (
            isinstance(row, (bool, np.bool_))
            or isinstance(col, (bool, np.bool_))
            or not isinstance(row, (int, np.integer))
            or not isinstance(col, (int, np.integer))
        ):
            raise ValueError("row and col must be integers")
        row_int, col_int = int(row), int(col)
        if (
            row_int < 0
            or row_int >= self.shape[0]
            or col_int < 0
            or col_int >= self.shape[1]
        ):
            raise IndexError(
                f"coordinate ({row_int}, {col_int}) outside grid "
                f"{self.shape}"
            )
        return row_int, col_int

    @staticmethod
    def _validate_simulation_time(simulation_time: object) -> float:
        if (
            isinstance(simulation_time, (bool, np.bool_))
            or not isinstance(simulation_time, (Real, np.integer, np.floating))
        ):
            raise ValueError("simulation_time must be a finite non-negative number")
        timestamp = float(simulation_time)
        if not np.isfinite(timestamp) or timestamp < 0:
            raise ValueError("simulation_time must be finite and non-negative")
        return timestamp

    def validate_ignition_point(
        self, row: object, col: object
    ) -> dict[str, object]:
        """Return success and a meaningful reason for an ignition point."""
        try:
            row_int, col_int = self._coordinate(row, col)
        except (IndexError, ValueError) as exc:
            return {
                "success": False,
                "row": row,
                "col": col,
                "reason": str(exc),
            }

        if not self.burnable_mask[row_int, col_int]:
            return {
                "success": False,
                "row": row_int,
                "col": col_int,
                "reason": "Selected cell is not burnable",
            }
        if int(self.fuel_type[row_int, col_int]) == 0:
            return {
                "success": False,
                "row": row_int,
                "col": col_int,
                "reason": "Selected cell has non-fuel classification",
            }
        if self.remaining_fuel is not None:
            remaining = float(self.remaining_fuel[row_int, col_int])
            if not np.isfinite(remaining) or remaining <= 0:
                return {
                    "success": False,
                    "row": row_int,
                    "col": col_int,
                    "reason": "Selected cell has no remaining fuel",
                }

        state = np.asarray(self.fire_state_manager.get_state())
        if state[row_int, col_int] == 1:
            return {
                "success": False,
                "row": row_int,
                "col": col_int,
                "reason": "Selected cell is already burning",
            }
        if state[row_int, col_int] == 2:
            return {
                "success": False,
                "row": row_int,
                "col": col_int,
                "reason": "Selected cell is already burned",
            }
        if state[row_int, col_int] != 0:
            return {
                "success": False,
                "row": row_int,
                "col": col_int,
                "reason": "Selected cell is not in the unburned state",
            }

        return {
            "success": True,
            "row": row_int,
            "col": col_int,
            "reason": "Valid burnable cell",
        }

    def select_ignition_point(
        self, row: object, col: object
    ) -> dict[str, object]:
        result = self.validate_ignition_point(row, col)
        if result["success"]:
            point = (int(result["row"]), int(result["col"]))
            if point not in self._accepted_points:
                self._accepted_points.append(point)
        else:
            self._rejected_points.append(dict(result))
        return result

    def select_multiple_ignition_points(
        self, points: Iterable[Sequence[int]]
    ) -> dict[str, list[dict[str, object]] | list[tuple[int, int]]]:
        accepted: list[tuple[int, int]] = []
        rejected: list[dict[str, object]] = []
        seen: set[tuple[int, int]] = set()

        try:
            point_list = list(points)
        except TypeError as exc:
            raise ValueError("points must be an iterable of (row, col)") from exc

        for point in point_list:
            if (
                not isinstance(point, (tuple, list, np.ndarray))
                or len(point) != 2
            ):
                result = {
                    "success": False,
                    "row": None,
                    "col": None,
                    "reason": "Point must contain (row, col)",
                }
                rejected.append(result)
                self._rejected_points.append(dict(result))
                continue
            result = self.validate_ignition_point(point[0], point[1])
            if not result["success"]:
                rejected.append(result)
                self._rejected_points.append(dict(result))
                continue
            coordinate = (int(result["row"]), int(result["col"]))
            if coordinate not in seen:
                seen.add(coordinate)
                accepted.append(coordinate)
                if coordinate not in self._accepted_points:
                    self._accepted_points.append(coordinate)
            else:
                duplicate = {
                    "success": False,
                    "row": coordinate[0],
                    "col": coordinate[1],
                    "reason": "Duplicate coordinate",
                }
                rejected.append(duplicate)
                self._rejected_points.append(dict(duplicate))

        return {"accepted": accepted, "rejected": rejected}

    def select_random_ignition_point(
        self,
    ) -> dict[str, object]:
        candidates = np.argwhere(self.burnable_mask)
        if not candidates.size:
            result = {
                "success": False,
                "row": None,
                "col": None,
                "reason": "Landscape has no burnable cells",
            }
            self._rejected_points.append(dict(result))
            return result

        valid_candidates = []
        for row, col in candidates:
            result = self.validate_ignition_point(row, col)
            if result["success"]:
                valid_candidates.append((int(row), int(col)))
        if not valid_candidates:
            result = {
                "success": False,
                "row": None,
                "col": None,
                "reason": "No eligible unburned burnable cells",
            }
            self._rejected_points.append(dict(result))
            return result

        index = int(self._rng.integers(len(valid_candidates)))
        row, col = valid_candidates[index]
        result = {
            "success": True,
            "row": row,
            "col": col,
            "reason": "Random eligible burnable cell",
        }
        if (row, col) not in self._accepted_points:
            self._accepted_points.append((row, col))
        return result

    def select_random_ignition_points(
        self, count: int
    ) -> dict[str, list[tuple[int, int]] | list[dict[str, object]]]:
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 0
        ):
            raise ValueError("count must be a non-negative integer")
        count = int(count)

        eligible = [
            (int(row), int(col))
            for row, col in np.argwhere(self.burnable_mask)
            if self.validate_ignition_point(row, col)["success"]
        ]
        if count > len(eligible):
            result = {
                "success": False,
                "row": None,
                "col": None,
                "reason": (
                    f"Requested count {count} exceeds "
                    f"{len(eligible)} available burnable cells"
                ),
            }
            self._rejected_points.append(dict(result))
            return {"accepted": [], "rejected": [result]}

        if count == 0:
            return {"accepted": [], "rejected": []}
        indices = self._rng.choice(len(eligible), size=count, replace=False)
        accepted = [eligible[int(index)] for index in indices]
        for point in accepted:
            if point not in self._accepted_points:
                self._accepted_points.append(point)
        return {"accepted": accepted, "rejected": []}

    def ignite(
        self,
        row: object,
        col: object,
        simulation_time: float = 0.0,
    ) -> dict[str, object]:
        timestamp = self._validate_simulation_time(simulation_time)
        result = self.validate_ignition_point(row, col)
        self._total_requested += 1
        if not result["success"]:
            event = {
                "row": result["row"],
                "col": result["col"],
                "simulation_time": timestamp,
                "ignition_type": "MANUAL",
                "status": "FAILED",
                "reason": result["reason"],
            }
            self.ignition_history.append(event)
            self._failed_ignitions.append(event)
            self._rejected_points.append(dict(result))
            return event

        row_int = int(result["row"])
        col_int = int(result["col"])
        try:
            accepted = bool(
                self.fire_state_manager.ignite(
                    row_int,
                    col_int,
                    current_time=timestamp,
                )
            )
        except (IndexError, ValueError) as exc:
            event = {
                "row": row_int,
                "col": col_int,
                "simulation_time": timestamp,
                "ignition_type": "MANUAL",
                "status": "FAILED",
                "reason": str(exc),
            }
            self.ignition_history.append(event)
            self._failed_ignitions.append(event)
            return event

        event = {
            "row": row_int,
            "col": col_int,
            "simulation_time": timestamp,
            "ignition_type": "MANUAL",
            "status": "IGNITED" if accepted else "FAILED",
            "reason": "Ignition accepted" if accepted else "Module 2 rejected ignition",
        }
        self.ignition_history.append(event)
        if accepted:
            coordinate = (row_int, col_int)
            if coordinate not in self._accepted_points:
                self._accepted_points.append(coordinate)
            if coordinate not in self._successful_ignitions:
                self._successful_ignitions.append(coordinate)
        else:
            self._failed_ignitions.append(event)
        return event

    def ignite_multiple(
        self,
        points: Iterable[Sequence[int]],
        simulation_time: float = 0.0,
    ) -> list[dict[str, object]]:
        timestamp = self._validate_simulation_time(simulation_time)
        selection = self.select_multiple_ignition_points(points)
        accepted = selection["accepted"]
        events: list[dict[str, object]] = []
        for row, col in accepted:
            events.append(
                self.ignite(row, col, simulation_time=timestamp)
            )
        for rejected in selection["rejected"]:
            event = {
                "row": rejected["row"],
                "col": rejected["col"],
                "simulation_time": timestamp,
                "ignition_type": "MANUAL",
                "status": "FAILED",
                "reason": rejected["reason"],
            }
            self.ignition_history.append(event)
            self._failed_ignitions.append(event)
            self._rejected_points.append(dict(rejected))
            self._total_requested += 1
        return events

    def initialize_ignition(
        self,
        scenario: str,
        simulation_time: float = 0.0,
        *,
        points: Optional[Iterable[Sequence[int]]] = None,
        count: int = 1,
        point: Optional[Sequence[int]] = None,
    ) -> dict[str, object]:
        if not isinstance(scenario, str):
            raise ValueError("scenario must be a string")
        key = scenario.upper()
        if key not in self.SCENARIOS:
            raise ValueError(
                f"unknown ignition scenario: {scenario}. "
                f"Choose from {sorted(self.SCENARIOS)}"
            )

        self.ignition_scenario = key
        if key == "SINGLE_POINT":
            if point is None:
                raise ValueError("SINGLE_POINT requires point")
            if len(point) != 2:
                raise ValueError("point must contain (row, col)")
            events = [self.ignite(point[0], point[1], simulation_time)]
        elif key in ("MULTIPLE_POINTS", "USER_DEFINED"):
            if points is None:
                raise ValueError(f"{key} requires points")
            events = self.ignite_multiple(points, simulation_time)
        elif key == "RANDOM_SINGLE":
            selected = self.select_random_ignition_point()
            if not selected["success"]:
                events = [
                    {
                        "row": None,
                        "col": None,
                        "simulation_time": float(simulation_time),
                        "ignition_type": "RANDOM",
                        "status": "FAILED",
                        "reason": selected["reason"],
                    }
                ]
                self.ignition_history.append(events[0])
                self._failed_ignitions.append(events[0])
            else:
                event = self.ignite(
                    selected["row"],
                    selected["col"],
                    simulation_time,
                )
                event["ignition_type"] = "RANDOM"
                events = [event]
        elif key == "RANDOM_MULTIPLE":
            selection = self.select_random_ignition_points(count)
            events = []
            for row, col in selection["accepted"]:
                event = self.ignite(row, col, simulation_time)
                event["ignition_type"] = "RANDOM"
                events.append(event)
            for rejected in selection["rejected"]:
                event = {
                    "row": rejected["row"],
                    "col": rejected["col"],
                    "simulation_time": float(simulation_time),
                    "ignition_type": "RANDOM",
                    "status": "FAILED",
                    "reason": rejected["reason"],
                }
                self.ignition_history.append(event)
                self._failed_ignitions.append(event)
        else:
            events = []
        return {
            "scenario": key,
            "simulation_time": float(simulation_time),
            "events": events,
        }

    def convert_geographic_to_grid(
        self,
        latitude: float,
        longitude: float,
    ) -> tuple[int, int]:
        """Convert geographic coordinates only if explicit bounds exist."""
        if not isinstance(self.geospatial_metadata, Mapping):
            raise RuntimeError(
                "Landscape does not provide geospatial metadata"
            )
        metadata = self.geospatial_metadata
        lat_min = metadata.get("lat_min")
        lat_max = metadata.get("lat_max")
        lon_min = metadata.get("lon_min")
        lon_max = metadata.get("lon_max")
        if None in (lat_min, lat_max, lon_min, lon_max):
            raise RuntimeError(
                "Geospatial metadata requires lat_min, lat_max, lon_min, lon_max"
            )

        if (
            isinstance(latitude, bool)
            or isinstance(longitude, bool)
            or not isinstance(latitude, (Real, np.integer, np.floating))
            or not isinstance(longitude, (Real, np.integer, np.floating))
            or not np.isscalar(latitude)
            or not np.isscalar(longitude)
        ):
            raise ValueError("latitude and longitude must be finite numbers")
        latitude = float(latitude)
        longitude = float(longitude)
        lat_min, lat_max = float(lat_min), float(lat_max)
        lon_min, lon_max = float(lon_min), float(lon_max)
        if not all(
            np.isfinite(value)
            for value in (latitude, longitude, lat_min, lat_max, lon_min, lon_max)
        ):
            raise ValueError("latitude and longitude must be finite numbers")
        if not (
            lat_min <= lat_max
            and lon_min <= lon_max
        ):
            raise ValueError("invalid geographic extent")
        if not (
            lat_min <= latitude <= lat_max
            and lon_min <= longitude <= lon_max
        ):
            raise ValueError("geographic coordinate outside landscape extent")

        row = int(
            round(
                (lat_max - latitude)
                / (lat_max - lat_min)
                * (self.shape[0] - 1)
            )
        )
        col = int(
            round(
                (longitude - lon_min)
                / (lon_max - lon_min)
                * (self.shape[1] - 1)
            )
        )
        return row, col

    def get_ignition_history(self) -> list[dict[str, object]]:
        return [dict(event) for event in self.ignition_history]

    def get_ignition_summary(self) -> dict[str, object]:
        return {
            "total_requested_points": self._total_requested,
            "accepted_points": len(set(self._accepted_points)),
            "rejected_points": len(self._rejected_points),
            "successfully_ignited_cells": len(
                set(self._successful_ignitions)
            ),
            "failed_ignition_attempts": len(self._failed_ignitions),
            "ignition_scenario": self.ignition_scenario,
        }

    def reset(self) -> None:
        """Reset ignition history and selection state without changing fire state."""
        self.ignition_history = []
        self.ignition_scenario = "NONE"
        self._total_requested = 0
        self._accepted_points = []
        self._rejected_points = []
        self._successful_ignitions = []
        self._failed_ignitions = []

    def export_history(
        self,
        output_dir: Union[str, Path],
        *,
        csv_filename: str = "ignition_history.csv",
        json_filename: str = "ignition_summary.json",
    ) -> dict[str, str]:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        csv_path = directory / csv_filename
        json_path = directory / json_filename

        fieldnames = [
            "row",
            "col",
            "simulation_time",
            "ignition_type",
            "status",
            "reason",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.ignition_history)

        payload = {
            "summary": self.get_ignition_summary(),
            "history": self.get_ignition_history(),
        }
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        return {"csv": str(csv_path), "json": str(json_path)}
