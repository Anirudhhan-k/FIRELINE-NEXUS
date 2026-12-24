from __future__ import annotations

from copy import deepcopy
from typing import Iterable, Mapping, Optional

import numpy as np


class ResourceManager:
    """Maintain and reserve firefighting resources for recommendations."""

    VALID_TYPES = {
        "fire_team",
        "water_tanker",
        "fire_engine",
        "drone",
        "medical",
    }

    def __init__(self, resources: Optional[Iterable[Mapping[str, object]]] = None) -> None:
        self.resources: dict[str, dict[str, object]] = {}
        self.assignments: dict[str, str] = {}
        if resources:
            for resource in resources:
                self.register_resource(resource)

    def register_resource(self, resource: Mapping[str, object]) -> dict[str, object]:
        required = {"id", "type", "capacity", "available"}
        missing = required - set(resource)
        if missing:
            raise ValueError(f"resource missing fields: {sorted(missing)}")
        resource_id = str(resource["id"])
        resource_type = str(resource["type"])
        if resource_type not in self.VALID_TYPES:
            raise ValueError(f"invalid resource type: {resource_type}")
        if resource_id in self.resources:
            raise ValueError(f"duplicate resource id: {resource_id}")
        if isinstance(resource["capacity"], bool):
            raise ValueError("resource capacity must be positive")
        capacity = float(resource["capacity"])
        if not np.isfinite(capacity) or capacity < 0:
            raise ValueError("resource capacity must be finite and non-negative")
        available = resource["available"]
        if not isinstance(available, bool):
            raise ValueError("resource available must be boolean")
        location = resource.get("location", {"row": 0, "col": 0})
        if not isinstance(location, Mapping):
            raise ValueError("resource location must be a mapping")
        if "row" not in location or "col" not in location:
            raise ValueError("resource location requires row and col")
        record = {
            "id": resource_id,
            "type": resource_type,
            "capacity": capacity,
            "available": available,
            "location": {
                "row": int(location["row"]),
                "col": int(location["col"]),
            },
        }
        self.resources[resource_id] = record
        return deepcopy(record)

    def get_resource(self, resource_id: str) -> dict[str, object]:
        if resource_id not in self.resources:
            raise KeyError(f"unknown resource id: {resource_id}")
        return deepcopy(self.resources[resource_id])

    def list_available(self, resource_type: Optional[str] = None) -> list[dict[str, object]]:
        if resource_type is not None and resource_type not in self.VALID_TYPES:
            raise ValueError(f"invalid resource type: {resource_type}")
        return [
            deepcopy(resource)
            for resource in self.resources.values()
            if resource["available"]
            and (resource_type is None or resource["type"] == resource_type)
            and resource["id"] not in self.assignments
        ]

    def reserve(self, resource_id: str, zone_id: str) -> bool:
        if resource_id not in self.resources:
            raise KeyError(f"unknown resource id: {resource_id}")
        if resource_id in self.assignments:
            return False
        if not self.resources[resource_id]["available"]:
            return False
        self.assignments[resource_id] = zone_id
        return True

    def release(self, resource_id: str) -> bool:
        return self.assignments.pop(resource_id, None) is not None

    def reassign(self, resource_id: str, zone_id: str) -> bool:
        if resource_id not in self.resources:
            raise KeyError(f"unknown resource id: {resource_id}")
        if not self.resources[resource_id]["available"]:
            return False
        self.assignments[resource_id] = zone_id
        return True

    def shortage_report(self) -> dict[str, int]:
        report = {resource_type: 0 for resource_type in sorted(self.VALID_TYPES)}
        for resource in self.resources.values():
            if resource["available"] and resource["id"] not in self.assignments:
                report[str(resource["type"])] += 1
        return report

    def reset_assignments(self) -> None:
        self.assignments.clear()

    def synchronize_resources(
        self,
        resources: Iterable[Mapping[str, object]],
    ) -> None:
        """Update existing resource records and add new resources."""
        for resource in resources:
            required = {"id", "capacity", "available", "type"}
            missing = required - set(resource)
            if missing:
                raise ValueError(f"resource missing fields: {sorted(missing)}")
            resource_id = str(resource["id"])
            if resource_id in self.resources:
                location = resource.get("location", self.resources[resource_id]["location"])
                if not isinstance(location, Mapping):
                    raise ValueError("resource location must be a mapping")
                if "row" not in location or "col" not in location:
                    raise ValueError("resource location requires row and col")
                capacity = float(resource["capacity"])
                if not np.isfinite(capacity) or capacity < 0:
                    raise ValueError("resource capacity must be finite and non-negative")
                if not isinstance(resource["available"], bool):
                    raise ValueError("resource available must be boolean")
                resource_type = str(resource["type"])
                if resource_type not in self.VALID_TYPES:
                    raise ValueError(f"invalid resource type: {resource_type}")
                self.resources[resource_id].update(
                    {
                        "type": resource_type,
                        "capacity": capacity,
                        "available": bool(resource["available"]),
                        "location": {
                            "row": int(location["row"]),
                            "col": int(location["col"]),
                        },
                    }
                )
                if not bool(resource["available"]):
                    self.assignments.pop(resource_id, None)
            else:
                self.register_resource(resource)
