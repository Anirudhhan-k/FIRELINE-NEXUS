"""Secure evidence upload, EXIF extraction, thumbnailing, and non-definitive indicator suggestions."""

from __future__ import annotations

import hashlib
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_EVIDENCE_BYTES = 10 * 1024 * 1024  # 10 MB


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dms_to_decimal(dms: Any, ref: str | None) -> float | None:
    try:
        d, m, s = [float(x) for x in dms]
        val = d + (m / 60.0) + (s / 3600.0)
        if ref in {"S", "W"}:
            val = -val
        return round(val, 6)
    except Exception:
        return None


def extract_image_metadata(raw_bytes: bytes) -> dict[str, Any]:
    """Extract dimensions, EXIF timestamp, and EXIF GPS coordinates if present; never invent missing metadata."""
    meta: dict[str, Any] = {
        "width": None,
        "height": None,
        "format": None,
        "exif_timestamp": None,
        "exif_latitude": None,
        "exif_longitude": None,
        "has_exif": False,
        "quality_note": "Unknown image quality",
    }
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            meta["width"], meta["height"] = img.size
            meta["format"] = img.format
            w, h = img.size
            if w >= 640 and h >= 480:
                meta["quality_note"] = "Adequate resolution for visual review"
            else:
                meta["quality_note"] = "Low resolution; visual verification limited"

            exif_raw = img.getexif()
            if exif_raw:
                meta["has_exif"] = True
                tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif_raw.items()}
                dt = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
                if dt:
                    meta["exif_timestamp"] = str(dt)
                gps_info = exif_raw.get_ifd(0x8825) if hasattr(exif_raw, "get_ifd") else None
                if gps_info:
                    gps_tags = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_info.items()}
                    lat = _dms_to_decimal(gps_tags.get("GPSLatitude"), gps_tags.get("GPSLatitudeRef"))
                    lon = _dms_to_decimal(gps_tags.get("GPSLongitude"), gps_tags.get("GPSLongitudeRef"))
                    if lat is not None and lon is not None:
                        meta["exif_latitude"] = lat
                        meta["exif_longitude"] = lon
    except Exception:
        pass
    return meta


def suggest_visual_indicators(raw_bytes: bytes) -> dict[str, Any]:
    """Compute heuristic color-band indicator suggestions; never claims confirmed wildfire."""
    suggestions: list[str] = []
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB").resize((64, 64))
            pixels = list(rgb.get_flattened_data() if hasattr(rgb, "get_flattened_data") else rgb.getdata())
            n = len(pixels)
            warm_flame = sum(1 for r, g, b in pixels if r > 200 and g > 80 and g < 210 and b < 90)
            grey_smoke = sum(1 for r, g, b in pixels if abs(r - g) < 18 and abs(g - b) < 18 and 110 <= r <= 215)
            dark_burn = sum(1 for r, g, b in pixels if r < 55 and g < 55 and b < 55)
            if warm_flame / n > 0.04:
                suggestions.append("visible_flame_indicator_suggested")
            if grey_smoke / n > 0.20:
                suggestions.append("visible_smoke_indicator_suggested")
            if dark_burn / n > 0.25:
                suggestions.append("burned_vegetation_indicator_suggested")
    except Exception:
        pass
    return {
        "suggested_indicators": suggestions,
        "requires_human_review": True,
        "disclaimer": "Heuristic visual suggestions only; does not establish a confirmed wildfire.",
    }


def store_evidence_file(
    *,
    storage_dir: Path,
    filename: str,
    raw_bytes: bytes,
    uploaded_by: str,
    observation_id: str | None = None,
    incident_id: str | None = None,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Validate, hash, preserve original bytes, generate thumbnail, and extract EXIF."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported evidence file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
    if not raw_bytes:
        raise ValueError("Evidence file is empty.")
    if len(raw_bytes) > MAX_EVIDENCE_BYTES:
        raise ValueError(f"Evidence file exceeds {MAX_EVIDENCE_BYTES} bytes limit.")

    # Validate image is readable
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
    except Exception as exc:
        raise ValueError(f"Invalid image payload: {exc}") from exc

    storage_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir = storage_dir / "thumbnails"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    ev_id = f"EVD-{uuid.uuid4().hex[:8].upper()}"
    safe_name = f"{ev_id}{ext}"
    orig_path = storage_dir / safe_name
    orig_path.write_bytes(raw_bytes)

    thumb_path = thumbs_dir / f"{ev_id}_thumb.png"
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.thumbnail((256, 256))
        img.save(thumb_path, format="PNG")

    meta = extract_image_metadata(raw_bytes)
    indicators = suggest_visual_indicators(raw_bytes)

    return {
        "evidence_id": ev_id,
        "original_filename": Path(filename).name,
        "stored_path": str(orig_path),
        "thumbnail_path": str(thumb_path),
        "sha256": sha256,
        "size_bytes": len(raw_bytes),
        "uploaded_at_utc": _utc_now_iso(),
        "uploaded_by": uploaded_by,
        "observation_id": observation_id,
        "incident_id": incident_id,
        "review_status": "PENDING_REVIEW",
        "is_synthetic": bool(is_synthetic),
        "metadata": meta,
        "visual_analysis": indicators,
    }
