"""Portable project configuration for Celeris Control Tower."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_raw_data_dir() -> Path:
    """Resolve raw dataset directory across local and cloned environments."""
    env_dir = os.environ.get("CELERIS_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    for candidate in (BASE_DIR / "data" / "raw", BASE_DIR.parent / "student_data"):
        if candidate.exists() and (candidate / "train.csv").exists():
            return candidate
    return BASE_DIR / "data" / "raw"


RAW_DATA_DIR = _resolve_raw_data_dir()
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CANONICAL_REGIONS = [
    "North America",
    "Europe",
    "Asia Pacific",
    "India",
    "Latin America",
    "Middle East & Africa",
]

CANONICAL_CHANNELS = [
    "Direct OEM",
    "Tier-1 Distributor",
    "Aftermarket",
    "Export",
]

TRAIN_START = "2019-01"
TRAIN_END = "2026-10"
TEST_START = "2026-11"
TEST_END = "2028-05"
FORECAST_HORIZON = 19
