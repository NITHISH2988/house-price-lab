import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

AMES_SOURCE_URL = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"
AMES_DOCUMENTATION_URL = "https://jse.amstat.org/v19n3/decock/DataDocumentation.txt"
AMES_SHA256 = "6cfe6cb525ba437de428653a1040e2aed7d696640bf75203786a6d7a0e67cfcc"
AMES_CACHE_PATH = Path("data/AmesHousing.txt")
AMES_RAW_COLUMNS = (
    "Gr Liv Area",
    "Bedroom AbvGr",
    "Year Built",
    "Yr Sold",
    "Neighborhood",
    "Bldg Type",
    "SalePrice",
)


def make_dataset(n=1200, seed=42):
    r = np.random.default_rng(seed)
    area = r.integers(450, 3200, n)
    beds = np.clip((area / 520 + r.normal(0, 0.7, n)).round(), 1, 6)
    age = r.integers(0, 55, n)
    loc = r.choice(["central", "suburban", "rural"], n)
    kind = r.choice(["apartment", "house", "townhouse"], n)
    price = (
        45000
        + area * 165
        + beds * 9000
        - age * 1100
        + pd.Series(loc)
        .map({"central": 75000, "suburban": 32000, "rural": 0})
        .to_numpy()
        + pd.Series(kind)
        .map({"apartment": 0, "house": 22000, "townhouse": 12000})
        .to_numpy()
        + r.normal(0, 28000, n)
    )
    return pd.DataFrame(
        {
            "area_sqft": area,
            "bedrooms": beds,
            "age_years": age,
            "location": loc,
            "property_type": kind,
            "price": price,
        }
    )


def map_ames_housing(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in AMES_RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"Ames housing table is missing columns: {missing}")
    mapped = pd.DataFrame(
        {
            "area_sqft": raw["Gr Liv Area"].astype(int),
            "bedrooms": raw["Bedroom AbvGr"].astype(int),
            "age_years": (raw["Yr Sold"] - raw["Year Built"]).astype(int),
            "location": raw["Neighborhood"].astype(str),
            "property_type": raw["Bldg Type"].astype(str),
            "price": raw["SalePrice"].astype(float),
        }
    )
    if mapped.isna().any().any():
        raise ValueError("Mapped Ames housing features contain missing values")
    return mapped


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_ames_housing(cache_path: Path = AMES_CACHE_PATH) -> pd.DataFrame:
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(AMES_SOURCE_URL, cache_path)
    digest = _sha256(cache_path)
    if digest != AMES_SHA256:
        raise ValueError(
            "Ames housing file hash mismatch: "
            f"expected {AMES_SHA256}, got {digest} for {cache_path}"
        )
    raw = pd.read_csv(cache_path, sep="\t")
    return map_ames_housing(raw)
