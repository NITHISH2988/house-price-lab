import hashlib

import pandas as pd
import pytest

from house_price_lab.data import load_ames_housing, make_dataset, map_ames_housing


def test_reproducible():
    assert make_dataset(50).equals(make_dataset(50))


def test_map_ames_housing_uses_documented_columns():
    raw = pd.DataFrame(
        {
            "Gr Liv Area": [1656, 896],
            "Bedroom AbvGr": [3, 2],
            "Year Built": [1960, 1961],
            "Yr Sold": [2010, 2010],
            "Neighborhood": ["NAmes", "NAmes"],
            "Bldg Type": ["1Fam", "1Fam"],
            "SalePrice": [215000, 105000],
        }
    )

    mapped = map_ames_housing(raw)

    assert list(mapped.columns) == [
        "area_sqft",
        "bedrooms",
        "age_years",
        "location",
        "property_type",
        "price",
    ]
    assert mapped.loc[0, "area_sqft"] == 1656
    assert mapped.loc[0, "age_years"] == 50
    assert mapped.loc[1, "price"] == 105000


def test_load_ames_housing_rejects_hash_mismatch(tmp_path):
    cache_path = tmp_path / "AmesHousing.txt"
    cache_path.write_text("not the published Ames file\n", encoding="utf-8")

    with pytest.raises(ValueError, match="hash mismatch"):
        load_ames_housing(cache_path)

    digest = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    assert digest != "6cfe6cb525ba437de428653a1040e2aed7d696640bf75203786a6d7a0e67cfcc"
