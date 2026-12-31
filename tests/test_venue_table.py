import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = ROOT / "src" / "export" / "venues.json"
MAIN_ISLAND_COUNTIES = {
    "臺北市", "新北市", "基隆市", "桃園市", "新竹市", "新竹縣", "苗栗縣", "臺中市", "彰化縣", "南投縣",
    "雲林縣", "嘉義市", "嘉義縣", "臺南市", "高雄市", "屏東縣", "宜蘭縣", "花蓮縣", "臺東縣",
}


@pytest.fixture(scope="module")
def venues():
    return json.loads(TABLE_PATH.read_text(encoding="utf-8"))["venues"]


def test_official_names_are_unique(venues):
    names = [v["name"] for v in venues]
    assert len(names) == len(set(names))


def test_each_alias_belongs_to_one_venue_and_is_no_other_official_name(venues):
    aliases = [alias for v in venues for alias in v["aliases"]]
    assert len(aliases) == len(set(aliases))
    assert not set(aliases) & {v["name"] for v in venues}


def test_coordinates_are_on_taiwan_main_island(venues):
    for v in venues:
        assert 21.89 <= v["lat"] <= 25.31, v["name"]
        assert 120.03 <= v["lon"] <= 122.01, v["name"]


def test_counties_are_full_names_on_main_island(venues):
    for v in venues:
        assert v["county"] in MAIN_ISLAND_COUNTIES, v["name"]


def test_short_names_have_at_most_six_characters(venues):
    for v in venues:
        assert 0 < len(v["short_name"]) <= 6, v["name"]


def test_every_venue_notes_where_its_coordinates_came_from(venues):
    for v in venues:
        assert v["note"].startswith("座標出處："), v["name"]
