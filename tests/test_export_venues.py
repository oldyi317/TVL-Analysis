import json
import logging
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.export.site_data import export_site_data
from src.export.venues import main
from tests.conftest import connect_seeded
from tests.test_export_matches import COLUMNS, match

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "web" / "schema" / "venues.schema.json"
GYM = "高雄市鳳山體育館"
FAKE_TABLE = {
    "venues": [{
        "name": GYM, "short_name": "鳳山體育館", "county": "高雄市", "lat": 22.621158, "lon": 120.354589,
        "aliases": ["鳳山體育館"], "note": "座標出處：測試用。",
    }],
}


@pytest.fixture
def venues_path(tmp_path):
    path = tmp_path / "venues.json"
    path.write_text(json.dumps(FAKE_TABLE, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def export(tmp_db_path, tmp_path, venues_path):
    def run(rows):
        conn = connect_seeded(tmp_db_path)
        placeholders = ", ".join(f":{c.strip()}" for c in COLUMNS.split(","))
        conn.executemany(f"INSERT INTO matches ({COLUMNS}) VALUES ({placeholders})", rows)
        conn.commit()
        conn.close()
        out_dir = tmp_path / "out"
        export_site_data(tmp_db_path, out_dir, venues_path=venues_path)
        return out_dir
    return run


def exported_venues(out_dir):
    payload = json.loads((out_dir / "matches.json").read_text(encoding="utf-8"))
    return {m["game_id"]: m["venue"] for g in payload["matches"] for m in g["matches"]}


def test_alias_is_exported_as_official_name(export):
    out_dir = export([match(10, 1, 2, [], venue="鳳山體育館")])
    assert exported_venues(out_dir) == {10: GYM}


def test_unmatched_spelling_is_exported_unchanged(export):
    out_dir = export([match(10, 1, 2, [], venue="臺南某某體育館")])
    assert exported_venues(out_dir) == {10: "臺南某某體育館"}


def test_spelling_is_compared_whole_without_normalizing(export):
    out_dir = export([
        match(10, 1, 2, [], venue="鳳山體育館（高雄）"),
        match(11, 3, 4, [], venue=" 鳳山體育館"),
        match(12, 1, 2, [], venue="高雄市鳳山體育館|鳳山"),
    ])
    assert exported_venues(out_dir) == {10: "鳳山體育館（高雄）", 11: " 鳳山體育館", 12: "高雄市鳳山體育館|鳳山"}


def test_match_without_venue_is_exported_as_null(export):
    out_dir = export([match(10, 1, 2, [], venue=None)])
    assert exported_venues(out_dir) == {10: None}


def test_venue_data_file_has_no_aliases_or_notes(export):
    out_dir = export([match(10, 1, 2, [])])
    payload = json.loads((out_dir / "venues.json").read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(payload)
    assert payload == {"venues": [{
        "name": GYM, "short_name": "鳳山體育館", "county": "高雄市", "lat": 22.621158, "lon": 120.354589,
    }]}


def test_each_unmatched_spelling_is_warned_with_season_and_match_count(export, caplog):
    caplog.set_level(logging.WARNING)
    out_dir = export([
        match(10, 1, 2, [], venue="臺南某某體育館"),
        match(11, 3, 4, [], venue="臺南某某體育館"),
        match(12, 1, 2, [], venue="臺南某某體育館", cup=22, date="2026-11-01"),
        match(13, 1, 2, [], venue="鳳山體育館"),
        match(14, 3, 4, [], venue=None),
    ])
    assert [r.getMessage() for r in caplog.records if "場館" in r.getMessage()] == [
        "場館表對不到：臺南某某體育館（2025-26，2 場），請補 src/export/venues.json",
        "場館表對不到：臺南某某體育館（2026-27，1 場），請補 src/export/venues.json",
    ]
    assert (out_dir / "matches.json").exists()


def test_official_name_is_a_spelling_of_its_venue(export, caplog):
    caplog.set_level(logging.WARNING)
    export([match(10, 1, 2, [], venue=GYM)])
    assert not [r for r in caplog.records if "場館" in r.getMessage()]


def test_export_leaves_stored_venue_untouched(export, tmp_db_path):
    export([match(10, 1, 2, [], venue="鳳山體育館")])
    conn = sqlite3.connect(tmp_db_path)
    assert conn.execute("SELECT venue FROM matches").fetchall() == [("鳳山體育館",)]
    conn.close()


def test_standalone_entry_prints_unmatched_spellings(export, tmp_db_path, venues_path, capsys):
    export([
        match(10, 1, 2, [], venue="臺南某某體育館"),
        match(11, 3, 4, [], venue="鳳山體育館"),
    ])
    main(["--db", str(tmp_db_path), "--venues", str(venues_path)])
    assert json.loads(capsys.readouterr().out) == [{"venue": "臺南某某體育館", "season": "2025-26", "matches": 1}]


def test_standalone_entry_prints_empty_list_when_every_spelling_matches(export, tmp_db_path, venues_path, capsys):
    export([match(10, 1, 2, [], venue="鳳山體育館")])
    main(["--db", str(tmp_db_path), "--venues", str(venues_path)])
    assert json.loads(capsys.readouterr().out) == []


def test_standalone_entry_runs_against_repo_database():
    result = subprocess.run(
        [sys.executable, "-m", "src.export.venues"], cwd=ROOT, capture_output=True, encoding="utf-8", check=True
    )
    for row in json.loads(result.stdout):
        assert set(row) == {"venue", "season", "matches"}
