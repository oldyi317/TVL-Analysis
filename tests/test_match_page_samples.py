import json
from pathlib import Path

from bs4 import BeautifulSoup
import pytest

from src.etl.match_crawler import parse_match_page, read_score_table
from src.utils.match_status import SET_COLS, is_finished, set_pairs, sets_won

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLES = json.loads((FIXTURES / "match_page_samples.json").read_text())


@pytest.mark.parametrize("sample", SAMPLES, ids=[s["file"] for s in SAMPLES])
def test_match_page_sample(sample):
    html = (FIXTURES / sample["file"]).read_text()
    table = read_score_table(BeautifulSoup(html, "html.parser"))
    home, away = table.home_sets, table.away_sets
    golden = "黃金決勝局" in table.header_text
    pairs = list(zip(home, away))
    sets = set_pairs(home + away)
    finished = is_finished(pairs, golden)
    status = "finished" if finished else "ongoing" if any(any(pair) for pair in sets) else "unplayed"
    home_won, away_won = sets_won(pairs, golden)
    assert dict(sets=sets, home_sets_won=home_won, away_sets_won=away_won,
                golden_set=golden, status=status) == sample["expected"]

    match = parse_match_page(html, "game", 1)
    assert bool(match["is_golden_set"]) == golden
    assert [match[k] for k in SET_COLS] == (home + away if finished else [None] * 10)
    assert [match["home_sets_won"], match["away_sets_won"]] == ([home_won, away_won] if finished else [None, None])
    if not finished:
        assert match["home_total"] is match["away_total"] is None
