import json
from pathlib import Path

import pytest

from src.etl.match_crawler import parse_match_page, read_match_page_state
from src.utils.match_status import SET_COLS

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLES = json.loads((FIXTURES / "match_page_samples.json").read_text())


@pytest.mark.parametrize("sample", SAMPLES, ids=[s["file"] for s in SAMPLES])
def test_match_page_sample(sample):
    html = (FIXTURES / sample["file"]).read_text()
    state = read_match_page_state(html)
    assert state is not None
    assert state._asdict() == sample["expected"]

    match = parse_match_page(html, "game", 1)
    assert bool(match["is_golden_set"]) == state.golden_set
    finished = state.status == "finished"
    pad = [None] * (5 - len(state.sets))
    expected_sets = (
        [h for h, _ in state.sets] + pad + [a for _, a in state.sets] + pad
        if finished
        else [None] * 10
    )
    assert [match[k] for k in SET_COLS] == expected_sets
    assert [match["home_sets_won"], match["away_sets_won"]] == (
        [state.home_sets_won, state.away_sets_won] if finished else [None, None]
    )
    if not finished:
        assert match["home_total"] is match["away_total"] is None
