SET_COLS = [f"{side}_set{i}" for side in ("home", "away") for i in range(1, 6)]

UNPLAYED_WHERE = " AND ".join(f"{c} IS NULL" for c in SET_COLS)
HAS_RESULT_WHERE = "home_sets_won IS NOT NULL AND away_sets_won IS NOT NULL"


def has_result(home_sets_won, away_sets_won) -> bool:
    return all(x is not None and x == x for x in (home_sets_won, away_sets_won))


def sets_won(pairs: list, is_golden_set) -> tuple[int, int]:
    """只數打完的局；pairs 依局次排（主隊、客隊），還沒有比分的局兩格是 None。"""
    home_won = away_won = 0
    for i, (home, away) in enumerate(pairs):
        if home is None or away is None:
            continue
        target = 15 if is_golden_set or i == 4 else 25
        if max(home, away) < target or abs(home - away) < 2:
            continue
        if home > away:
            home_won += 1
        else:
            away_won += 1
    return home_won, away_won


def is_finished(pairs: list, is_golden_set) -> bool:
    return max(sets_won(pairs, is_golden_set)) >= (1 if is_golden_set else 3)


def set_pairs(scores: list) -> list[list[int]]:
    home, away = scores[:5], scores[5:]
    return [[h, a] for h, a in zip(home, away) if h is not None and a is not None]
