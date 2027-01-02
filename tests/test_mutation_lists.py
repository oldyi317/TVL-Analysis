import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# 自己一個檔：變異驗證把檔改壞的當下這條必紅，和清單指定的測試檔放一起會讓每一項都算成抓到
def test_every_shipped_mutation_still_applies():
    lists = sorted((ROOT / "scripts" / "mutations").glob("*.json"))
    assert lists
    stale = [
        f"{path.name}：{mutation['name']}"
        for path in lists
        for mutation in json.loads(path.read_text(encoding="utf-8"))
        if (ROOT / mutation["file"]).read_text(encoding="utf-8").count(mutation["old"]) != 1
    ]
    assert stale == []
