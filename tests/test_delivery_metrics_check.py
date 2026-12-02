import json

import pytest

from src.utils.delivery_metrics import main


def _event(tmp_path, body, labels=("incident",)):
    path = tmp_path / "event.json"
    payload = {"action": "edited", "pull_request": {"number": 9, "body": body, "labels": [{"name": n} for n in labels]}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_沒掛_incident_就通過(tmp_path):
    assert main(["check", _event(tmp_path, "一般的修正", labels=("bug",))]) == 0


def test_掛了_incident_且兩行齊全就通過並印出解析到的標記(tmp_path, capsys):
    body = "## Summary\n修好排行榜\n\nFixes-deploy: #377\nDetected: 2026-12-02 09:15\n"
    assert main(["check", _event(tmp_path, body)]) == 0

    assert "Fixes-deploy #377，Detected 2026-12-02 09:15（台北時間）" in capsys.readouterr().out


def test_多行_Fixes_deploy_與前後空白與_CRLF_都通過(tmp_path, capsys):
    body = "說明\r\n  Fixes-deploy: #375  \r\nFixes-deploy: #377\r\n\tDetected: 2026-12-02 23:59 \r\n"
    assert main(["check", _event(tmp_path, body)]) == 0

    assert "Fixes-deploy #375、#377，Detected 2026-12-02 23:59（台北時間）" in capsys.readouterr().out


FIXES_FORMAT = "`Fixes-deploy: #<失敗交付的 PR 編號>`"
DETECTED_FORMAT = "`Detected: YYYY-MM-DD HH:MM`"


@pytest.mark.parametrize(
    "body, named, form",
    [
        ("Detected: 2026-12-02 09:15", "缺 `Fixes-deploy`", FIXES_FORMAT),
        ("Fixes-deploy: #377", "缺 `Detected`", DETECTED_FORMAT),
        ("Fixes-deploy: #377\nDetected: 2026/12/02 09:15", "`Detected: 2026/12/02 09:15`", DETECTED_FORMAT),
        ("Fixes-deploy: #377\nDetected: 2026-12-02", "`Detected: 2026-12-02`", DETECTED_FORMAT),
        ("Fixes-deploy: #377\nDetected: 2026-13-02 09:15", "`Detected: 2026-13-02 09:15`", DETECTED_FORMAT),
        ("Fixes-deploy: #377\nDetected: 2026-12-02 09:15\nDetected: 2026-12-02 10:00", "`Detected` 寫了 2 行", DETECTED_FORMAT),
        ("Fixes-deploy: 377\nDetected: 2026-12-02 09:15", "`Fixes-deploy: 377`", FIXES_FORMAT),
        ("Fixes-deploy: #377\nFixes-deploy: PR377\nDetected: 2026-12-02 09:15", "`Fixes-deploy: PR377`", FIXES_FORMAT),
        ("Fixes-deploy: #377\nDetected: ２０２６-12-02 09:15", "`Detected: ２０２６-12-02 09:15`", DETECTED_FORMAT),
        ("Fixes-deploy: #３７７\nDetected: 2026-12-02 09:15", "`Fixes-deploy: #３７７`", FIXES_FORMAT),
        (None, "缺 `Fixes-deploy`", FIXES_FORMAT),
    ],
    ids=["缺 Fixes-deploy", "缺 Detected", "Detected 用斜線", "Detected 少了時間", "Detected 日期不存在",
         "Detected 兩行", "Fixes-deploy 沒有 #", "其中一行 Fixes-deploy 沒帶 #數字", "Detected 用全形數字",
         "Fixes-deploy 用全形數字", "內文是空的"],
)
def test_標記不齊或格式不對就失敗並點名那一行與正確格式(tmp_path, capsys, body, named, form):
    assert main(["check", _event(tmp_path, body)]) != 0

    err = capsys.readouterr().err
    assert named in err
    assert form in err


def test_兩行都缺時兩個問題都點名(tmp_path, capsys):
    assert main(["check", _event(tmp_path, "只寫了說明")]) != 0

    err = capsys.readouterr().err
    assert "缺 `Fixes-deploy`" in err
    assert "缺 `Detected`" in err


@pytest.mark.parametrize(
    "body, named",
    [
        ("fixes-deploy: #377\nDetected: 2026-12-02 09:15", "缺 `Fixes-deploy`"),
        ("Fixes-deploy: #377\nDETECTED: 2026-12-02 09:15", "缺 `Detected`"),
    ],
    ids=["Fixes-deploy 小寫", "Detected 大寫"],
)
def test_大小寫不同不算標記(tmp_path, capsys, body, named):
    assert main(["check", _event(tmp_path, body)]) != 0

    assert named in capsys.readouterr().err
