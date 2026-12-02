from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.utils.security_txt_expiry import DEFAULT_PATH, check, main, parse_expires

ROOT = Path(__file__).resolve().parents[1]


def _security_txt(expires_line="Expires: 2027-12-01T00:00:00.000Z"):
    return (
        "Contact: https://github.com/oldyi317/TVL-Analysis/security/advisories/new\n"
        f"{expires_line}\n"
        "Preferred-Languages: zh-TW, en\n"
        "Canonical: https://vstat.tw/.well-known/security.txt\n"
    )


def test_未到門檻時_due_為_False_且剩餘天數正確():
    result = check(
        _security_txt(),
        now=datetime(2027, 10, 2, 0, 0, 0, tzinfo=timezone.utc),
        threshold=60,
    )

    assert result.expires == datetime(2027, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert result.days_left == 60
    assert result.due is False


def test_剛好落在門檻內時_due_為_True():
    result = check(
        _security_txt(),
        now=datetime(2027, 10, 2, 0, 0, 1, tzinfo=timezone.utc),
        threshold=60,
    )

    assert result.days_left == 59
    assert result.due is True


def test_小寫欄位名_expires_也讀得到():
    expires = parse_expires(_security_txt("expires: 2027-12-01T00:00:00.000Z"))

    assert expires == datetime(2027, 12, 1, 0, 0, 0, tzinfo=timezone.utc)


def test_沒有_Expires_那一行就報錯():
    text = "Contact: https://github.com/oldyi317/TVL-Analysis/security/advisories/new\n"

    with pytest.raises(ValueError):
        check(text, now=datetime(2027, 1, 1, tzinfo=timezone.utc), threshold=60)


def test_Expires_沒有時區就報錯():
    with pytest.raises(ValueError):
        check(_security_txt("Expires: 2027-12-01T00:00:00"), now=datetime(2027, 1, 1, tzinfo=timezone.utc), threshold=60)


def test_Expires_不是日期就報錯():
    with pytest.raises(ValueError):
        check(_security_txt("Expires: not-a-date"), now=datetime(2027, 1, 1, tzinfo=timezone.utc), threshold=60)


def test_main_檔案不在時回傳_1_並印出錯誤(tmp_path, monkeypatch, capsys):
    output = tmp_path / "github_output"
    output.touch()
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    code = main(["--path", str(tmp_path / "missing.txt")])

    assert code == 1
    assert capsys.readouterr().err.strip() != ""
    assert output.read_text(encoding="utf-8") == ""


def test_main_成功時回傳_0_並寫出_step_outputs(tmp_path, monkeypatch, capsys):
    txt = tmp_path / "security.txt"
    txt.write_text(_security_txt("Expires: 2099-12-31T23:59:59Z"), encoding="utf-8")
    output = tmp_path / "github_output"
    output.touch()
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    code = main(["--path", str(txt), "--threshold", "60"])

    assert code == 0
    written = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    assert written["expires"] == "2100-01-01 07:59（台灣時間）"
    assert int(written["days_left"]) > 60
    assert written["due"] == "false"
    out = capsys.readouterr().out
    assert "2100-01-01 07:59（台灣時間）" in out
    assert written["days_left"] in out


def test_repo_裡的_security_txt_解析得出帶時區的到期日():
    text = (ROOT / DEFAULT_PATH).read_text(encoding="utf-8")
    expires = parse_expires(text)

    assert expires.tzinfo is not None
