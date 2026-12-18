import re
from datetime import datetime, timezone
from pathlib import Path

from src.utils import expiry_reminder

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "domain-expiry.yml"


def test_workflow_讀的輸出鍵就是共用流程寫的(tmp_path, monkeypatch):
    workflow_keys = set(re.findall(r"steps\.expiry\.outputs\.([A-Za-z0-9_]+)", WORKFLOW.read_text(encoding="utf-8")))
    output_path = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))

    assert expiry_reminder.run(lambda: datetime(2100, 1, 1, tzinfo=timezone.utc), 90, "x", "y") == 0

    written_keys = {line.split("=", 1)[0] for line in output_path.read_text(encoding="utf-8").splitlines()}
    assert workflow_keys == written_keys == {"expires", "days_left", "due"}


def test_成功時印出對象與天數並把三個鍵附加在既有的_outputs_後面(tmp_path, monkeypatch, capsys):
    output_path = tmp_path / "github_output"
    output_path.write_text("earlier=1\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))

    assert expiry_reminder.run(lambda: datetime(2100, 1, 1, tzinfo=timezone.utc), 90, "某憑證", "讀不到某憑證") == 0

    printed = re.fullmatch(r"某憑證 到期日 2100-01-01 08:00（台灣時間），剩 (\d+) 天（門檻 90 天）\n", capsys.readouterr().out)
    assert printed and int(printed[1]) > 90
    assert output_path.read_text(encoding="utf-8") == (
        f"earlier=1\nexpires=2100-01-01 08:00（台灣時間）\ndays_left={printed[1]}\ndue=false\n"
    )


def test_讀不到到期日時印出是哪一種提醒與原因_回_1_且不寫_outputs(tmp_path, monkeypatch, capsys):
    output_path = tmp_path / "github_output"
    output_path.write_text("", encoding="utf-8")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output_path))

    def read_expires():
        raise OSError("連不上")

    assert expiry_reminder.run(read_expires, 90, "某憑證", "讀不到某憑證") == 1

    captured = capsys.readouterr()
    assert captured.err == "讀不到某憑證：連不上\n"
    assert captured.out == ""
    assert output_path.read_text(encoding="utf-8") == ""
