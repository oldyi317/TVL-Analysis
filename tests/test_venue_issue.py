import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "venue-issue.sh"
TITLE = "官網出現場館表沒有的寫法，請補場館表"
VENUES = """[
    {"venue": "新莊體育館", "season": "企業21年", "matches": 3},
    {"venue": "某某國小活動中心", "season": "企業22年", "matches": 1}
]"""


def _run(
    tmp_path: Path,
    content: str,
    open_titles: tuple[str, ...] = (),
) -> tuple[subprocess.CompletedProcess, list[str], str, list[str]]:
    venues = tmp_path / "venues.json"
    venues.write_text(content, encoding="utf-8")
    titles = tmp_path / "titles.txt"
    titles.write_text("".join(t + "\n" for t in open_titles), encoding="utf-8")
    calls = tmp_path / "gh_calls.txt"
    create_args = tmp_path / "create_args.txt"
    create_body = tmp_path / "create_body.txt"
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{calls}"\n'
        f'if [ "$1 $2" = "issue list" ]; then cat "{titles}"; exit 0; fi\n'
        f'if [ "$1 $2" = "issue create" ]; then printf "%s\\n" "$@" > "{create_args}"; cat > "{create_body}"; exit 0; fi\n'
        "exit 99\n",
        encoding="utf-8",
    )
    gh.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "oldyi317/TVL-Analysis",
        "GITHUB_RUN_ID": "123",
    }
    result = subprocess.run(
        ["bash", str(SCRIPT), str(venues)],
        env=env,
        timeout=30,
        capture_output=True,
        text=True,
    )
    args = create_args.read_text(encoding="utf-8").splitlines() if create_args.exists() else []
    body = create_body.read_text(encoding="utf-8") if create_body.exists() else ""
    called = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    return result, args, body, called


def test_empty_list_skips_gh(tmp_path):
    result, _, _, called = _run(tmp_path, "[]")

    assert result.returncode == 0, result.stderr
    assert "場館表都對到了，不開 issue" in result.stdout
    assert called == []


def test_opens_one_issue_with_unmatched_venues_and_links(tmp_path):
    result, args, body, called = _run(tmp_path, VENUES, ("別的 issue",))

    assert result.returncode == 0, result.stderr
    assert sum(call.startswith("issue create ") for call in called) == 1
    assert args[args.index("--title") + 1] == TITLE
    assert args[args.index("--label") + 1] == "ready-for-human"
    assert '- `"新莊體育館"`：企業21年，3 場' in body.splitlines()
    assert '- `"某某國小活動中心"`：企業22年，1 場' in body.splitlines()
    assert "https://github.com/oldyi317/TVL-Analysis/blob/main/docs/ops/venue-table.md" in body
    assert "https://github.com/oldyi317/TVL-Analysis/actions/runs/123" in body
    assert (ROOT / "docs" / "ops" / "venue-table.md").is_file()


def test_skips_create_when_same_title_is_open(tmp_path):
    result, _, _, called = _run(tmp_path, VENUES, ("別的 issue", TITLE))

    assert result.returncode == 0, result.stderr
    assert not any(call.startswith("issue create") for call in called)
    assert "同標題的 issue 還開著，不重開" in result.stdout


def test_escapes_backticks_in_venue_name(tmp_path):
    content = '[{"venue": "a`b @someone", "season": "企業22年", "matches": 1}]'
    result, _, body, _ = _run(tmp_path, content)

    assert result.returncode == 0, result.stderr
    line = next(line for line in body.splitlines() if "@someone" in line)
    assert line == r'- `"a\u0060b @someone"`：企業22年，1 場'
    assert line.count("`") == 2


def test_invalid_json_fails_before_gh(tmp_path):
    result, _, _, called = _run(tmp_path, "壞掉")

    assert result.returncode != 0
    assert called == []


def test_non_array_fails_before_gh(tmp_path):
    result, _, _, called = _run(tmp_path, "{}")

    assert result.returncode != 0
    assert called == []


def test_pages_workflow_calls_venue_issue_script():
    workflow = ROOT / ".github" / "workflows" / "pages.yml"
    text = workflow.read_text(encoding="utf-8")

    assert "run: bash scripts/venue-issue.sh " in text
