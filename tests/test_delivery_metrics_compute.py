from datetime import datetime

from src.utils.delivery_metrics import TAIPEI, Delivery, Facts, _compute_report

DEC = [(2026, 12)]


def _at(day, hour=10, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=TAIPEI)


def _delivery(number, merged_at):
    return Delivery(number, merged_at, False, None, 10, 1.0)


def _incident(number, merged_at, body):
    return Delivery(number, merged_at, True, body, 10, 1.0)


def test_compute_早於穩定度起算點的救火PR_標記異常照列_不算重工():
    facts = Facts([_incident(5, _at(1), None)], [])

    report = _compute_report(facts, DEC)

    assert [a.pr_number for a in report.anomalies] == [5]
    assert report.months[0].stability.rework == 0
    assert report.months[0].stability.total == 0


def test_compute_恢復時間逐筆與標記異常依合併時刻排_不是依編號():
    body = "Fixes-deploy: #1\nFixes-deploy: #999\nDetected: 2026-12-04 09:00"
    facts = Facts(
        [
            _delivery(1, _at(3)),
            _incident(10, _at(10), body),
            _incident(20, _at(5), body),
        ],
        [],
    )

    report = _compute_report(facts, DEC)

    assert [r.pr_number for r in report.recoveries] == [20, 10]
    assert [a.pr_number for a in report.anomalies] == [20, 10]


def test_compute_Detected_與合併同一分鐘_恢復時間是零_不算標記異常():
    facts = Facts(
        [
            _delivery(1, _at(3)),
            _incident(2, _at(5), "Fixes-deploy: #1\nDetected: 2026-12-05 10:00"),
        ],
        [],
    )

    report = _compute_report(facts, DEC)

    assert report.anomalies == []
    assert [(r.pr_number, r.hours) for r in report.recoveries] == [(2, 0.0)]
    assert report.months[0].stability.recovery_hours == [0.0]
