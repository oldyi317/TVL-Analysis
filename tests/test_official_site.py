import pytest
import requests

from src.etl import official_site

URL = "https://tvl.ctvba.org.tw/team/1"


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _response(status_code, text="", headers=None):
    response = requests.Response()
    response.status_code = status_code
    response.url = URL
    response._content = text.encode("utf-8")
    response.headers.update(headers or {})
    return response


@pytest.fixture
def site(monkeypatch):
    clock = FakeClock()
    queue = []
    request_times = []

    def get(url, **kwargs):
        request_times.append(clock.now)
        return queue.pop(0)

    monkeypatch.setattr(official_site, "time", clock)
    monkeypatch.setattr(official_site.requests, "get", get)
    monkeypatch.setattr(official_site, "_last_request_at", None)
    monkeypatch.setattr(official_site, "_rate_limit_waited", 0.0)
    return clock, queue, request_times


def test_returns_page_text_without_waiting_on_first_request(site):
    clock, queue, _ = site
    queue.append(_response(200, "<html>名單</html>"))

    assert official_site.fetch_html(URL) == "<html>名單</html>"
    assert clock.sleeps == []


def test_consecutive_requests_keep_minimum_interval(site):
    clock, queue, request_times = site
    queue.extend([_response(200), _response(200), _response(200)])

    official_site.fetch_html(URL)
    official_site.fetch_html(URL)
    clock.now += 0.4
    official_site.fetch_html(URL)

    gaps = [later - earlier for earlier, later in zip(request_times, request_times[1:])]
    assert gaps == pytest.approx([official_site.MIN_INTERVAL_SECONDS] * 2)


def test_no_wait_when_caller_already_paused_long_enough(site):
    clock, queue, _ = site
    queue.extend([_response(200), _response(200)])

    official_site.fetch_html(URL)
    clock.now += official_site.MIN_INTERVAL_SECONDS + 1
    official_site.fetch_html(URL)

    assert clock.sleeps == []


def test_429_waits_then_retries(site):
    clock, queue, request_times = site
    queue.extend([_response(429), _response(200, "ok")])

    assert official_site.fetch_html(URL) == "ok"
    assert clock.sleeps == [official_site.RATE_LIMIT_WAITS_SECONDS[0]]
    assert len(request_times) == 2


def test_429_honours_retry_after_seconds(site):
    clock, queue, _ = site
    queue.extend([_response(429, headers={"Retry-After": "7"}), _response(200, "ok")])

    official_site.fetch_html(URL)

    assert clock.sleeps == [7]


def test_429_after_all_retries_is_raised_to_caller(site):
    _, queue, request_times = site
    attempts = len(official_site.RATE_LIMIT_WAITS_SECONDS) + 1
    queue.extend([_response(429)] * attempts)

    with pytest.raises(requests.HTTPError) as raised:
        official_site.fetch_html(URL)

    assert raised.value.response.status_code == 429
    assert len(request_times) == attempts


def test_429_stops_retrying_once_wait_budget_is_spent(site):
    _, queue, request_times = site
    attempts = len(official_site.RATE_LIMIT_WAITS_SECONDS) + 1
    per_fetch = sum(official_site.RATE_LIMIT_WAITS_SECONDS)
    fetches_within_budget = int(official_site.RATE_LIMIT_WAIT_BUDGET_SECONDS // per_fetch)
    queue.extend([_response(429)] * 100)

    for _ in range(fetches_within_budget + 3):
        with pytest.raises(requests.HTTPError):
            official_site.fetch_html(URL)

    assert len(request_times) == fetches_within_budget * attempts + 3


@pytest.mark.parametrize("retry_after", ["Wed, 21 Dec 2026 07:28:00 GMT", "²", "-5", ""])
def test_429_with_unusable_retry_after_falls_back_to_default_wait(site, retry_after):
    clock, queue, _ = site
    queue.extend([_response(429, headers={"Retry-After": retry_after}), _response(200, "ok")])

    official_site.fetch_html(URL)

    assert clock.sleeps == [official_site.RATE_LIMIT_WAITS_SECONDS[0]]


def test_retry_after_longer_than_budget_is_not_waited(site):
    clock, queue, request_times = site
    queue.append(_response(429, headers={"Retry-After": "86400"}))

    with pytest.raises(requests.HTTPError):
        official_site.fetch_html(URL)

    assert clock.sleeps == []
    assert len(request_times) == 1


@pytest.mark.parametrize("status_code", [403, 404, 500, 503])
def test_other_error_statuses_are_raised_without_retry(site, status_code):
    clock, queue, request_times = site
    queue.append(_response(status_code))

    with pytest.raises(requests.HTTPError):
        official_site.fetch_html(URL)

    assert len(request_times) == 1
    assert clock.sleeps == []


def test_unpaced_fetch_neither_waits_nor_retries(site):
    clock, queue, request_times = site
    queue.extend([_response(200, "a"), _response(200, "b"), _response(429)])

    assert official_site.fetch_html_unpaced(URL) == "a"
    assert official_site.fetch_html_unpaced(URL) == "b"
    with pytest.raises(requests.HTTPError):
        official_site.fetch_html_unpaced(URL)

    assert clock.sleeps == []
    assert len(request_times) == 3

