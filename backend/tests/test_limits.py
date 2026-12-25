"""Per-visitor limits: the counter, who a visitor is, and the two routes that queue work."""

import pytest
from starlette.requests import Request
from test_api import YT, make_client, prepared_song, upload

from lyrix.api.limits import RateLimiter, visitor_key
from lyrix.domain.errors import RateLimitError


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


def make_request(client="10.0.0.9", *forwarded):
    headers = [(b"x-forwarded-for", f.encode()) for f in forwarded]
    return Request({"type": "http", "headers": headers, "client": (client, 1) if client else None})


# -- RateLimiter ---------------------------------------------------------


def test_limit_slides_with_the_window():
    clock = Clock()
    limiter = RateLimiter(2, "songs", window=3600, clock=clock)
    limiter.hit("a")
    clock.now += 600
    limiter.hit("a")
    with pytest.raises(RateLimitError) as err:
        limiter.hit("a")
    assert err.value.retry_after == 3000
    assert err.value.user_message == (
        "You've made a lot of songs in the last hour. Please try again in about 50 minutes."
    )
    limiter.hit("b")  # someone else is unaffected

    clock.now += 2999
    with pytest.raises(RateLimitError, match="used up") as err:
        limiter.hit("a")
    assert err.value.retry_after == 1 and err.value.user_message.endswith("try again in a minute.")
    clock.now += 1  # the first hit is an hour old; refused tries didn't count
    limiter.hit("a")
    with pytest.raises(RateLimitError):
        limiter.hit("a")


def test_zero_means_no_limit():
    limiter = RateLimiter(0, "songs")
    for _ in range(50):
        limiter.hit("a")


def test_undo_gives_the_hit_back():
    limiter = RateLimiter(1, "songs")
    limiter.undo("a")  # nothing to give back
    limiter.hit("a")
    limiter.undo("a")
    limiter.hit("a")
    with pytest.raises(RateLimitError):
        limiter.hit("a")


def test_old_visitors_are_forgotten():
    clock = Clock()
    limiter = RateLimiter(5, "songs", window=60, clock=clock)
    for i in range(100):
        limiter.hit(f"visitor-{i}")
    clock.now += 61
    limiter.hit("new")
    assert set(limiter._hits) == {"new"}


# -- visitor_key ---------------------------------------------------------


def test_forwarded_header_is_ignored_without_trusted_proxies():
    assert visitor_key(make_request("10.0.0.9", "1.2.3.4")) == "10.0.0.9"


def test_only_the_trusted_part_of_the_forwarded_header_counts():
    # the visitor sent "6.6.6.6"; one proxy appended the address it saw
    assert visitor_key(make_request("10.0.0.9", "6.6.6.6, 1.2.3.4"), 1) == "1.2.3.4"
    assert visitor_key(make_request("10.0.0.9", "6.6.6.6", "1.2.3.4, 172.18.0.1"), 2) == "1.2.3.4"


@pytest.mark.parametrize("forwarded", [(), ("",), ("not-an-ip",)])
def test_bad_forwarded_header_falls_back_to_the_connection(forwarded):
    assert visitor_key(make_request("10.0.0.9", *forwarded), 1) == "10.0.0.9"


def test_ipv6_visitors_are_counted_by_network():
    a = visitor_key(make_request("2001:db8:1:2::1"))
    assert a == visitor_key(make_request("2001:db8:1:2:ffff::9")) == "2001:db8:1:2::/64"
    assert a != visitor_key(make_request("2001:db8:1:3::1"))
    assert visitor_key(make_request("::ffff:1.2.3.4")) == "1.2.3.4"


def test_unknown_connection_still_has_a_key():
    assert visitor_key(make_request(None)) == "unknown"


# -- routes --------------------------------------------------------------


def test_songs_over_the_limit_get_429_and_no_record(tmp_path):
    with make_client(tmp_path, songs_per_hour=2) as c:
        assert upload(c, name="notes.txt").status_code == 415  # refused songs don't count
        assert upload(c).status_code == 202
        assert c.post("/api/songs", data={"youtube_url": YT}).status_code == 202
        for r in (upload(c), c.post("/api/songs", data={"youtube_url": YT})):
            assert r.status_code == 429
            assert r.json()["detail"].startswith("You've made a lot of songs in the last hour.")
            assert 3590 <= int(r.headers["retry-after"]) <= 3600
        assert len(c.svc.songs.all_ids()) == 2 and len(c.svc.queue) == 2


def test_parodies_have_their_own_limit(tmp_path):
    with make_client(tmp_path, songs_per_hour=1, parodies_per_hour=1) as c:
        url = f"/api/songs/{prepared_song(c)}/parodies"
        assert c.post(url, json={"lyrics": " "}).status_code == 422
        assert c.post(url, json={"lyrics": "ఒకటి"}).status_code == 202
        r = c.post(url, json={"lyrics": "ఒకటి"})
        assert r.status_code == 429 and "a lot of parodies" in r.json()["detail"]
        assert len(c.svc.parodies.all_ids()) == 1


def test_a_full_queue_does_not_use_up_the_limit(tmp_path):
    with make_client(tmp_path, songs_per_hour=2, parodies_per_hour=1) as c:
        url = f"/api/songs/{prepared_song(c)}/parodies"
        c.svc.queue.max_size = 0
        assert upload(c).status_code == 503
        assert c.post(url, json={"lyrics": "ఒకటి"}).status_code == 503
        c.svc.queue.max_size = 100
        assert upload(c).status_code == 202
        assert c.post(url, json={"lyrics": "ఒకటి"}).status_code == 202


def test_visitors_behind_a_proxy_are_counted_apart(tmp_path):
    def send(ip):
        files = {"file": ("a.mp3", b"ID3", "audio/mpeg")}
        return c.post("/api/songs", files=files, headers={"X-Forwarded-For": ip}).status_code

    with make_client(tmp_path, songs_per_hour=1, trusted_proxies=1) as c:
        assert [send("1.1.1.1"), send("2.2.2.2"), send("9.9.9.9, 1.1.1.1")] == [202, 202, 429]
