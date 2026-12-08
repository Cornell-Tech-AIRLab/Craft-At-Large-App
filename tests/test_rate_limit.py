import httpx

from craft_at_large_app.console import is_rate_limited


def _status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://example.hf.space/session")
    response = httpx.Response(code, request=request)
    return httpx.HTTPStatusError(f"Client error '{code}'", request=request, response=response)


def test_429_counts_as_rate_limited():
    assert is_rate_limited(_status_error(429))


def test_other_errors_do_not():
    assert not is_rate_limited(_status_error(500))
    assert not is_rate_limited(RuntimeError("connection refused"))
