"""Unit tests for batched streaming in handler.py.

One yielded item per token costs a Runpod round trip each, which capped streams
at about 9 tokens/s. These tests cover the opt-in batching without a GPU,
network or running Ollama.

    python3 -m pytest test_stream_batch.py -v
"""

import json
import sys
import types

# handler.py imports the runpod SDK at module scope; stub it when it isn't
# installed so the pure functions stay testable from a bare checkout.
if "runpod" not in sys.modules:
    try:
        import runpod  # noqa: F401
    except ImportError:
        sys.modules["runpod"] = types.ModuleType("runpod")

import pytest

import handler


class FakeClock:
    """Returns the next time from a list on each call."""

    def __init__(self, times):
        self.times = list(times)

    def __call__(self):
        return self.times.pop(0)


# --- stream_batch_seconds ------------------------------------------------------


@pytest.mark.parametrize("value", [None, "abc", True, False, -1, float("nan"), [0.2], {}])
def test_batching_off_for_missing_or_invalid_values(value):
    job_input = {} if value is None else {"stream_batch_seconds": value}
    assert handler.stream_batch_seconds(job_input) is None


@pytest.mark.parametrize("value, expected", [(0, 0.0), (0.2, 0.2), ("0.5", 0.5), (99, 5.0)])
def test_batching_interval_is_parsed_and_capped(value, expected):
    assert handler.stream_batch_seconds({"stream_batch_seconds": value}) == expected


# --- batch_lines ---------------------------------------------------------------


def test_lines_are_grouped_by_interval_and_last_batch_is_flushed():
    # start at 0; lines arrive at 0.05, 0.10, 0.25, 0.30, 0.50
    clock = FakeClock([0.0, 0.05, 0.10, 0.25, 0.30, 0.50])
    lines = [b"a", b"b", b"c", b"d", b"e"]
    assert list(handler.batch_lines(lines, 0.2, clock)) == [["a", "b", "c"], ["d", "e"]]


def test_first_line_after_slow_prompt_goes_out_alone():
    # prompt processing took 3 s, then tokens come quickly
    clock = FakeClock([0.0, 3.0, 3.02, 3.04])
    lines = [b"first", b"second", b"third"]
    assert list(handler.batch_lines(lines, 0.2, clock)) == [["first"], ["second", "third"]]


def test_empty_lines_are_skipped_and_no_empty_batch_is_sent():
    clock = FakeClock([0.0, 0.01])
    assert list(handler.batch_lines([b"", b"x", b""], 0.2, clock)) == [["x"]]
    assert list(handler.batch_lines([b"", b""], 0.2, FakeClock([0.0]))) == []


def test_zero_interval_sends_every_line_as_its_own_list():
    clock = FakeClock([0.0, 0.0, 0.0])
    assert list(handler.batch_lines([b"a", b"b"], 0.0, clock)) == [["a"], ["b"]]


def test_error_line_from_ollama_stays_in_the_batch():
    error = json.dumps({"error": "model crashed"})
    clock = FakeClock([0.0, 0.01, 0.02])
    batches = list(handler.batch_lines([b'{"message":{"content":"Hi"}}', error.encode()], 0.2, clock))
    assert batches == [['{"message":{"content":"Hi"}}', error]]


# --- handler -------------------------------------------------------------------


class FakeStreamResponse:
    ok = True

    def __init__(self, lines):
        self._lines = lines

    def iter_lines(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture
def fake_ollama(monkeypatch):
    lines = [b'{"message":{"content":"Hel"}}', b'{"message":{"content":"lo"}}', b'{"done":true}']
    monkeypatch.setattr(handler, "ensure_model", lambda model: None)
    monkeypatch.setattr(handler.session, "post", lambda *a, **k: FakeStreamResponse(lines))
    return [line.decode() for line in lines]


def run(job_input):
    base = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    return list(handler.handler({"input": {**base, **job_input}}))


def test_handler_without_batching_yields_one_string_per_line(fake_ollama):
    assert run({}) == fake_ollama


def test_handler_with_batching_yields_lists_with_every_line(fake_ollama):
    items = run({"stream_batch_seconds": 60})
    assert all(isinstance(item, list) for item in items)
    assert [line for item in items for line in item] == fake_ollama


def test_batching_input_is_not_forwarded_to_ollama(monkeypatch):
    sent = {}

    def post(url, json=None, **kwargs):
        sent.update(json)
        return FakeStreamResponse([b'{"done":true}'])

    monkeypatch.setattr(handler, "ensure_model", lambda model: None)
    monkeypatch.setattr(handler.session, "post", post)
    run({"stream_batch_seconds": 0.2})
    assert "stream_batch_seconds" not in sent
