"""Exercise the real (non-mock) LLM path against a fake Claude client."""
from types import SimpleNamespace

import pytest

from creditbridge import config, llm, usage_log
from creditbridge.schemas import Transcript


def _resp(payload, tin=1000, tout=200):
    return SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", id="tu_1", name="save_transcript", input=payload)],
        usage=SimpleNamespace(input_tokens=tin, output_tokens=tout),
    )


@pytest.fixture
def real_mode(monkeypatch):
    monkeypatch.setattr(config, "MOCK_LLM", False)
    monkeypatch.setattr(llm, "_client", lambda: object())


def _call():
    return llm.structured_call(operation="test", system="s", user="u", output_model=Transcript,
                               tool_name="save_transcript", tool_description="d")


def test_valid_tool_output_is_parsed_and_costed(real_mode, monkeypatch):
    good = {"courses": [{"code": "CSC-5", "title": "Programming I", "units": 4, "grade": "A"}]}
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(good))
    result, stats = _call()
    assert result.courses[0].code == "CSC-5"
    assert stats.attempts == 1
    assert stats.cost_usd == pytest.approx((1000 * 2.0 + 200 * 10.0) / 1e6)


def test_invalid_output_is_retried_once_with_the_error(real_mode, monkeypatch):
    bad = {"courses": [{"code": "CSC-5", "title": "Programming I", "units": 99}]}
    good = {"courses": [{"code": "CSC-5", "title": "Programming I", "units": 4}]}
    sent = []

    def fake_create(client, *, system, messages, tool, max_tokens):
        sent.append(messages)
        return _resp(bad if len(sent) == 1 else good)

    monkeypatch.setattr(llm, "_create", fake_create)
    result, stats = _call()
    assert stats.attempts == 2 and result.courses[0].units == 4
    assert "failed validation" in sent[1][-1]["content"][-1]["text"]   # error fed back to the model
    assert stats.input_tokens == 2000                                  # both attempts counted


def test_gives_up_after_two_bad_answers_and_logs_failure(real_mode, monkeypatch):
    bad = {"courses": [{"code": "CSC-5", "title": "Programming I", "units": 99}]}
    monkeypatch.setattr(llm, "_create", lambda *a, **k: _resp(bad))
    with pytest.raises(llm.LLMError):
        _call()
    assert usage_log.all_calls()[0]["ok"] == 0
