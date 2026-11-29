import sys
import types

import pytest

import ai_analyzer


def test_provider_requires_key():
    with pytest.raises(ValueError):
        ai_analyzer.get_provider()


def test_provider_auto_and_explicit(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert ai_analyzer.get_provider() == "openai"
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    assert ai_analyzer.get_provider() == "gemini"  # 둘 다 있으면 gemini
    monkeypatch.setenv("AI_PROVIDER", "openai")
    assert ai_analyzer.get_provider() == "openai"


def _fake_gemini(monkeypatch, captured):
    class Models:
        def generate_content(self, model, contents):
            captured.update(model=model, prompt=contents)
            return types.SimpleNamespace(text="gemini 결과")

    genai = types.SimpleNamespace(Client=lambda api_key: types.SimpleNamespace(models=Models()))
    google = types.ModuleType("google")
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)


def test_run_gemini_sends_stats_and_memos(monkeypatch):
    captured = {}
    _fake_gemini(monkeypatch, captured)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    provider, text = ai_analyzer.run_ai_analysis({"overall": {"win_rate": 42.5}}, ["손절 늦음"])
    assert (provider, text) == ("gemini", "gemini 결과")
    assert '"win_rate": 42.5' in captured["prompt"]
    assert "- 손절 늦음" in captured["prompt"]
    assert "잘하고 있는 점" in captured["prompt"]


def test_run_openai(monkeypatch):
    captured = {}

    class Completions:
        def create(self, model, messages, temperature):
            captured.update(model=model, prompt=messages[0]["content"])
            msg = types.SimpleNamespace(content="openai 결과")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions()))
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda api_key: client))
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_MODEL", "my-model")
    provider, text = ai_analyzer.run_ai_analysis({}, [])
    assert (provider, text) == ("openai", "openai 결과")
    assert captured["model"] == "my-model"
    assert "(없음)" in captured["prompt"]
