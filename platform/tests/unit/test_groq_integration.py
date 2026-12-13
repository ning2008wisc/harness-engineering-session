"""Offline regression tests for Groq API integration."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from shipharness.ab.clients import make_openai_client
from shipharness.config import Prices, Settings
from shipharness.runner.model import OpenAIModelClient


def test_groq_settings(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_not_real")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    s = Settings(_env_file=None)
    assert s.openai_api_key.get_secret_value() == "gsk_test_not_real"
    assert s.groq_base_url == "https://api.groq.com/openai/v1"
    assert s.openai_model == "openai/gpt-oss-120b"


def test_client_uses_groq_endpoint():
    s = Settings(_env_file=None, GROQ_API_KEY="gsk_test_not_real")
    fake = MagicMock()
    with patch.dict(sys.modules, {"openai": fake}):
        make_openai_client(s)
    assert fake.OpenAI.call_args.kwargs["base_url"] == "https://api.groq.com/openai/v1"


def test_response_omits_unsupported_store_and_service_tier():
    api = MagicMock()
    api.responses.create.return_value = SimpleNamespace(
        output=[], usage=SimpleNamespace(input_tokens=5, output_tokens=2,
                                         input_tokens_details=None, output_tokens_details=None),
        status="completed", output_text="ok", incomplete_details=None, service_tier=None
    )
    OpenAIModelClient(api).respond(
        [], [], model="openai/gpt-oss-20b", effort="medium",
        max_output_tokens=100, service_tier="auto"
    )
    kwargs = api.responses.create.call_args.kwargs
    assert "store" not in kwargs and "service_tier" not in kwargs


def test_groq_prices_present():
    p = Prices.load()
    assert p.get("openai/gpt-oss-20b").output > 0
    assert p.get("openai/gpt-oss-120b").output > 0
