"""Provider routing and the boundary between local context and the outgoing message."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pandas as pd
import pytest

from autoxgb.assistant import ConversationalAssistant, Intent


@pytest.fixture
def clients(monkeypatch):
    sdk = Mock()
    for name in ("openai", "anthropic", "boto3"):
        monkeypatch.setitem(sys.modules, name, sdk)
    return sdk


def test_default_is_local_even_with_provider_settings(clients, monkeypatch):
    monkeypatch.setenv("AUTOXGB_LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("AUTOXGB_LLM_API_KEY", "example")
    monkeypatch.setenv("AUTOXGB_LLM_MODEL", "test-model")
    assistant = ConversationalAssistant()
    assert assistant.chat("help")["intent"] == "help"
    assert clients.mock_calls == []


@pytest.mark.parametrize(
    "provider,options,constructor",
    [
        ("gpt4", {"model": "custom"}, call.OpenAI(api_key="example")),
        (
            "openai-compatible",
            {"model": "custom", "base_url": "http://localhost:11434/v1"},
            call.OpenAI(api_key="example", base_url="http://localhost:11434/v1"),
        ),
        (
            "azure-openai",
            {
                "azure_endpoint": "https://example.invalid",
                "deployment": "custom",
                "api_version": "v1",
            },
            call.AzureOpenAI(
                api_key="example", azure_endpoint="https://example.invalid", api_version="v1"
            ),
        ),
        ("claude", {"model": "custom"}, call.Anthropic(api_key="example")),
        ("bedrock", {"model": "custom"}, call.client("bedrock-runtime")),
    ],
)
def test_only_current_message_reaches_provider(
    provider, options, constructor, clients, monkeypatch
):
    monkeypatch.setenv("AUTOXGB_LLM_BASE_URL", "https://unused.invalid/v1")
    monkeypatch.setenv("AUTOXGB_LLM_MODEL", "unused")
    monkeypatch.setenv("AUTOXGB_LLM_API_KEY", "unused")
    key = None if provider == "bedrock" else "example"
    assistant = ConversationalAssistant(provider, key, 1, **options)
    assert clients.mock_calls == [constructor]
    question = "Show data summary"
    messages = [{"role": "user", "content": question}]
    if provider == "bedrock":
        invoke = clients.client.return_value.converse
        invoke.return_value = {"output": {"message": {"content": [{"text": "answer"}]}}}
        expected = call(
            modelId="custom", messages=[{"role": "user", "content": [{"text": question}]}]
        )
    elif provider == "claude":
        invoke = clients.Anthropic.return_value.messages.create
        invoke.return_value = SimpleNamespace(content=[SimpleNamespace(type="text", text="answer")])
        expected = call(model="custom", messages=messages, max_tokens=1024)
    else:
        client = clients.AzureOpenAI if provider == "azure-openai" else clients.OpenAI
        invoke = client.return_value.chat.completions.create
        invoke.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
        )
        expected = call(model="custom", messages=messages)

    assistant.chat("Earlier private message")
    frame = pd.DataFrame({"private column": [123, 456]})
    assistant.load_dataset(frame, "private dataset")
    assistant.set_target("private column")
    assistant.context.last_results = {"score": 0.975}
    clients.reset_mock()
    reply = assistant.chat(question)
    assert invoke.call_args_list == [expected]
    assert len(clients.mock_calls) == 1
    assert reply["message"] == "answer"
    assert reply["intent"] == "analyze"
    assert reply["actions"][0]["type"] == "show_stats"
    pd.testing.assert_frame_equal(reply["data"], frame)
    assert [m.content for m in assistant.context.conversation_history] == [question, "answer"]


def test_compatible_provider_from_environment(clients, monkeypatch):
    monkeypatch.setenv("AUTOXGB_LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("AUTOXGB_LLM_MODEL", "my-model")
    monkeypatch.setenv("AUTOXGB_LLM_API_KEY", "example")
    assistant = ConversationalAssistant("openai-compatible")
    clients.OpenAI.assert_called_once_with(base_url="https://example.invalid/v1", api_key="example")
    invoke = clients.OpenAI.return_value.chat.completions.create
    invoke.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))]
    )
    assert assistant.chat("hi")["message"] == "hello"
    invoke.assert_called_once_with(model="my-model", messages=[{"role": "user", "content": "hi"}])


@pytest.mark.parametrize(
    "provider,options,missing",
    [
        ("openai-compatible", {"model": "custom"}, "base_url"),
        ("openai-compatible", {"base_url": "https://example.invalid"}, "model"),
        ("azure-openai", {"deployment": "custom", "api_version": "v1"}, "azure_endpoint"),
        (
            "azure-openai",
            {"azure_endpoint": "https://example.invalid", "api_version": "v1"},
            "deployment",
        ),
        (
            "azure-openai",
            {"azure_endpoint": "https://example.invalid", "deployment": "custom"},
            "api_version",
        ),
        ("bedrock", {}, "model"),
        ("claude", {}, "model"),
        ("gpt4", {}, "model"),
        ("gpt4", {"model": "custom", "base_url": "https://example.invalid"}, "base_url"),
        ("typo", {}, "provider"),
    ],
)
def test_missing_configuration_never_falls_back_to_a_vendor(
    clients, monkeypatch, provider, options, missing
):
    for name in ("AUTOXGB_LLM_MODEL", "AUTOXGB_LLM_BASE_URL", "AUTOXGB_LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match=missing):
        ConversationalAssistant(provider, **options)
    assert clients.mock_calls == []


def test_provider_failure_does_not_leave_half_a_turn(clients):
    assistant = ConversationalAssistant("gpt4", "example", model="custom")
    invoke = clients.OpenAI.return_value.chat.completions.create
    invoke.side_effect = TimeoutError("test timeout")
    with pytest.raises(TimeoutError, match="test timeout"):
        assistant.chat("help")
    assert assistant.context.conversation_history == []


def test_keyless_compatible_endpoint_uses_a_placeholder(clients, monkeypatch):
    monkeypatch.delenv("AUTOXGB_LLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    ConversationalAssistant("openai-compatible", base_url="http://localhost:11434/v1", model="demo")
    clients.OpenAI.assert_called_once_with(base_url="http://localhost:11434/v1", api_key="local")


def test_empty_completion_does_not_look_like_a_local_answer(clients):
    assistant = ConversationalAssistant("gpt4", "example", model="custom")
    clients.OpenAI.return_value.chat.completions.create.return_value = SimpleNamespace(choices=[])
    with pytest.raises(ValueError, match="no text"):
        assistant.chat("help")
    assert assistant.context.conversation_history == []


def test_zero_context_window_keeps_no_history():
    assistant = ConversationalAssistant(context_window=0)
    for _ in range(3):
        assistant.chat("help")
    assert assistant.context.conversation_history == []


def test_context_window_of_one_keeps_the_last_turn():
    assistant = ConversationalAssistant(context_window=1)
    for _ in range(3):
        assistant.chat("help")
    assert [m.role for m in assistant.context.conversation_history] == [
        "user",
        "assistant",
    ]


@pytest.mark.parametrize("context_window", [-1, 1.5, "2", True, None])
def test_invalid_context_window_is_rejected(context_window):
    with pytest.raises(ValueError, match="context_window"):
        ConversationalAssistant(context_window=context_window)


@pytest.mark.parametrize(
    "message,expected_intent",
    [
        ("Show statistics for profit", Intent.ANALYZE_DATA),
        ("What is the benefit of SHAP?", Intent.EXPLAIN),
        ("Train a classification model", Intent.TRAIN_MODEL),
        ("Fit a regression model", Intent.TRAIN_MODEL),
        ("Forecast next month's sales", Intent.FORECAST),
        ("Explain feature importance", Intent.EXPLAIN),
        ("Analyze the dataset", Intent.ANALYZE_DATA),
        ("Tune hyperparameters", Intent.TUNE_PARAMETERS),
        ("Compare two models", Intent.COMPARE_MODELS),
        ("Help me get started", Intent.HELP),
        ("Hello there", Intent.UNKNOWN),
    ],
)
def test_detect_intent_respects_word_boundaries(message, expected_intent):
    assistant = ConversationalAssistant()
    intent, _ = assistant._detect_intent(message)
    assert intent is expected_intent
