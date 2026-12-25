"""Explicit plugin transport causes retain core classification and guarded retries (#175903)."""

import ssl
from unittest.mock import MagicMock, patch

import httpx
import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from tests.agent.test_streaming import _make_stream_chunk


class PluginError(Exception):
    code = "gemini_stream_error"
    status_code = None


class GeminiAPIError(PluginError):
    pass


class AuthenticationError(PluginError):
    pass


class RateLimitError(PluginError):
    pass


def _wrapped(cause, *, status=None, context=False, error_type=PluginError, message="plugin stream failed"):
    error = error_type(message)
    error.status_code = status
    if context:
        error.__context__ = cause
    else:
        error.__cause__ = cause
    return error


def _certificate_error():
    cause = httpx.ConnectError("connection failed")
    cause.__cause__ = ssl.SSLCertVerificationError(1, "certificate verify failed")
    return _wrapped(cause)


def _nested_error():
    middle = Exception("adapter")
    middle.__cause__ = httpx.ReadError("broken pipe")
    return _wrapped(middle)


def _cycle_error():
    error = _wrapped(httpx.ReadError("broken pipe"))
    error.__cause__.__cause__ = error
    return error


def _inner_status_error():
    middle = _wrapped(httpx.ReadError("broken pipe"), status=400)
    return _wrapped(middle)


def _read_error():
    return _wrapped(httpx.ReadError("broken pipe"))


def _timeout_error():
    return _wrapped(httpx.ReadTimeout(""))


def _gemini_error(cause, **kwargs):
    return _wrapped(cause, error_type=GeminiAPIError, message=f"Gemini streaming request failed: {cause}", **kwargs)


def _gemini_read():
    return _gemini_error(httpx.ReadError("broken pipe"))


def _gemini_timeout():
    return _gemini_error(httpx.ReadTimeout(""))


def _auth_body():
    error = _gemini_read()
    error.body = {"error": {"code": "invalid_api_key"}}
    return error


def _auth_body_message():
    error = _auth_body()
    error.body["error"]["message"] = "invalid api key"
    return error


def _named_auth():
    return _wrapped(httpx.ReadError("broken pipe"), error_type=AuthenticationError)


def _named_rate():
    return _wrapped(httpx.ReadError("broken pipe"), error_type=RateLimitError)


def _semantic_message():
    return _wrapped(httpx.ReadError("broken pipe"), message="invalid api key")


def _gemini_semantic_message():
    return _gemini_error(httpx.ReadError("invalid api key"))


def _gemini_semantic_outer():
    return _wrapped(httpx.ReadError("broken pipe"), error_type=GeminiAPIError, message="invalid api key")


def _gemini_other_message():
    return _wrapped(httpx.ReadError("broken pipe"), error_type=GeminiAPIError, message="stream failed")


def _outer_status_error():
    return _wrapped(httpx.ReadError("broken pipe"), status=400)


def _context_error():
    return _wrapped(httpx.ReadError("broken pipe"), context=True)


def _os_error():
    return _wrapped(OSError("local operation failed"))


def _interrupted_error():
    error = InterruptedError("request interrupted")
    error.__cause__ = httpx.ReadError("broken pipe")
    return error


@pytest.mark.parametrize("make_error, expected, status", [
    (_read_error, FailoverReason.timeout, None),
    (_timeout_error, FailoverReason.timeout, None),
    (_nested_error, FailoverReason.timeout, None),
    (_gemini_read, FailoverReason.timeout, None),
    (_gemini_timeout, FailoverReason.timeout, None),
    (_outer_status_error, FailoverReason.format_error, 400),
    (_inner_status_error, FailoverReason.format_error, 400),
    (_context_error, FailoverReason.unknown, None),
    (_os_error, FailoverReason.unknown, None),
    (_certificate_error, FailoverReason.ssl_cert_verification, None),
    (_cycle_error, FailoverReason.unknown, None),
    (_auth_body, FailoverReason.unknown, None),
    (_auth_body_message, FailoverReason.auth, None),
    (_named_auth, FailoverReason.auth, 401),
    (_named_rate, FailoverReason.rate_limit, 429),
    (_semantic_message, FailoverReason.auth, None),
    (_gemini_semantic_message, FailoverReason.auth, None),
    (_gemini_semantic_outer, FailoverReason.auth, None),
    (_gemini_other_message, FailoverReason.timeout, None),
])
def test_explicit_plugin_transport_cause(make_error, expected, status):
    error = make_error()
    result = classify_api_error(error, provider="gemini", model="test-model")
    assert result.reason is expected
    assert result.status_code == status
    assert result.provider == "gemini"
    assert result.model == "test-model"
    if make_error is _auth_body_message:
        assert result.message == "invalid api key"
    else:
        assert result.message == str(error)
    if expected is FailoverReason.ssl_cert_verification:
        assert not result.retryable


@pytest.mark.parametrize("make_error, retry, delivered", [
    (_gemini_read, True, False),
    (_gemini_timeout, True, False),
    (_read_error, False, False),
    (_auth_body, False, False),
    (_auth_body_message, False, False),
    (_named_auth, False, False),
    (_named_rate, False, False),
    (_semantic_message, False, False),
    (_gemini_semantic_message, False, False),
    (_gemini_semantic_outer, False, False),
    (_gemini_other_message, True, False),
    (_outer_status_error, False, False),
    (_inner_status_error, False, False),
    (_context_error, False, False),
    (_os_error, False, False),
    (_certificate_error, False, False),
    (_interrupted_error, False, False),
    (_gemini_read, False, True),
])
@patch("run_agent.AIAgent._create_request_openai_client")
@patch("run_agent.AIAgent._close_request_openai_client")
def test_wrapped_transport_retry_preserves_delivery_and_status_guards(mock_close, mock_create, make_error, retry, delivered):
    from run_agent import AIAgent

    error = make_error()
    calls = 0

    def _create(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            def _drop():
                yield _make_stream_chunk(content="Already delivered." if delivered else " \n")
                raise error
            return _drop()
        return iter([_make_stream_chunk(content="Recovered answer."), _make_stream_chunk(finish_reason="stop")])

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = _create
    mock_create.return_value = mock_client
    agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    agent.stream_delta_callback = lambda text: None

    with patch.dict("os.environ", {"HERMES_STREAM_RETRIES": "1"}):
        if retry:
            response = agent._interruptible_streaming_api_call({})
            assert response.choices[0].message.content == "Recovered answer."
            assert calls == 2
        elif delivered:
            response = agent._interruptible_streaming_api_call({})
            assert "Already delivered." in response.choices[0].message.content
            assert calls == 1
        else:
            with pytest.raises(type(error)) as caught:
                agent._interruptible_streaming_api_call({})
            assert caught.value is error
            assert calls == 1
