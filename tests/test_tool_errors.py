"""Unit tests for agents.util._tool_errors module."""

from agents.util._tool_errors import REDACTED_TOOL_ERROR_MESSAGE, get_trace_tool_error


def test_returns_original_message_when_sensitive_data_included():
    error = "KeyError: 'user_api_key'"
    result = get_trace_tool_error(trace_include_sensitive_data=True, error_message=error)
    assert result == error


def test_returns_redacted_message_when_sensitive_data_excluded():
    error = "KeyError: 'user_api_key'"
    result = get_trace_tool_error(trace_include_sensitive_data=False, error_message=error)
    assert result == REDACTED_TOOL_ERROR_MESSAGE


def test_redacted_message_is_stable():
    assert REDACTED_TOOL_ERROR_MESSAGE == "Tool execution failed. Error details are redacted."


def test_empty_error_message_with_sensitive_data():
    result = get_trace_tool_error(trace_include_sensitive_data=True, error_message="")
    assert result == ""


def test_empty_error_message_without_sensitive_data():
    result = get_trace_tool_error(trace_include_sensitive_data=False, error_message="")
    assert result == REDACTED_TOOL_ERROR_MESSAGE
