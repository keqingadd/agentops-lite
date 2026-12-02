from __future__ import annotations

import pytest

from agentops.tools.base import ToolError, ToolRegistry

from .conftest import make_echo_spec


def test_schema_is_openai_shape():
    reg = ToolRegistry()
    reg.register(make_echo_spec())
    schemas = reg.schemas()
    assert schemas[0]["type"] == "function"
    fn = schemas[0]["function"]
    assert fn["name"] == "echo"
    assert fn["parameters"]["required"] == ["text"]
    assert fn["parameters"]["properties"]["times"]["maximum"] == 5


def test_unknown_tool_returns_structured_error():
    reg = ToolRegistry()
    reg.register(make_echo_spec())
    res = reg.call("nope", {})
    assert not res.ok
    assert res.error["code"] == "UNKNOWN_TOOL"
    assert "echo" in res.error["message"]


def test_invalid_args_lists_fields():
    reg = ToolRegistry()
    reg.register(make_echo_spec())
    res = reg.call("echo", {"text": ""})
    assert not res.ok
    assert res.error["code"] == "INVALID_ARGS"
    assert res.error["details"]["fields"][0]["field"] == "text"


def test_bad_json_arguments():
    reg = ToolRegistry()
    reg.register(make_echo_spec())
    res = reg.call("echo", "{not json")
    assert res.error["code"] == "INVALID_ARGS"


def test_string_arguments_are_parsed():
    reg = ToolRegistry()
    reg.register(make_echo_spec())
    res = reg.call("echo", '{"text":"hi","times":2}')
    assert res.ok and res.data["text"] == "hihi"


def test_handler_crash_is_wrapped():
    reg = ToolRegistry()
    reg.register(make_echo_spec().__class__(name="boom", description="x", args_model=make_echo_spec().args_model, handler=lambda a: 1 / 0))
    res = reg.call("boom", {"text": "x"})
    assert res.error["code"] == "TOOL_CRASH"
    assert "ZeroDivisionError" in res.error["message"]


def test_duplicate_registration_rejected():
    reg = ToolRegistry()
    reg.register(make_echo_spec())
    with pytest.raises(ValueError):
        reg.register(make_echo_spec())
