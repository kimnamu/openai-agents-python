"""Unit tests for PromptUtil.to_model_input and related helpers."""

import pytest

from agents import Agent
from agents.prompts import (
    GenerateDynamicPromptData,
    Prompt,
    PromptUtil,
    _coerce_prompt_dict,
)
from agents.run_context import RunContextWrapper
from agents.usage import Usage
from tests.fake_model import FakeModel

pytestmark = pytest.mark.asyncio


def _make_context() -> RunContextWrapper:
    usage = Usage(requests=0, input_tokens=0, output_tokens=0, total_tokens=0)
    return RunContextWrapper(context=None, usage=usage)


def _make_agent() -> Agent:
    return Agent(name="test_agent", model=FakeModel())


async def test_none_prompt_returns_none():
    ctx = _make_context()
    agent = _make_agent()
    result = await PromptUtil.to_model_input(None, ctx, agent)
    assert result is None


async def test_static_prompt_dict():
    ctx = _make_context()
    agent = _make_agent()
    prompt: Prompt = {"id": "my-prompt-id"}
    result = await PromptUtil.to_model_input(prompt, ctx, agent)
    assert result is not None
    assert result["id"] == "my-prompt-id"
    assert result["version"] is None
    assert result["variables"] is None


async def test_static_prompt_with_version_and_variables():
    ctx = _make_context()
    agent = _make_agent()
    prompt: Prompt = {
        "id": "prompt-v2",
        "version": "2.0",
        "variables": {"name": "world"},
    }
    result = await PromptUtil.to_model_input(prompt, ctx, agent)
    assert result is not None
    assert result["id"] == "prompt-v2"
    assert result["version"] == "2.0"
    assert result["variables"] == {"name": "world"}


async def test_sync_dynamic_prompt_function():
    ctx = _make_context()
    agent = _make_agent()

    def my_prompt_fn(data: GenerateDynamicPromptData) -> Prompt:
        return {"id": f"dynamic-{data.agent.name}"}

    result = await PromptUtil.to_model_input(my_prompt_fn, ctx, agent)
    assert result is not None
    assert result["id"] == "dynamic-test_agent"


async def test_async_dynamic_prompt_function():
    ctx = _make_context()
    agent = _make_agent()

    async def my_async_prompt_fn(data: GenerateDynamicPromptData) -> Prompt:
        return {"id": "async-prompt", "version": "1.0"}

    result = await PromptUtil.to_model_input(my_async_prompt_fn, ctx, agent)
    assert result is not None
    assert result["id"] == "async-prompt"
    assert result["version"] == "1.0"


async def test_dynamic_prompt_returning_non_dict_raises():
    ctx = _make_context()
    agent = _make_agent()

    def bad_prompt_fn(data: GenerateDynamicPromptData):
        return "not a dict"

    with pytest.raises(Exception, match="Dynamic prompt function must return a Prompt"):
        await PromptUtil.to_model_input(bad_prompt_fn, ctx, agent)


def test_coerce_prompt_dict_passthrough():
    raw = {"id": "test-id", "version": "1.0", "variables": {"x": "y"}}
    result = _coerce_prompt_dict(raw)
    assert result["id"] == "test-id"
    assert result["version"] == "1.0"
