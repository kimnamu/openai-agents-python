# Troubleshooting

This guide covers common issues you may encounter when using the OpenAI Agents SDK and how to resolve them.

## Enabling debug logging

The SDK uses Python's standard `logging` module. Enable debug-level logging to see detailed internal activity, including model calls, tool execution, and handoff decisions:

```python
import logging

logging.basicConfig(level=logging.DEBUG)
```

You can also enable logging for the agents module specifically:

```python
import logging

logging.getLogger("agents").setLevel(logging.DEBUG)
```

For even more detail, enable HTTP-level tracing from the underlying OpenAI client:

```python
import logging

logging.getLogger("openai").setLevel(logging.DEBUG)
logging.getLogger("httpx").setLevel(logging.DEBUG)
```

## Common errors

### `MaxTurnsExceeded`

**Symptom:** Your agent run raises [`MaxTurnsExceeded`][agents.exceptions.MaxTurnsExceeded].

**Cause:** The agent loop exceeded the configured maximum number of turns. This typically happens when:

-   The agent is stuck in a tool-call loop (calling the same tool repeatedly without making progress).
-   The task requires more iterations than the default limit allows.

**Solutions:**

1.  Increase the turn limit via [`RunConfig`][agents.run_config.RunConfig]:

    ```python
    from agents import Runner, RunConfig

    result = await Runner.run(
        agent,
        "Complex task...",
        run_config=RunConfig(max_turns=50),
    )
    ```

2.  If the agent is looping, improve your instructions or tool descriptions to help the model know when to stop.

3.  Use an error handler to gracefully recover:

    ```python
    from agents import RunConfig

    async def handle_max_turns(data):
        return {"final_output": "I need more steps to complete this task."}

    config = RunConfig(
        max_turns=10,
        run_error_handlers={"max_turns": handle_max_turns},
    )
    ```

### `ModelBehaviorError`

**Symptom:** Your agent run raises [`ModelBehaviorError`][agents.exceptions.ModelBehaviorError].

**Cause:** The model produced output that the SDK cannot process. Common cases:

-   The model called a tool that is not registered with the agent.
-   The model returned malformed JSON for a tool call or structured output.

**Solutions:**

1.  Make sure all tools referenced in the agent's instructions are actually registered:

    ```python
    agent = Agent(
        name="Assistant",
        instructions="Use the search tool to find answers.",
        tools=[search_tool],  # Ensure the tool is listed here
    )
    ```

2.  For structured output issues, verify your `output_type` Pydantic model is well-defined with clear field descriptions.

3.  If you want the agent to recover from unknown tool calls instead of raising, enable opt-in recovery:

    ```python
    config = RunConfig(tool_not_found_behavior="return_error_to_model")
    ```

### `UserError`

**Symptom:** [`UserError`][agents.exceptions.UserError] is raised during setup or execution.

**Cause:** The SDK detected a configuration problem, such as:

-   Invalid agent configuration (e.g., conflicting options).
-   Passing an incorrect type to a method.
-   Using features that require specific setup.

**Solution:** Read the error message carefully; it describes what was misconfigured. Common cases:

-   Passing `AgentHooks` to `Runner.run()` (use `RunHooks` instead).
-   Using a prompt function that returns a non-dict value.

### `InputGuardrailTripwireTriggered` / `OutputGuardrailTripwireTriggered`

**Symptom:** A guardrail exception is raised during execution.

**Cause:** A guardrail you configured detected content that should block the run.

**Solutions:**

1.  This is expected behavior when guardrails do their job. Handle the exception to provide a user-friendly response:

    ```python
    from agents import InputGuardrailTripwireTriggered

    try:
        result = await Runner.run(agent, user_input)
    except InputGuardrailTripwireTriggered as e:
        print(f"Request blocked: {e.guardrail_result.guardrail.__class__.__name__}")
    ```

2.  If the guardrail is too aggressive, adjust its configuration or threshold.

### API key and authentication errors

**Symptom:** `AuthenticationError` or `401` responses.

**Solutions:**

1.  Verify your `OPENAI_API_KEY` environment variable is set correctly:

    ```bash
    echo $OPENAI_API_KEY
    ```

2.  If using a custom client, ensure it is configured before the first run:

    ```python
    from agents import set_default_openai_key

    set_default_openai_key("sk-...")
    ```

3.  For tracing, the same API key is used by default. If you need a separate key for tracing, configure it via [`set_tracing_export_api_key()`][agents.set_tracing_export_api_key].

### Connection and timeout errors

**Symptom:** `APIConnectionError`, `APITimeoutError`, or network-related failures.

**Solutions:**

1.  Check your network connectivity and any proxy settings.
2.  If behind a corporate proxy, configure the OpenAI client accordingly:

    ```python
    import httpx
    from openai import AsyncOpenAI
    from agents import set_default_openai_client

    client = AsyncOpenAI(
        http_client=httpx.AsyncClient(proxy="http://proxy:8080")
    )
    set_default_openai_client(client)
    ```

3.  For timeout issues with long-running tool calls, adjust the model timeout in [`ModelSettings`][agents.model_settings.ModelSettings]:

    ```python
    from agents import Agent, ModelSettings

    agent = Agent(
        name="Assistant",
        model_settings=ModelSettings(timeout=120),
    )
    ```

## Session and memory issues

### Session data not persisting between runs

**Cause:** You may be creating a new session object for each run instead of reusing the same instance.

**Solution:** Keep a reference to the session and pass it to each run:

```python
from agents import Agent, Runner
from agents.extensions.memory import SQLiteSession

session = SQLiteSession(session_id="user-123", db_path="conversations.db")

# First run
result = await Runner.run(agent, "Hello", session=session)

# Second run — session carries conversation history
result = await Runner.run(agent, "What did I just say?", session=session)
```

### In-memory session lost on restart

**Cause:** The default `:memory:` SQLite database does not persist across process restarts.

**Solution:** Use a file-based database path:

```python
session = SQLiteSession(session_id="user-123", db_path="./data/sessions.db")
```

## Tracing issues

### Traces appear but spans show "No spans found"

**Cause:** This is typically a server-side indexing delay or a mismatch between the tracing API key and the dashboard you are viewing.

**Solutions:**

1.  Wait a few seconds and refresh the traces dashboard.
2.  Verify you are viewing traces in the same organization/project that the API key belongs to.
3.  Ensure `trace_include_sensitive_data` is set appropriately if you need to see input/output content.

### Traces not appearing at all

**Solutions:**

1.  Verify tracing is not disabled:

    ```python
    from agents import RunConfig

    # Tracing is enabled by default; ensure you haven't disabled it
    config = RunConfig(tracing_disabled=False)
    ```

2.  Check that your API key has tracing permissions.
3.  If using a custom trace processor, ensure it is properly exporting spans.

## Tool execution issues

### Tool timeout

**Symptom:** [`ToolTimeoutError`][agents.exceptions.ToolTimeoutError] is raised.

**Solution:** Increase the tool's timeout or optimize the tool function:

```python
from agents import function_tool

@function_tool(timeout=60)
async def slow_search(query: str) -> str:
    """Search that may take a while."""
    # ...
```

### Tool returning unexpected results

**Solutions:**

1.  Verify your tool's return type. Tools should return `str` or a JSON-serializable value.
2.  Add clear docstrings to your tool functions so the model understands how to use them.
3.  Check the tool's type annotations match what the function actually returns.

## Getting help

If your issue is not covered here:

1.  Search existing [GitHub issues](https://github.com/openai/openai-agents-python/issues) for similar problems.
2.  Open a new issue with a minimal reproducible example and the full error traceback.
3.  Include your SDK version (`pip show openai-agents`) and Python version in the report.
