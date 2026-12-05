"""One small wrapper around the Claude API.

`structured_call` forces the model to answer by calling a tool whose input schema is a
Pydantic model, validates the answer, retries once with the validation error if it is
malformed, and logs tokens, cost and latency for every call.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from . import config, usage_log

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


@dataclass
class CallStats:
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    attempts: int = 0
    cost_usd: float = 0.0
    mock: bool = False


def _client():
    import anthropic

    if not config.ANTHROPIC_API_KEY:
        raise LLMError("ANTHROPIC_API_KEY is not set. Add it to your .env file.")
    return anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY, timeout=config.API_TIMEOUT,
                               max_retries=config.API_RETRIES)


def _friendly(e: Exception) -> str:
    """A message a student can act on, for an error raised by the Anthropic SDK."""
    import anthropic

    if isinstance(e, anthropic.AuthenticationError):
        return "The Claude API key was rejected. Check ANTHROPIC_API_KEY in your .env file."
    if isinstance(e, anthropic.PermissionDeniedError):
        return "This API key is not allowed to use the configured model. Check CREDITBRIDGE_MODEL."
    if isinstance(e, anthropic.NotFoundError):
        return f"The model '{config.MODEL}' was not found. Check CREDITBRIDGE_MODEL in your .env file."
    if isinstance(e, anthropic.RateLimitError):
        return "The Claude API is rate limiting requests right now. Wait a minute and try again."
    if isinstance(e, anthropic.APITimeoutError):
        return f"The Claude API did not answer within {config.API_TIMEOUT:.0f} seconds. Try again."
    if isinstance(e, anthropic.APIConnectionError):
        return "Could not reach the Claude API. Check your internet connection and try again."
    if isinstance(e, anthropic.InternalServerError):
        return "The Claude API had a temporary problem. Try again in a moment."
    return f"The Claude API returned an error: {str(e)[:200]}"


def _tool_use_input(response) -> dict:
    for block in response.content:
        if getattr(block, "type", None) == "tool_use":
            return block.input
    raise LLMError("Model did not call the output tool.")


def _create(client, *, system: str, messages: list, tool: dict, max_tokens: int):
    """Ask for a forced tool call; fall back to 'auto' if the model rejects forcing."""
    import anthropic

    kwargs = dict(model=config.MODEL, max_tokens=max_tokens, system=system, tools=[tool], messages=messages)
    try:
        return client.messages.create(tool_choice={"type": "tool", "name": tool["name"]}, **kwargs)
    except anthropic.BadRequestError as e:
        if "tool_choice" not in str(e):
            raise
        return client.messages.create(tool_choice={"type": "auto"}, **kwargs)


def structured_call(
    *,
    operation: str,
    system: str,
    user: str,
    output_model: Type[T],
    tool_name: str,
    tool_description: str,
    max_tokens: int = 8000,
    mock: Optional[Callable[[str], T]] = None,
    check: Optional[Callable[[T], T]] = None,
) -> tuple[T, CallStats]:
    """Call the LLM and return a validated `output_model` instance plus usage stats.

    `check` is an optional extra rule beyond the schema. It raises LLMError to reject an
    answer, which is retried exactly like a schema failure.
    """
    stats = CallStats()

    if config.MOCK_LLM:
        if mock is None:
            raise LLMError(f"No mock available for operation '{operation}'.")
        t0 = time.perf_counter()
        result = mock(user)
        stats.latency_ms = int((time.perf_counter() - t0) * 1000)
        stats.attempts, stats.mock = 1, True
        usage_log.record(operation, "mock", 0, 0, stats.latency_ms, 1, True, "mock mode")
        return result, stats

    tool = {"name": tool_name, "description": tool_description, "input_schema": output_model.model_json_schema()}
    client = _client()
    messages: list = [{"role": "user", "content": user}]
    last_error = ""
    t0 = time.perf_counter()

    for attempt in (1, 2):  # one retry, with the validation error fed back
        stats.attempts = attempt
        try:
            response = _create(client, system=system, messages=messages, tool=tool, max_tokens=max_tokens)
        except Exception as e:                      # SDK errors: network, rate limit, auth, server
            import anthropic
            if not isinstance(e, anthropic.APIError):
                raise
            stats.latency_ms = int((time.perf_counter() - t0) * 1000)
            stats.cost_usd = usage_log.record(operation, config.MODEL, stats.input_tokens, stats.output_tokens,
                                              stats.latency_ms, attempt, False, f"API error: {type(e).__name__}")
            raise LLMError(_friendly(e)) from e
        stats.input_tokens += response.usage.input_tokens
        stats.output_tokens += response.usage.output_tokens
        try:
            data = _tool_use_input(response)
            result = output_model.model_validate(data)
            if check:
                result = check(result)
            stats.latency_ms = int((time.perf_counter() - t0) * 1000)
            stats.cost_usd = usage_log.record(operation, config.MODEL, stats.input_tokens, stats.output_tokens,
                                              stats.latency_ms, attempt, True)
            return result, stats
        except (ValidationError, LLMError) as e:
            last_error = str(e)
            messages = [
                {"role": "user", "content": user},
                {"role": "assistant", "content": response.content},
                {"role": "user", "content": [
                    *[{"type": "tool_result", "tool_use_id": b.id, "content": "invalid", "is_error": True}
                      for b in response.content if getattr(b, "type", None) == "tool_use"],
                    {"type": "text", "text": f"Your output failed validation:\n{last_error[:2000]}\n"
                                             f"Call {tool_name} again with corrected data."},
                ]},
            ]

    stats.latency_ms = int((time.perf_counter() - t0) * 1000)
    stats.cost_usd = usage_log.record(operation, config.MODEL, stats.input_tokens, stats.output_tokens,
                                      stats.latency_ms, stats.attempts, False, last_error[:500])
    raise LLMError(f"Output failed validation after retry: {last_error[:500]}")


def dumps(model: BaseModel) -> str:
    return json.dumps(model.model_dump(), indent=2)
