# /// script
# requires-python = ">=3.11"
# dependencies = ["openai>=1.60"]
# ///
"""Checks the OpenAI Responses route of `macinfer serve` with the official openai SDK.

Start the server with a model first, then run the script with uv (it installs the SDK in a
cache of its own; the project's dependencies stay as they are):

    macinfer serve models/inkling-2-mini
    uv run tools/openai_responses_check.py --base-url http://127.0.0.1:8740/v1

The script sends:
  1. a request with stream: false,
  2. a streamed request through the SDK's stream helper, which rebuilds the response from
     the events and fails on events out of order,
  3. a tool-call round trip with store: false, as Codex sends it: the output items go back
     with the call's output,
  4. a request with tool_choice naming get_weather,
  5. a request with tool_choice none.
It prints the time to the first event of the answer and the prompt tokens that the server
reused, and stops with exit code 1 when an answer breaks the API. See ADR-090.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from openai import OpenAI

INSTRUCTIONS = "You are a weather assistant. Answer in one short sentence."
TOOLS = [
    {
        "type": "function",
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "The city name."}},
            "required": ["city"],
        },
    }
]


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    sys.exit(1)


def stream(client: OpenAI, label: str, **kwargs):
    """Streams one request through the SDK's helper. Returns the final response."""
    start = time.monotonic()
    first = None
    with client.responses.stream(**kwargs) as events:
        for event in events:
            if first is None and event.type in (
                "response.output_text.delta",
                "response.reasoning_text.delta",
                "response.function_call_arguments.delta",
            ):
                first = time.monotonic() - start
        response = events.get_final_response()
    total = time.monotonic() - start
    usage = response.usage
    calls = [item for item in response.output if item.type == "function_call"]
    print(
        json.dumps(
            {
                "label": label,
                "first_token_s": round(first or total, 2),
                "total_s": round(total, 2),
                "status": response.status,
                "input_tokens": usage.input_tokens,
                "cached_tokens": usage.input_tokens_details.cached_tokens,
                "output_tokens": usage.output_tokens,
                "text": response.output_text,
                "items": [item.type for item in response.output],
                "calls": [{"name": c.name, "arguments": c.arguments} for c in calls],
            },
            ensure_ascii=False,
        )
    )
    return response


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8740/v1")
    parser.add_argument("--api-key", default="macinfer")
    parser.add_argument("--effort", default="low", help="reasoning.effort of each request")
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=0, timeout=900)

    ids = [model.id for model in client.models.list().data]
    if len(ids) != 1:
        fail(f"the server lists {ids}, not one model")
    common = {
        "model": ids[0],
        "reasoning": {"effort": args.effort},
        "max_output_tokens": args.max_tokens,
        "store": False,
    }

    # 1. stream: false
    start = time.monotonic()
    whole = client.responses.create(input="What is the capital of France? One word.", **common)
    print(
        json.dumps(
            {
                "label": "non-streaming",
                "total_s": round(time.monotonic() - start, 2),
                "status": whole.status,
                "text": whole.output_text,
                "items": [item.type for item in whole.output],
            },
            ensure_ascii=False,
        )
    )
    if whole.object != "response" or not whole.id.startswith("resp_"):
        fail("the response has the wrong object or id")
    if "paris" not in whole.output_text.lower():
        fail("the answer does not name Paris")

    # 2. streamed
    counted = stream(client, "streaming", input="Count from 1 to 5, separated by commas.", **common)
    if counted.status != "completed" or "3" not in counted.output_text:
        fail("the streamed answer does not count")

    # 3. a tool-call round trip, as Codex sends it with store: false
    items: list = [{"role": "user", "content": "What is the weather in Rome right now?"}]
    first = stream(
        client,
        "tool call",
        instructions=INSTRUCTIONS,
        input=items,
        tools=TOOLS,
        include=["reasoning.encrypted_content"],
        **common,
    )
    calls = [item for item in first.output if item.type == "function_call"]
    if not calls or calls[0].name != "get_weather":
        fail("the model did not call get_weather")
    call = calls[0]
    city = json.loads(call.arguments).get("city", "Rome")
    items += [item.model_dump(exclude_none=True) for item in first.output]
    items.append(
        {
            "type": "function_call_output",
            "call_id": call.call_id,
            "output": json.dumps({"city": city, "weather": "sunny, 21 C"}),
        }
    )
    second = stream(
        client,
        "tool result",
        instructions=INSTRUCTIONS,
        input=items,
        tools=TOOLS,
        include=["reasoning.encrypted_content"],
        **common,
    )
    if "21" not in second.output_text:
        fail("the answer to the tool result does not give the temperature")
    usage = second.usage
    print(
        json.dumps(
            {
                "label": "reuse of the second turn",
                "read": usage.input_tokens - usage.input_tokens_details.cached_tokens,
                "reused": usage.input_tokens_details.cached_tokens,
                "share": round(usage.input_tokens_details.cached_tokens / usage.input_tokens, 3),
            }
        )
    )

    # 4. tool_choice names the function
    forced = stream(
        client,
        "tool_choice function",
        instructions=INSTRUCTIONS,
        input="Hello!",
        tools=TOOLS,
        tool_choice={"type": "function", "name": "get_weather"},
        **common,
    )
    forced_calls = [item for item in forced.output if item.type == "function_call"]
    if not forced_calls or forced_calls[0].name != "get_weather":
        fail("tool_choice did not force get_weather")
    json.loads(forced_calls[0].arguments)

    # 5. tool_choice none
    none = stream(
        client,
        "tool_choice none",
        instructions=INSTRUCTIONS,
        input="Without tools: is Rome in Italy? Yes or no.",
        tools=TOOLS,
        tool_choice="none",
        **common,
    )
    if any(item.type == "function_call" for item in none.output):
        fail("tool_choice none gave a call")
    print("OK")


if __name__ == "__main__":
    main()
