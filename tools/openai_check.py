# /// script
# requires-python = ">=3.11"
# dependencies = ["openai>=1.60"]
# ///
"""Checks the OpenAI Chat Completions route of `macinfer serve` with the official openai SDK.

Start the server with a model first, then run the script with uv (it installs the SDK in a
cache of its own; the project's dependencies stay as they are):

    macinfer serve models/inkling-2-mini
    uv run tools/openai_check.py --base-url http://127.0.0.1:8740/v1

The script lists the models, then sends:
  1. a request with stream: false,
  2. a streamed request with usage,
  3. a tool-call round trip: a streamed request that calls get_weather, then the result. The
     answer goes back as most OpenAI clients send it, without reasoning_content,
  4. a request with tool_choice naming get_weather,
  5. a request with tool_choice none.
It prints the time to the first token and the prompt tokens that the server reused, and
stops with exit code 1 when an answer breaks the API. See ADR-089.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from openai import OpenAI

SYSTEM = "You are a weather assistant. Answer in one short sentence."
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "The city name."}},
                "required": ["city"],
            },
        },
    }
]


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    sys.exit(1)


def cached(usage) -> int:
    details = getattr(usage, "prompt_tokens_details", None)
    return getattr(details, "cached_tokens", 0) or 0


def stream(client: OpenAI, label: str, **kwargs) -> dict:
    """Streams one request. Returns the text, the reasoning, the calls and the times."""
    start = time.monotonic()
    first = None
    text, reasoning, calls, finish, usage = "", "", {}, None, None
    for chunk in client.chat.completions.create(
        stream=True, stream_options={"include_usage": True}, **kwargs
    ):
        if chunk.usage is not None:
            usage = chunk.usage
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        piece = getattr(delta, "reasoning_content", None) or ""
        if (delta.content or piece or delta.tool_calls) and first is None:
            first = time.monotonic() - start
        reasoning += piece
        text += delta.content or ""
        for call in delta.tool_calls or []:
            slot = calls.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
            slot["id"] = call.id or slot["id"]
            if call.function is not None:
                slot["name"] = call.function.name or slot["name"]
                slot["arguments"] += call.function.arguments or ""
        finish = chunk.choices[0].finish_reason or finish
    total = time.monotonic() - start
    if usage is None:
        fail(f"{label}: no usage chunk")
    result = {
        "label": label,
        "first_token_s": round(first or total, 2),
        "total_s": round(total, 2),
        "prompt_tokens": usage.prompt_tokens,
        "cached_tokens": cached(usage),
        "completion_tokens": usage.completion_tokens,
        "finish_reason": finish,
        "text": text,
        "reasoning_chars": len(reasoning),
        "calls": [calls[i] for i in sorted(calls)],
    }
    print(json.dumps(result, ensure_ascii=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8740/v1")
    parser.add_argument("--api-key", default="macinfer")
    parser.add_argument("--effort", default="low", help="reasoning_effort of each request")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--system-file",
        help="a text file to put after the system prompt of the tool round, to measure the "
        "reuse with a prompt of the size of a coding agent's",
    )
    args = parser.parse_args()
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=0, timeout=900)

    models = client.models.list()
    ids = [model.id for model in models.data]
    print(json.dumps({"models": ids}))
    if len(ids) != 1:
        fail(f"the server lists {ids}, not one model")
    model = ids[0]
    common = {"model": model, "reasoning_effort": args.effort, "max_tokens": args.max_tokens}

    # 1. stream: false
    start = time.monotonic()
    whole = client.chat.completions.create(
        messages=[{"role": "user", "content": "What is the capital of France? One word."}],
        **common,
    )
    message = whole.choices[0].message
    print(
        json.dumps(
            {
                "label": "non-streaming",
                "total_s": round(time.monotonic() - start, 2),
                "prompt_tokens": whole.usage.prompt_tokens,
                "cached_tokens": cached(whole.usage),
                "finish_reason": whole.choices[0].finish_reason,
                "text": message.content,
                "reasoning_chars": len(getattr(message, "reasoning_content", None) or ""),
            },
            ensure_ascii=False,
        )
    )
    if whole.object != "chat.completion" or not whole.id.startswith("chatcmpl-"):
        fail("the completion has the wrong object or id")
    if "paris" not in (message.content or "").lower():
        fail("the answer does not name Paris")

    # 2. streamed, with usage
    stream(
        client,
        "streaming",
        messages=[{"role": "user", "content": "Count from 1 to 5, separated by commas."}],
        **common,
    )

    # 3. a tool-call round trip
    system = SYSTEM
    if args.system_file:
        with open(args.system_file, encoding="utf-8") as file:
            system += "\n\nReference material:\n\n" + file.read()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "What is the weather in Rome right now?"},
    ]
    first = stream(client, "tool call", messages=messages, tools=TOOLS, **common)
    if first["finish_reason"] != "tool_calls" or not first["calls"]:
        fail("the model did not call get_weather")
    call = first["calls"][0]
    if call["name"] != "get_weather" or not call["id"].startswith("call_"):
        fail(f"unexpected call {call}")
    arguments = json.loads(call["arguments"])
    # As most OpenAI clients send it back: no reasoning_content.
    messages.append(
        {
            "role": "assistant",
            "content": first["text"] or None,
            "tool_calls": [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps({"city": arguments.get("city", "Rome"), "weather": "sunny, 21 C"}),
        }
    )
    second = stream(client, "tool result", messages=messages, tools=TOOLS, **common)
    if second["finish_reason"] != "stop" or "21" not in second["text"]:
        fail("the answer to the tool result does not give the temperature")
    reused = second["cached_tokens"] / max(second["prompt_tokens"], 1)
    print(
        json.dumps(
            {
                "label": "reuse of the second turn",
                "read": second["prompt_tokens"] - second["cached_tokens"],
                "reused": second["cached_tokens"],
                "share": round(reused, 3),
            }
        )
    )

    # 4. tool_choice names the function
    forced = stream(
        client,
        "tool_choice function",
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Hello!"}],
        tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
        **common,
    )
    if forced["finish_reason"] != "tool_calls" or forced["calls"][0]["name"] != "get_weather":
        fail("tool_choice did not force get_weather")
    json.loads(forced["calls"][0]["arguments"])

    # 5. tool_choice none
    none = stream(
        client,
        "tool_choice none",
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Without tools: is Rome in Italy? Yes or no."},
        ],
        tools=TOOLS,
        tool_choice="none",
        **common,
    )
    if none["calls"]:
        fail("tool_choice none gave a call")
    print("OK")


if __name__ == "__main__":
    main()
