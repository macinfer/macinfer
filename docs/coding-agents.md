# Use MacInfer with coding agents

`macinfer serve` runs a local server on `http://127.0.0.1:8740`. It speaks the Anthropic Messages API and the OpenAI Chat Completions and Responses APIs. A coding agent is an app that edits code and runs tools with a language model. Any agent that accepts a custom base URL and model id works with MacInfer.

Six agents have end-to-end tests: Claude Code, Codex, DeepSeek Harness, Pi, OpenCode, and fx. Kilo Code and Zed come from their own documentation. If you test one, report the result in [issue #12](https://github.com/macinfer/macinfer/issues/12).

## Start the server

1. Pull a model, such as `macinfer pull inkling-2-mini` or `macinfer pull qwen4-35b-a3b-fp8`.
2. Start the server with that model name or folder:

```bash
macinfer serve inkling-2-mini
```

You can also run `macinfer serve` with no arguments to pick an installed model and print the setup snippet for your coding agent.

Keep these rules in mind for every agent below:

- The model id is the folder name (for example `inkling-2-mini`, `qwen4-35b-a3b-fp8`, `mistral-5-nano`, `gemma-4-26b-a4b-it`, or `deepseek-v4-flash-0731`). Replace `inkling-2-mini` below with the folder you pulled.
- Without `--api-key-file`, the server accepts any API key, so the examples use `macinfer`.
- The default context is 65,536 tokens (`--context` changes it).
- Models read text only, and reasoning counts toward the output limit. If answers stop early, raise the output limit in the agent configuration.
- If an agent returns HTTP 404, add or remove `/v1` at the end of the base URL.

## Claude Code (tested)

Set these variables in the shell that starts `claude`:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8740
export ANTHROPIC_API_KEY=macinfer
export ANTHROPIC_MODEL=inkling-2-mini
export ANTHROPIC_DEFAULT_OPUS_MODEL=inkling-2-mini
export ANTHROPIC_DEFAULT_SONNET_MODEL=inkling-2-mini
export ANTHROPIC_DEFAULT_HAIKU_MODEL=inkling-2-mini
claude
```

The three `ANTHROPIC_DEFAULT_*` variables stop background requests for Claude models. Ignore the single `[claude-code:unrecognized_model]` warning.

## Codex (tested)

1. Install Codex with `npm install -g @openai/codex`.
2. Add this provider to `~/.codex/config.toml`:

```toml
model = "inkling-2-mini"
model_provider = "macinfer"
model_context_window = 65536

[model_providers.macinfer]
name = "MacInfer"
base_url = "http://127.0.0.1:8740/v1"
env_key = "MACINFER_API_KEY"
```

3. Start Codex with `MACINFER_API_KEY` set:

```bash
export MACINFER_API_KEY=macinfer
codex
```

Keep `model_context_window` equal to the server context. Do not set `wire_api = "chat"` or `capabilities.remote_compaction`. Ignore the single `Model metadata for inkling-2-mini not found` message.

## DeepSeek Harness desktop app (tested)

Add this entry to `~/Library/Application Support/dsh-desktop/harness/profiles/desktop/cordis.patch.yml`:

```yaml
- id: llm-deepseek
  config:
    baseURL: http://127.0.0.1:8740
    maxTokens: 16384
    models:
      - id: deepseek-v4-flash-0731
        contextWindow: 131072
        maxTokens: 16384
```

Enter any API key on the DeepSeek page of the app, or the app hides the route. Match `contextWindow` to the `--context` flag of `macinfer serve`. Web search does not work locally.

## Pi (tested)

1. Install Pi with `brew install pi-coding-agent` or `npm install -g @earendil-works/pi-coding-agent`.
2. Add this provider to `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "macinfer": {
      "baseUrl": "http://127.0.0.1:8740",
      "api": "anthropic-messages",
      "apiKey": "macinfer",
      "models": [
        {
          "id": "inkling-2-mini",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 65536,
          "maxTokens": 16384,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    }
  }
}
```

3. Start Pi with `pi --model macinfer/inkling-2-mini`, or pick the model with `/model`.

Keep `apiKey` set, or Pi hides the model. If a script runs `pi -p`, pass `< /dev/null` so Pi does not wait for input.

## OpenCode (tested)

1. Install OpenCode with `npm install -g opencode-ai`.
2. Add this provider to `opencode.json` in your project:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "macinfer": {
      "npm": "@ai-sdk/anthropic",
      "name": "MacInfer",
      "options": { "baseURL": "http://127.0.0.1:8740/v1", "apiKey": "macinfer" },
      "models": {
        "inkling-2-mini": { "name": "Inkling 2 Mini", "limit": { "context": 65536, "output": 16384 } }
      }
    }
  },
  "model": "macinfer/inkling-2-mini"
}
```

Keep the `limit` values so OpenCode knows the context size. If a newer OpenCode release refuses this schema, use its `providers` schema with `"package": "@opencode/ai/providers/anthropic-compatible"`.

## fx (tested)

1. Add this provider to `~/.fx/settings.json`:

```json
{
  "provider": "macinfer",
  "providers": {
    "macinfer": {
      "protocol": "openai-chat-completions",
      "base_url": "http://127.0.0.1:8740/v1",
      "auth": { "type": "none" },
      "tool_choice_mode": "send",
      "fetch_models": true,
      "model_defaults": {
        "context_window": 65536,
        "max_output_tokens": 16384,
        "supports_tool_use": true,
        "supports_vision": false
      }
    }
  },
  "models": { "macinfer": "inkling-2-mini" }
}
```

2. Start fx with `fx`, or select the provider with `fx provider macinfer`.

Keep `tool_choice_mode` at `"send"` so the auto-mode safety reviewer gets a forced tool call ([ADR-089](adr/ADR-089-serve-openai-chat-completions.md#amended-on-2026-12-13-tool_choice-required-with-one-tool)). Keep `context_window` equal to the server context. If you pass `--api-key-file` to `macinfer serve`, set `auth` to `{ "type": "bearer", "env": "MACINFER_API_KEY" }`. `"openai-responses"` and `"anthropic-messages"` work with the same `base_url`.

## Kilo Code

Copy the OpenCode configuration into `~/.config/kilo/kilo.json` or `./kilo.json`. Change `$schema` to `https://app.kilo.ai/config.json` and keep the `limit` values.

## Zed

Add this provider to your Zed `settings.json`:

```json
{
  "language_models": {
    "anthropic_compatible": {
      "MacInfer": {
        "api_url": "http://127.0.0.1:8740",
        "available_models": [
          {
            "name": "inkling-2-mini",
            "display_name": "Inkling 2 Mini",
            "max_tokens": 65536,
            "max_output_tokens": 16384,
            "capabilities": { "tools": true, "images": false, "prompt_caching": false }
          }
        ]
      }
    }
  }
}
```

Zed reads the key from `MACINFER_API_KEY` or its settings page. This setup has no end-to-end test yet.

## Agents that cannot use MacInfer yet

- Cursor sends requests through its own cloud servers, so it cannot reach a local server.
- Cline and Roo Code accept a custom Anthropic base URL, but their model list allows Claude model ids only.
