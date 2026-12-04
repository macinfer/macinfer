# Use MacInfer with coding agents

`macinfer serve` speaks the Anthropic Messages API on `http://127.0.0.1:8740`. A coding agent is an app that edits code and runs tools with a language model. If an agent accepts a custom Anthropic base URL and a custom model id, it can use MacInfer. This page gives the setup for each agent that we know of.

Two agents have end-to-end tests with MacInfer: Claude Code and DeepSeek Harness. The other setups come from the documentation and source code of each agent, as of 2026-12-04. If you test one, report the result in [issue #12](https://github.com/macinfer/macinfer/issues/12).

## Start the server

1. Get a model with `macinfer pull inkling-2-mini`. Inkling-2-Mini is the practical model for agents on a 24 GB Mac (25 tokens/s). DeepSeek-V4-Flash works too, but its first answer on a long agent prompt takes minutes.
2. Start the server:

```bash
macinfer serve ~/.macinfer/models/inkling-2-mini
```

The model id is the name of the model folder, for example `inkling-2-mini` or `deepseek-v4-flash-0731`. Without `--api-key-file`, the server accepts any API key, so the examples below use the key `macinfer`. The server keeps 65,536 tokens of context for Inkling-2-Mini by default. Change it with `--context`.

The server has no OpenAI Chat Completions route yet. Agents that speak only the OpenAI API cannot use it.

## The base URL: with or without /v1

The server answers at `http://127.0.0.1:8740/v1/messages`. Agents differ in what they add to the base URL:

| Agent | Base URL to enter |
| --- | --- |
| Claude Code, Pi, Crush, Goose, Zed, Aider | `http://127.0.0.1:8740` |
| OpenCode, Kilo Code, Continue | `http://127.0.0.1:8740/v1` |

If the agent reports HTTP 404, try the other form.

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

The three `ANTHROPIC_DEFAULT_*` variables stop Claude Code from asking for Claude models in the background. Claude Code sends about 13,000 tokens of system prompt. On an M5 Pro with 24 GB, the first answer of a new session takes about 25 s. Later conversations reuse that prompt and start in 7 to 10 s ([ADR-083](adr/ADR-083-serve-system-role-messages.md), [ADR-084](adr/ADR-084-serve-tool-references.md), [ADR-085](adr/ADR-085-serve-billing-block.md)). Claude Code prints `[claude-code:unrecognized_model]` once. You can ignore it.

## DeepSeek Harness desktop app (tested)

DeepSeek Harness reads its configuration overrides from `~/Library/Application Support/dsh-desktop/harness/profiles/desktop/cordis.patch.yml`. Add this entry. The app reloads the file when it changes:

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

The app hides the route until it has an API key. Enter any key on its DeepSeek page, or the key in your `--api-key-file`. Start the server with the DeepSeek model and `--context 131072`, or lower `contextWindow` to the context of the server. The web search of DeepSeek Harness calls DeepSeek's own servers and does not work with a local model.

## Pi

Add a provider to `~/.pi/agent/models.json`:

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

Pick the model with `/model` in Pi. Pi needs an `apiKey`, or it hides the model.

## OpenCode

Add a provider to `opencode.json` in your project:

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

Keep the `limit` values. Without them, OpenCode guesses the context size of a model that it does not know. Newer OpenCode releases also document a `providers` schema with `"package": "@opencode/ai/providers/anthropic-compatible"`. If your release refuses the form above, use that schema.

## Kilo Code

Kilo Code uses the OpenCode configuration format. Put the OpenCode provider above in `~/.config/kilo/kilo.json` or `./kilo.json`, and change `$schema` to `https://app.kilo.ai/config.json`. Keep the `limit` values. Without them, Kilo Code turns off its automatic context management.

## Crush

Add a provider to `~/.config/crush/crush.json`:

```json
{
  "providers": {
    "macinfer": {
      "type": "anthropic",
      "base_url": "http://127.0.0.1:8740",
      "api_key": "macinfer",
      "models": [
        { "id": "inkling-2-mini", "name": "Inkling 2 Mini", "context_window": 65536, "default_max_tokens": 16384 }
      ]
    }
  }
}
```

Do not add `/v1` here, although the Crush documentation shows it for Anthropic. Crush sends custom providers through the Anthropic Go SDK, which adds `/v1/messages` itself.

## Goose

Set these variables, then start `goose session`:

```bash
export GOOSE_PROVIDER=anthropic
export GOOSE_MODEL=inkling-2-mini
export ANTHROPIC_HOST=http://127.0.0.1:8740
export ANTHROPIC_API_KEY=macinfer
```

## Zed

Add a provider to the Zed `settings.json`:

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

Zed reads the key from the `MACINFER_API_KEY` variable or from its settings page.

## Continue

Add a model to `~/.continue/config.yaml`:

```yaml
models:
  - name: Inkling 2 Mini
    provider: anthropic
    model: inkling-2-mini
    apiBase: http://127.0.0.1:8740/v1/
    apiKey: macinfer
```

## Aider

```bash
export ANTHROPIC_API_BASE=http://127.0.0.1:8740
export ANTHROPIC_API_KEY=macinfer
aider --model anthropic/inkling-2-mini
```

To stop the warning about an unknown context size, put this in `.aider.model.metadata.json`:

```json
{
  "anthropic/inkling-2-mini": {
    "max_input_tokens": 65536,
    "max_output_tokens": 16384,
    "litellm_provider": "anthropic",
    "mode": "chat"
  }
}
```

## Agents that cannot use MacInfer yet

- Cursor sends every request through its own servers, so it cannot reach a server on your Mac.
- Cline and Roo Code accept a custom Anthropic base URL, but their model list holds only Claude model ids.
- Agents that speak only the OpenAI Chat Completions API need a route that `macinfer serve` does not have yet.
