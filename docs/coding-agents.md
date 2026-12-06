# Use MacInfer with coding agents

`macinfer serve` speaks the Anthropic Messages API and the OpenAI Chat Completions and Responses APIs on `http://127.0.0.1:8740`. A coding agent is an app that edits code and runs tools with a language model. If an agent accepts a custom base URL for one of these APIs and a custom model id, it can use MacInfer. This page gives the setup for each agent that we know of.

Five agents have end-to-end tests with MacInfer: Claude Code, Codex, DeepSeek Harness, Pi and OpenCode. The setups for Kilo Code and Zed come from the documentation and source code of each agent, as of 2026-12-04. If you test one, report the result in [issue #12](https://github.com/macinfer/macinfer/issues/12).

## Start the server

1. Get a model with `macinfer pull inkling-2-mini`. Inkling-2-Mini is the practical model for agents on a 24 GB Mac (25 tokens/s). Qwen 4 (`macinfer pull qwen4-35b-a3b-fp8`) also works for agents, with the Anthropic API and the Chat Completions API. DeepSeek-V4-Flash works too, but its first answer on a long agent prompt takes minutes.
2. Start the server:

```bash
macinfer serve ~/.macinfer/models/inkling-2-mini
```

The model id is the name of the model folder, for example `inkling-2-mini`, `qwen4-35b-a3b-fp8` or `deepseek-v4-flash-0731`. Without `--api-key-file`, the server accepts any API key, so the examples below use the key `macinfer`. The server keeps 65,536 tokens of context for Inkling-2-Mini and Qwen 4 by default. Change it with `--context`.

An answer stops at the output limit that the agent sends with each request, or at the end of the context. A thinking model writes its reasoning first, and the reasoning counts toward that limit. If answers stop in the middle, raise the output limit in the configuration of the agent.

Agents that speak the OpenAI Chat Completions API or the OpenAI Responses API can use the server too: give them the base URL `http://127.0.0.1:8740/v1` ([ADR-089](adr/ADR-089-serve-openai-chat-completions.md), [ADR-090](adr/ADR-090-serve-openai-responses.md)). Codex uses the Responses API. The other setups below use the Anthropic API. The Qwen 4 server does not answer the Responses API yet, so Codex cannot use Qwen 4.

## The base URL: with or without /v1

The server answers at `http://127.0.0.1:8740/v1/messages` and `http://127.0.0.1:8740/v1/responses`. Agents differ in what they add to the base URL:

| Agent | Base URL to enter |
| --- | --- |
| Claude Code, Pi, Zed | `http://127.0.0.1:8740` |
| OpenCode, Kilo Code, Codex | `http://127.0.0.1:8740/v1` |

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

## Codex (tested)

Codex uses the OpenAI Responses API ([ADR-090](adr/ADR-090-serve-openai-responses.md)). Install it with `npm install -g @openai/codex`. Add a provider to `~/.codex/config.toml`:

```toml
model = "inkling-2-mini"
model_provider = "macinfer"
model_context_window = 65536

[model_providers.macinfer]
name = "MacInfer"
base_url = "http://127.0.0.1:8740/v1"
env_key = "MACINFER_API_KEY"
```

Then start Codex with the key in the variable that `env_key` names. Without `--api-key-file`, any key works:

```bash
export MACINFER_API_KEY=macinfer
codex
```

Keep `model_context_window` at the context of the server. Codex does not know the model, so it prints `Model metadata for inkling-2-mini not found` once. You can ignore it. Do not set `wire_api = "chat"`: Codex refuses to start with it. Codex offers its web search in every request, but the model does not see that tool, because the server cannot search the web. Codex sends no effort unless you set `model_reasoning_effort`, so Inkling-2-Mini thinks at `high`. The models read text only: an image that a tool such as `view_image` returns reaches the model as a short note. Do not set `capabilities.remote_compaction` for this provider. Codex then compacts a long session with a normal turn.

Test on an M5 Pro with 24 GB, with Codex 0.174.0 and Inkling-2-Mini: Codex sends about 11,000 tokens of instructions and tool definitions. The first answer of a new session took 17 s. A task that read, fixed and ran a Python file took 31.7 s in three turns. The second and third turns reused all but 95 and 48 tokens of the prompt.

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

The app hides the route until it has an API key. Enter any key on its DeepSeek page, or the key in your `--api-key-file`. Start the server with the DeepSeek model and `--context 131072`, or lower `contextWindow` to the context of the server. The web search of DeepSeek Harness sends its requests to the servers of DeepSeek, so it does not work with a local model.

## Pi (tested)

Install Pi with `brew install pi-coding-agent`, or with `npm install -g @earendil-works/pi-coding-agent`. The older package `@mariozechner/pi-coding-agent` is deprecated. Add a provider to `~/.pi/agent/models.json`. This example lists Inkling-2-Mini and Qwen 4. Keep only the models that you pulled:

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
        },
        {
          "id": "qwen4-35b-a3b-fp8",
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

Pick the model with `/model` in Pi, or start Pi with `--model macinfer/inkling-2-mini`. Pi needs an `apiKey`, or it hides the model. If a script runs `pi -p`, close its input with `< /dev/null`. Otherwise Pi waits for more input and does not send the request.

Tests on an M5 Pro with 24 GB, with Pi 1.8.0:

| Model | One-word answer | Task: read, fix and run a Python file |
| --- | --- | --- |
| Inkling-2-Mini | 6.1 s | 21.5 s |
| Qwen 4 | 5.9 s | 22 s |

With Qwen 4, a long question at thinking level high got its full answer (1,029 output tokens) in 52 s.

## OpenCode (tested)

Install OpenCode with `npm install -g opencode-ai`. Add a provider to `opencode.json` in your project:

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

Keep the `limit` values. Without them, OpenCode guesses the context size of a model that it does not know. OpenCode 1.19.6 accepts the form above. Newer OpenCode releases also document a `providers` schema with `"package": "@opencode/ai/providers/anthropic-compatible"`. If your release refuses the form above, use that schema.

Test on an M5 Pro with 24 GB, with OpenCode 1.19.6 and Inkling-2-Mini: OpenCode sends about 20,700 tokens of system prompt and tool definitions. The first answer took 43 s. A later session reused 20,480 of those tokens and answered in 18 s. A task that read, fixed and ran a Python file took 49 s.

## Kilo Code

Kilo Code uses the OpenCode configuration format. Put the OpenCode provider above in `~/.config/kilo/kilo.json` or `./kilo.json`, and change `$schema` to `https://app.kilo.ai/config.json`. Keep the `limit` values. Without them, Kilo Code turns off its automatic context management.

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

Zed reads the key from the `MACINFER_API_KEY` variable or from its settings page. This setup has no end-to-end test with MacInfer yet.

## Agents that cannot use MacInfer yet

- Cursor sends every request through its own servers, so it cannot reach a server on your Mac.
- Cline and Roo Code accept a custom Anthropic base URL, but their model list holds only Claude model ids.
