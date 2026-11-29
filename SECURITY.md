# Security Policy

## Scope

MacInfer runs locally on Apple silicon Macs. The main security-sensitive surfaces are the local HTTP server (`macinfer serve`) and the safetensors and JSON parsers for checkpoints and requests. They also include the chat-template and tool-call parsers in the tokenizer.

By design, `macinfer serve` listens only on `127.0.0.1` and supports an optional API key through `--api-key-file`. It rejects requests with a browser `Origin` header and rejects non-localhost `Host` headers to stop DNS rebinding. Do not expose `macinfer serve` directly to an untrusted network without a reverse proxy that authenticates clients. Untrusted traffic can otherwise send prompts to your local server.

## Reporting a vulnerability

Do not open a public GitHub issue for a security vulnerability. Public reports expose users before a fix exists.

1. Use GitHub Security Advisories ("Report a vulnerability" in the repository Security tab) to send a private report.
2. Include the affected component, the steps or input to reproduce the issue, and the impact. Also include your `macinfer device` and macOS versions when relevant.
3. Wait for acknowledgement and a coordinated fix before you publish details.

We acknowledge private reports within 7 days. We give a status update or fix plan as soon as we reproduce the issue.
