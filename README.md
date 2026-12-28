# @shamah/opencode-agentrouter

OpenCode adaptation of [madgagarin/pi-agentrouter](https://github.com/madgagarin/pi-agentrouter).

See original [README](https://github.com/madgagarin/pi-agentrouter/README.md). This README documents only installation and differences introduced by the adaptation.

## How to Install

### NPM Package

Add `@shamah/opencode-agentrouter` to your plugin list in `~/.config/opencode/opencode.json`:

```json
{
  "plugins": ["@shamah/opencode-agentrouter"]
}
```

### Local Checkout

From this checkout:

```sh
npm install
npm run build
```

Use the checkout's absolute path in your OpenCode configuration:

```json
{
  "plugins": ["/absolute/path/to/opencode-agentrouter"]
}
```

### Authenticate

Use `/connect` → **AgentRouter**. All models are registered under the unified `agentrouter` provider with per-model protocol routing (`/v1/responses`, `/v1/chat/completions`, `/v1/messages`, and native Gemini `/v1beta` via `@ai-sdk/google`). The upstream environment variables `AGENTROUTER_API_KEY`, `AGENT_ROUTER_API_KEY`, `AGENTROUTER_BASE_URL`, and `AGENTROUTER_GROUP` also work.

Select a model in `/models`. The plugin fetches AgentRouter's `/api/pricing` catalog at startup and, when an API key is configured, narrows it to the models enabled for your account/token via `/v1/models` (falling back to public gateway groups when unauthenticated or when `/v1/models` is unavailable). You can also pin a specific gateway group (e.g. `default`, `core`, `core1`, `svip`, `neon`) or `all` with `/agentrouter_group`. If the gateway is unreachable, it uses the last cached catalog (and cached token models) or built-in defaults (`gpt-6.2-sol`, `gpt-6.2-astra`, `gemini-4-carbon`, `gemini-4-neon`) if no cache exists. Run `/agentrouter_sync` to refresh the picker without restarting OpenCode.

## Commands

Each OpenCode action has its own slash command:

| Command | Description |
|---|---|
| `/agentrouter_status` | Show status, gateway endpoint, fallback model, monthly spend, pacing, and retries. |
| `/agentrouter_pricing` | Show model pricing, account groups, and protocols; refresh the catalog and reload models. |
| `/agentrouter_sync` | Refresh the model catalog and reload models. |
| `/agentrouter_check` | Check model availability and monthly spend (or invalid token status). Makes real API requests and consumes tokens. |
| `/agentrouter_group [group\|auto\|all]` | Show or set the account group filter (`auto` uses `/v1/models` for your API key, `all` shows all public groups, or pin a specific group like `default`, `core`, `core1`, `svip`, `neon`). |
| `/agentrouter_mirror [default\|ps\|<url>]` | Toggle between `https://agentrouter.org` and `https://ps.air-outer.com`, or set a custom gateway URL and reload models. |
| `/agentrouter_fallback [model\|auto]` | Show or set the preferred fallback model (or reset to `auto`). |
| `/agentrouter_pacing` | Show the current minimum request interval. |
| `/agentrouter_pacing <ms>` | Set the minimum request interval in milliseconds. Applies to new requests. |
| `/agentrouter_key <key>` | Save an API key and reload credentials. |

The standalone CLI keeps its existing action syntax, e.g. `opencode-agentrouter status` or `opencode-agentrouter pacing <ms>`. Use `opencode-agentrouter --help` for usage. CLI configuration changes require restarting OpenCode.

## Configuration location

Pi paths are replaced by OpenCode/XDG paths:

| File | Default location |
|---|---|
| Plugin configuration | `~/.config/opencode/agentrouter.json` |
| Pricing cache | `~/.local/state/opencode/agentrouter/.agentrouter-models-cache.json` |
| Token model cache | `~/.local/state/opencode/agentrouter/.agentrouter-token-models-cache.json` |
| Shared pacing timestamp | `~/.local/state/opencode/agentrouter/.agentrouter-pacing` |
| Redacted retry diagnostics | `~/.local/state/opencode/agentrouter/.agentrouter-debug.log` |

`XDG_CONFIG_HOME` and `XDG_STATE_HOME` are respected. Configuration writes use owner-only permissions, not encryption.

## Transport behavior

- Requests are paced by `minIntervalMs` and retried on gateway failures: rate limits, WAF blocks, cluster/decryption errors, transient token-cache 401s, and temporary 5xx errors. `503` responses with `no available channel` / `无可用渠道` fail fast instead of retrying.
- AgentRouter rejects unrecognized clients. Outgoing requests send an `opencode/...` `User-Agent`; an `unauthorized client` 401 is reported, not retried.
- A stream that fails mid-response without an error payload is patched with an `upstream_cluster_crash` error. For the known crash signatures, the plugin retries after 30 seconds, up to 3 attempts; after that OpenCode's own retry decision applies.
- Chat Completions streams request usage (`stream_options.include_usage`); without it the gateway drops the final chunk that carries `finish_reason`.
- A `200` stream that ends without any output is treated as a temporary gateway failure and retried.
- Monthly spend is reported in USD; the gateway's quota units are converted at 500,000 units per dollar.

In addition to upstream's `apiKey`, `minIntervalMs`, `baseURL` (or `baseUrl`), and `fallbackModel`, this adaptation accepts:

- `baseURL`: gateway root without `/v1` or `/v1beta`; defaults to `https://agentrouter.org` (mirror: `https://ps.air-outer.com`).
- `group`: optional account group filter (`auto`, `all`, or a gateway group name such as `default`, `core`, `core1`, `svip`, `neon`); can also be set via `AGENTROUTER_GROUP`.
- `maxRetries`: transport retry count; defaults to upstream's ten retries. Set `0` to disable plugin retries. OpenCode may also apply its own retry policy.


MIT attribution is preserved in [LICENSE](LICENSE) and [NOTICE](NOTICE).
