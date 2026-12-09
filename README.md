# agent-hints (Dify plugin)

OpenAI-compatible model provider for [Dify](https://dify.ai/) that attaches
**agentic inference hints** to every model request, enabling hint-aware
inference gateways to do priority routing, KV-cache affinity and capacity
planning.

## The contract: X-Agent-Hint (full schema)

Every request carries an `X-Agent-Hint` HTTP header — the AgentHint object
serialized as UTF-8 JSON and encoded as base64url — with the agreed
**ordinary-request** profile:

```jsonc
{
  "session": {                             // required
    "session_id": "…",                     // stable within one context
    "parent_session_id": "… | null",       // null on root sessions
    "derivation": { "relation": "fork|spawn|handoff", "join": "sync|async" },
    "agent_type": "…",                     // role / step identity
    "call_index": 1,                       // per-session call ordinal
    "epoch": 0,                            // context version
    "state": "start|append"                // ordinary requests only
  },
  "priority":         { "level": 3, "reason": "user_waiting" },
  "priority_control": { "priority": { "level": 3, "reason": "user_waiting" } },  // required
  "strict_priority":  { "level": 1, "reason": "…" },   // control plane only
  "cache_control": {                       // when qualified, single object
    "type": "ephemeral", "ttl_s": 240, "msg_offset": 1,
    "range": { "end": 1, "unit": "message" }             // msg_offset == range.end
  },
  "prediction": {
    "latency_ms": 0, "remaining_calls": 0, "output_tokens": 0,
    "interval_ms": 0, "remaining_time_ms": 0, "expected_resume_s": 0,
    "next_action": { "state": "pause",
                     "tools": [{ "name": "web_search", "expected_duration_s": 8 }],
                     "prob": 0.85 }
  }
}
```

`session` and `priority_control` are required on every main-line request;
`cache_control` is present only when a retention declaration qualifies. The
rest is derived from whatever the sources actually know (nothing is
fabricated). `session.state` is `start` (a known root first call) or `append`
(everything else); a committed context rewrite is signalled by `epoch + 1`
and a one-round cache suppression.

**Lifecycle verbs are not inlined.** `pause` / `resume` / `stop` / `compact`
and the `context_management` block belong on separate *manage* requests
(protocol §1.2/§5.3). This model provider has no lifecycle trigger, so it
implements the L1 profile: ordinary requests only, with manage-level behaviour
left to a harness that owns the session (protocol §12.4).

Field-by-field reference and data-source matrix:
**[docs/SCHEMA.md](docs/SCHEMA.md)**. Detailed lifecycle events (`running /
tool / pause / suspend / finalize`, with `tool` folded to `pause` on the wire)
are reported on a separate status-event channel, not inside model requests.

## The compatibility projection: nvext.agent_hints (NVIDIA Dynamo)

When `emit_nvext=true` is explicitly enabled (off by default, so the model
request body stays hint-free), the body includes only `priority` in
`nvext.agent_hints`, matching the
[NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) v1.5.1 request contract:

```json
{ "nvext": { "agent_hints": { "priority": 3 } } }
```

The merged `priority.level` is folded into the two-value domain `{1, 3}` and
then sent unchanged: higher values have higher priority. There is no inversion
or negation. The default posture is `3` / `user_waiting`; batch pools override
it with `1` / `background` via credential `hints_json`.

Dynamo v1.5.1 rejects unknown `AgentHints` fields. This plugin sends no
`prefix_id`, `iat`, `osl` or `latency_sensitivity` in `nvext.agent_hints`,
even when prediction metadata is configured. The prefix hash still identifies
hint service queries and supplies the fallback `session.session_id` in the
`X-Agent-Hint` header. Prediction metadata remains available in that header.

Version note: the former `100 - level` inversion matched Dynamo v1.0.x client
semantics. Since Dynamo v1.1.0 the unified contract is "higher value = higher
priority", and clients must not negate the value (`nvext.agent_hints.priority`
is forwarded with backend-specific polarity normalized inside Dynamo).

## Data sources (low → high precedence)

1. **Auto defaults (plugin-native)** — identity + a trigger-derived
   `priority`: a user turn is `3/user_waiting`; a tool-result / assistant
   continuation is `1/critical_path` (self-driven); `run_mode=batch` reports
   `1/background`. No external tooling is required for this baseline.
2. **Credential `hints_json`** — a static partial AgentHint JSON.
3. **Node completion params** — `priority / osl / iat` tunable per LLM node
   in the Dify workflow UI. `osl` and `iat` affect only the header.
4. **Hint service** (optional) — per-request dynamic enrichment; see below.

The emitted `priority.level` is folded into the **two-value domain {1, 3}**
(v2 contract: `3` = user-intervened / admission-exempt, `1` = everything
else; v1 legacy `{2, 4}` and out-of-domain values narrow without changing
admission outcomes — see [docs/SCHEMA.md](docs/SCHEMA.md)). The folded level
is what the header and the nvext `priority` carry.

A fresh install is fully functional from tiers 1–3 (priority and header
metadata); the optional hint service enriches the remaining fields
(`call_index`, `next_action`, measured statistics, derivation) without any
plugin change. Outages degrade silently to a plain request.

## Quick start

1. Install the plugin from the [Dify Marketplace][marketplace], from **Plugins →
   GitHub** with this repo, or from the `.difypkg` release asset.
2. Add a model from the **Agent Hints** provider: set the OpenAI-compatible
   `endpoint_url` (e.g. a Dynamo frontend) and optionally an `api_key`. Dify's
   model-provider walkthrough: [Cloud][dify-docs-cloud] · [self-hosted][dify-docs-self].
3. Bind the model in any workflow LLM node and tune priority and generation
   parameters in the node's parameter panel.

`temperature`, `max_tokens` and `top_p` are optional generation parameters.
Supplied values go into the OpenAI-compatible request body; absent or `null`
values are omitted. The plugin does not insert UI defaults for absent parameters.

| Parameter | Range | UI default |
|---|---|---|
| `temperature` | 0–2 | 1.0 |
| `max_tokens` | 1–configured context size | 512, capped by context size |
| `top_p` | 0–1 | 1.0 |

[marketplace]: https://marketplace.dify.ai/plugin/tree-zby/agent-hints?utm_source=github&utm_medium=referral&utm_campaign=model_provider_docs_partner_2026q4&utm_content=tree_zby_agent_hints_intro_v1_marketplace
[dify-docs-cloud]: https://docs.dify.ai/en/cloud/use-dify/workspace/model-providers?utm_source=github&utm_medium=referral&utm_campaign=model_provider_docs_partner_2026q4&utm_content=tree_zby_agent_hints_intro_v1_dify
[dify-docs-self]: https://docs.dify.ai/en/self-host/use-dify/workspace/model-providers?utm_source=github&utm_medium=referral&utm_campaign=model_provider_docs_partner_2026q4&utm_content=tree_zby_agent_hints_intro_v1_dify

## Dify integration (companion, optional)

Dify's model plugin only sees the request; it cannot see the workflow run id,
node lifecycle or human approvals. The companion under
[`integrations/dify/`](integrations/dify/) supplies those run-scoped facts
without touching the harness: app-DSL -> content-prefix mapping, run bindings
(`POST /v1/bindings`), the one-shot approval `resume` pre-bind, the 4-value
SSE status mapping, and a minimal workflow driver for tests/evaluations.

It is **not** part of the `.difypkg` (`.difyignore` excludes `integrations/`,
`tests/` and `server/`). Requires the optional `pyyaml` for DSL parsing.

## Optional hint service

`GET {base}/v1/hints?prefix_id={hash}&user={user}&model={model}` → `200 OK`
with any partial AgentHint JSON (unknown fields ignored, highest merge
precedence). A **zero-dependency reference implementation** ships in this
repository under [`server/`](server/):

```bash
python -m hint_service --port 9200            # in-memory store
python -m hint_service --port 9200 --store hints.json  # JSON file store
```

Producers: your scheduling layer, CI pipelines, or compile-time tooling that
registers per-node metadata keyed by the same prefix hash the plugin derives.
Unreachable or malformed responses count as "no hints this time".

## Auxiliary requests (no hint)

Auxiliary model calls (compaction summaries, session titles) must not carry any
hint. Pass the node parameter `purpose=summary|compaction|title`; the plugin
then emits neither `X-Agent-Hint` nor `nvext.agent_hints` for that call. The
host must set the purpose (Dify workflow completion params or an evaluation
driver); the plugin cannot infer it from the prompt.

## Output switches & privacy

| Credential | Default | Effect |
|---|---|---|
| `emit_nvext` | false | Adds `nvext.agent_hints` with only `priority` when explicitly enabled (Dynamo compatibility); false/omitted keeps the request body hint-free. |
| `emit_header` | true | Adds the `X-Agent-Hint` header. |
| `run_mode` | interactive | `batch` makes the plugin-native priority baseline `1/background` (non-waiting deployments). |
| `cache_pin` | true | Emits the derived `cache_control` declaration unless hints provide one. |
| `cache_pin_ttl_s` | *(empty)* | Arms the auto pin with an explicit `ttl_s` (e.g. `600`) so TTL-bounded retention consumers — such as the Motor KV Hint bridge — can map the declaration; empty keeps the permanent pin. Invalid values degrade to the permanent pin. |

See [PRIVACY.md](PRIVACY.md). The plugin is stateless: it contacts only the
configured inference endpoint and (optionally) the configured hint service,
sending scheduling metadata (content hashes, integer estimates) — never
prompt content to the hint service.

## Development

```bash
python -m pytest -q -p no:cacheprovider
```

Tests cover the schema golden vector, pipeline, hint service and serialized
requests captured through the Dify model invocation path with a mock HTTP
transport. To print the priority table and a full captured request body:

```bash
python -m tests.test_request_contract
```

Field naming and wire encoding are pinned by a cross-language golden vector;
see [docs/SCHEMA.md](docs/SCHEMA.md) for the schema contract.
