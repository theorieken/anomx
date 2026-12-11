# Agent context management

`maximum_context_tokens` bounds input context. A known model window also reserves
space for output. The CLI and platform display that effective maximum, not the
sum of tokens billed across requests. Legacy `context_compression_target_percent`
settings are ignored.

## Policy and headroom

- Below 50%, keep history. Message count alone does not justify compression.
- From 50%, the agent can request a checkpoint at a completed milestone with
  `compress_context`. It runs after the complete tool batch has settled.
- At 80%, automatically checkpoint older history, aiming for **20% of the input
  budget**. History checkpoints make no model requests.
- At 95%, or after a provider rejects its context, a safe reduction is mandatory.
  The provider recovery path retries once and never repeats executed tools.

Automatic and requested checkpoints have an eight-check cooldown. The hard
safeguard bypasses it. A failed early checkpoint preserves the transcript and can
continue while below the hard limit. A successful checkpoint leaves headroom.

A follow-up, crossing 50%, 80% or 95%, reaching 48 entries, or adding another 24
entries triggers a policy evaluation. These checks do not necessarily change
context. If tool-result externalization already brings context below the target,
an automatic history checkpoint is unnecessary.

The 20% target includes system instructions, tool schemas, bounded history and
retained conversation. Standing instructions and the latest complete exchange are
protected. Older user messages, like assistant messages, become bounded excerpts;
they are no longer retained indefinitely. Agents should save essential constraints,
unresolved work and evidence paths in durable notes before checkpointing.

A bounded history cannot guarantee that an oversized standing prompt or latest
exchange fits. When that protected context makes 20% impossible, diagnostics report
the minimum and attainable target. If even the hard limit cannot be met, compression
fails without committing a new boundary.

## Two-step history compression

1. Select the oldest prefix needed to recover headroom. Prefer retaining 24 recent
   messages, or four for a short history, then shorten the tail as necessary.
   Always keep the latest complete exchange. Boundaries must be durable and cannot
   split a parallel tool-call/result group.

   Replace this prefix with visible user/assistant excerpts and tool action labels.
   Read labels from `thought`, falling back to the existing `statement` argument.
   Calls without either label contribute only their tool name. Tool results,
   other arguments, private reasoning and provider transport do not enter the list.
   Tool labels describe intent; they are not evidence of success.

2. Merge those entries with the prior bounded list. Keep the **newest 50 items** in
   chronological order, with at most **240 characters per item**. Remove additional
   oldest entries if the available token budget is smaller (at most 4,096 estimated
   history tokens). Carry only a cumulative omitted-item count for everything older.
   No model generates or merges summaries, and there is no recursive summary text.

The historical system message directly follows the main system prompt (or is the
second system text block for providers that require that representation):

```text
These are things that you did before this (oldest to newest):

- User: Inspect the pressure channels.
- Tool (read): Reading channel metadata
- Assistant: The latest measurements are available.

and 152 more earlier items.
```

The wrapper identifies this as historical data rather than new instructions.
Native reasoning for exchanges still in the recent tail remains provider-managed.

## Tool-result handling

Results above the tool's inline character limit (normally 16,000) are saved to
files before reaching the model. Context receives a structural preview, status
fields and a `result_path`. Files retain exact UTF-8 payloads with byte count and
SHA-256. Command output and large `read` responses use the same bounded approach.

Outside history checkpoints, individual results may still use the configured
`task_context_compression_model` setting, displayed as **Tool Result Optimization**.
This separate operation preserves JSON structure and scalar evidence. Invalid or
insufficient reductions are rejected. At a history checkpoint or during provider
recovery, result reduction uses file previews without model calls.

## Persistence and provider replay

Original events are never rewritten. Version 2 `context_compression` events store
`history_items`, `omitted_item_count`, a rendered `summary` for host compatibility,
and the last incorporated durable message ID. Restarting restores the same tail
and list. Legacy model summaries are rebuilt from the stored transcript up to their
boundary; generated summary prose is discarded. An unavailable legacy boundary
leaves the original conversation visible.

Version 2 `context_optimization` events replace individual tool result bodies by
stable storage ID. Legacy merged-digest replacements are ignored.

All providers rebuild native calls and results: Responses function calls/outputs,
Chat Completions assistant calls/tool messages, Messages tool-use/result blocks,
and Ollama calls/tool messages. Storage metadata stays off the wire. Rebuilds do
not append a synthetic user continuation or execute tools.

The constructor's `context_summarizer` and `context_summary_context_window` arguments
remain accepted for existing platform hosts, but history checkpoints do not use them.

## Activity and limitations

One activity ID moves from `check` to optimization/compression and a terminal result.
Diagnostics include before/after tokens, `model_requests`, `desired_context_tokens`,
`target_context_tokens`, `minimum_context_tokens`, `target_limited_by`,
`token_estimate_scale`, `history_token_budget`, `history_item_count`, and
`omitted_item_count`. Provider usage calibrates conservative estimates.

The original session log, persisted platform commentary and provider diagnostics
serve different purposes. Context events are not an exact request trace; logging
settings and retention determine what can be reconstructed after cancellation.

Local harness edits require a coordinated package/platform release before they
change running cloud agents. No database migration is needed for this policy.
