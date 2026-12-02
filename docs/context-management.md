# Agent context management

`maximum_context_tokens` bounds input context. A known model window also reserves
space for output. The CLI and platform display that effective maximum, not the
sum of tokens billed across requests. Legacy `context_compression_target_percent`
settings are ignored.

## Policy and headroom

- Below 50%, keep useful history. Message count alone does not justify summarizing.
- From 50%, the agent can request a checkpoint at a completed milestone with
  `compress_context`. It runs after the complete tool batch has settled.
- At 80%, automatically checkpoint older history, aiming for **20% of the input
  budget**. Do not spend a series of model calls shaving individual old results
  immediately before summarizing that same history.
- At 95%, or after a provider rejects its context, a safe reduction is mandatory.
  The provider recovery path retries once and never repeats executed tools.

Automatic and requested checkpoints have an eight-check cooldown. The hard
safeguard bypasses it. A failed early checkpoint preserves the transcript and can
continue while below the hard limit; it does not start another summary on every
iteration. A successful checkpoint leaves substantial room for new work.

A follow-up, crossing 50%, 80% or 95%, reaching 48 entries, or adding another 24
entries triggers a policy evaluation. These checks do not necessarily call a
model or change context. After cheap reductions already bring a request below
the target, an automatic summary is unnecessary.

The 20% target includes system instructions, tool schemas, working memory and
retained conversation. User instructions and the latest complete exchange are
protected. Exact duplicate user payloads can be deduplicated, but distinct user
instructions and attachments are not silently discarded. When protected context
alone makes 20% impossible, the runtime reports the minimum and attainable target
explicitly. It still enforces the hard limit and requires the generated summary
to fit its budget. Small context windows or unusually large standing instructions
can therefore finish above 20%; that is a reported constraint, not hidden success.

Diagnostics include `desired_context_tokens`, `target_context_tokens`,
`minimum_context_tokens`, `target_limited_by`, and `token_estimate_scale`.
Provider usage calibrates conservative estimates; input/output usage and pending
results inform the next request's projected size.

## Two reduction levels

1. **Tool-result reduction** saves results above the tool's inline character limit
   (normally 16,000) to files before returning them to the model. The context gets
   a structural preview, failure/status fields and a `result_path`. Files retain
   exact UTF-8 payloads; byte count and SHA-256 identify the original evidence.
   This applies across tools, including extensions. Final answers are exempt.
   Command output moves to a file before middle rows would be discarded, and the
   `read` tool returns bounded character pages, including for very long lines.

   Smaller historical results can use the configured background model when a
   full checkpoint is not due. Calls, arguments, call IDs, roles and ordering stay
   intact. JSON keeps its keys and types; selected list items remain in source
   order and scalar evidence is copied exactly. Invalid or insufficient reductions
   are rejected. An oversized historical result, or a result needed for forced
   provider recovery, can instead become a file preview without a model call.
   Medium results remain available to a pending history summary as evidence.
   A single result reduction is not expected to lower the entire context to 20%.

2. **History summarization** replaces an old prefix with rolling working memory.
   It prefers 24 recent messages, or four for a short history, then shrinks that
   tail to meet the token target while retaining the latest complete exchange.
   Boundaries must be durable and cannot split a parallel tool-call/result group.
   Each summary incorporates the prior memory and new history, preserving goals,
   user constraints, response language, verified outcomes, completed writes,
   failures, evidence paths and pending actions. It must not imitate tool syntax.

   Summary requests are batched within the background model's budget. Large
   tool-call arguments are rendered once and split, rather than duplicated in
   every chunk. Provider transport and raw reasoning are excluded from summary
   requests; canonical assistant text and call/result evidence remain. Native
   reasoning on retained exchanges remains intact in the main model's requests.
   An oversized summary is retried once from the original evidence with a smaller
   output budget. Failed or cancelled summaries never advance the durable boundary.

## Persistence and provider replay

Original events are never rewritten. Version 2 `context_optimization` events
replace individual result bodies by stable storage ID. Legacy merged-digest
replacements are ignored. `context_compression` stores the rolling memory and its
last incorporated durable message ID; existing boundaries remain readable.

All providers rebuild native calls and results: Responses function calls/outputs,
Chat Completions assistant calls/tool messages, Messages tool-use/result blocks,
and Ollama calls/tool messages. Provider reasoning is retained in live rebuilds
where available. Storage and optimization metadata are excluded from wire messages.
New executions keep provider call IDs; old executions receive stable replay IDs.

The working memory is a separate system message or system text block labelled as
historical context. Rebuilds do **not** append a synthetic user “continue” message
or execute tools. Actual user requests and their roles remain unchanged.

## Activity and limitations

One activity ID moves from `check` to optimization/compression and a terminal
result. Its metadata distinguishes individual result reduction from a history
checkpoint and includes before/after counts, model requests and target constraints.
The platform updates the same turn in place. Completed no-op checks can be hidden
by the UI; errors remain visible. Inspect activity metadata when auditing savings,
since a visible “Context optimized” label alone does not establish a full summary.

The original session log, persisted platform commentary and provider diagnostics
serve different purposes. Context events do not constitute an exact request trace;
logging settings and retention determine what can be reconstructed after cancellation.

Local harness edits require a coordinated package/platform release before they
change running cloud agents. No database migration is needed for this policy.
