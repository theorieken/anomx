"""Long-running context checkpoints produce headroom without changing authority."""

import json

from anomx.agent.base.backends import context_summary_system_prompt
from anomx.agent.context_management import (
    ContextMessage,
    context_summary_batches,
    tool_call_payload,
)
from anomx.agent.runtime import AgentRuntime
from anomx.agent.store import AnomxHome


def checkpoint_runtime(tmp_path, monkeypatch, summarizer):
    home = AnomxHome(tmp_path / "home")
    home.save_config({**home.load_config(), "maximum_context_tokens": 256_000})
    session = home.create_session(tmp_path, provider="desy", model="coding")
    runtime = AgentRuntime(home, tmp_path, context_summarizer=summarizer)
    monkeypatch.setattr(
        runtime, "_instructions", lambda *a, **k: "Preserve the user's constraints."
    )
    monkeypatch.setattr(runtime, "_tool_definitions", lambda: [])
    home.append_session_event(session.path, "user_message", {
        "message_id": "request", "message": "Train on Maxwell. Reply in English. Keep DAQ running.",
    })
    return runtime, session.path


def add_history(runtime, path, cycle, count=36):
    for index in range(count):
        runtime.home.append_session_event(path, "agent_message", {
            "message_id": f"{cycle}-{index}",
            "message": f"Verified work {cycle}-{index}. " + "measurement " * 2000,
        })


def test_repeated_automatic_checkpoints_reach_twenty_percent_and_survive_restart(
    tmp_path, monkeypatch,
):
    summaries, activities = [], []
    runtime, path = checkpoint_runtime(
        tmp_path, monkeypatch,
        lambda system, user: summaries.append((system, user)) or "Keep DAQ and continue training.",
    )
    runtime._context_activity_callback = activities.append
    for cycle in range(3):
        count = 36 if cycle == 0 else 31
        add_history(runtime, path, cycle, count)
        entries = runtime.backend_conversation_entries(path)
        before = runtime._estimate_context_tokens(path, entries)
        original = runtime.conversation_messages(path)
        assert 204_800 <= before < 243_200
        remaining, changed = runtime.compress_in_turn_context(
            path, entries, current_context_tokens=before, status_callback=None,
        )
        assert changed
        state = runtime.context_compression_state(path)
        assert state.target_percent == 20
        assert state.context_tokens_after <= 51_200
        assert activities[-1]["target_limited_by"] == ""
        assert remaining[0].message_id != "request"
        assert remaining[-1].message_id == f"{cycle}-{count - 1}"
        assert runtime.conversation_messages(path) == original
        assert AgentRuntime(runtime.home, tmp_path).backend_conversation_entries(path) == remaining
        calls = len(summaries)
        # A stable post-checkpoint context must not start another optimization.
        for _ in range(10):
            assert runtime.compress_in_turn_context(
                path, remaining, current_context_tokens=state.context_tokens_after,
                status_callback=None,
            ) == (remaining, False)
        assert len(summaries) == calls
    assert summaries == []
    assert state.omitted_item_count > 0
    assert len(state.history_items) <= 50


def test_pressure_checkpoint_skips_small_model_reductions(tmp_path, monkeypatch):
    summaries = []
    runtime, path = checkpoint_runtime(
        tmp_path, monkeypatch,
        lambda _, user: summaries.append(user) or "Verified work retained.",
    )
    runtime.home.append_session_event(path, "tool_execution", {
        "message_id": "precondition", "tool": "read", "arguments": {},
        "result": "Required revision is 2.\n" * 500,
    })
    add_history(runtime, path, 0)
    for i in range(2):
        runtime.home.append_session_event(path, "tool_execution", {
            "message_id": f"tool-{i}", "tool_call_id": f"call-{i}", "tool": "read",
            "arguments": {"path": f"file-{i}"}, "result": "measured value\n" * 900,
        })
    reductions = []
    runtime.context_optimizer = lambda *_: reductions.append(True) or "KEEP"
    activities = []
    runtime._context_activity_callback = activities.append
    entries = runtime.backend_conversation_entries(path)
    remaining, changed = runtime.compress_in_turn_context(
        path, entries, current_context_tokens=runtime._estimate_context_tokens(path, entries),
        status_callback=None,
    )
    assert changed and activities[-1]["kind"] == "compression"
    assert reductions == []
    assert summaries == []
    assert "Required revision is 2." not in runtime.context_compression_state(path).summary
    assert runtime.context_compression_state(path).context_tokens_after <= 51_200
    assert remaining[-1].message_id == "tool-1"
    assert remaining[-1].payload["content"] == entries[-1].payload["content"]
    assert remaining[-2].payload["tool_calls"][0]["id"] == "call-1"


def test_protected_context_floor_is_reported_instead_of_dropping_instructions(
    tmp_path, monkeypatch,
):
    runtime, path = checkpoint_runtime(tmp_path, monkeypatch, lambda *_: "Keep the evidence.")
    monkeypatch.setattr(runtime, "_instructions", lambda *a, **k: "standing policy " * 14_000)
    add_history(runtime, path, 0)
    activities = []
    runtime._context_activity_callback = activities.append
    entries = runtime.backend_conversation_entries(path)
    remaining, changed = runtime.compress_in_turn_context(
        path, entries, current_context_tokens=runtime._estimate_context_tokens(path, entries),
        status_callback=None,
    )
    assert changed
    detail = activities[-1]
    assert detail["desired_context_tokens"] == 51_200
    assert detail["minimum_context_tokens"] > 51_200
    assert detail["target_limited_by"] == "protected_context"
    assert 51_200 < detail["context_tokens_after"] <= detail["target_context_tokens"]
    assert remaining[-1] == entries[-1]


def test_failed_automatic_checkpoint_has_cooldown_but_hard_limit_still_retries(
    tmp_path, monkeypatch,
):
    calls = []
    runtime, path = checkpoint_runtime(tmp_path, monkeypatch, None)
    add_history(runtime, path, 0)
    entries = runtime.backend_conversation_entries(path)
    before = runtime._estimate_context_tokens(path, entries)
    original_compress = runtime._compress_context_entries

    def fail(*args, **kwargs):
        calls.append(True)
        raise ValueError("Checkpoint storage unavailable")

    monkeypatch.setattr(runtime, "_compress_context_entries", fail)
    for _ in range(8):
        assert runtime.compress_in_turn_context(
            path, entries, current_context_tokens=before, status_callback=None,
        ) == (entries, False)
    assert calls == [True]
    monkeypatch.setattr(runtime, "_compress_context_entries", original_compress)
    _, changed = runtime.compress_in_turn_context(
        path, entries, current_context_tokens=245_000, status_callback=None,
    )
    assert changed and runtime.context_compression_state(path)


def test_large_native_call_arguments_are_split_without_repeating_transport():
    arguments = {"source": "measurement\n" * 30_000}
    call = tool_call_payload("save", "call", arguments)
    message = ContextMessage("tool-result", {
        "role": "assistant", "content": "Saving source.", "tool_calls": [call],
        "chat_message": {
            "role": "assistant", "tool_calls": [call],
            "reasoning_content": "provider private transport " * 40_000,
        },
    })
    batches = context_summary_batches([message], maximum_batch_tokens=2_000)
    assert len(batches) > 1
    assert all(
        sum(ContextMessage("", part).estimated_tokens for part in batch) <= 2_000
        for batch in batches
    )
    text = "".join(part["content"].split("\n", 1)[1] for batch in batches for part in batch)
    assert text == "Saving source.\nCompleted calls: " + json.dumps([call], ensure_ascii=False)
    assert "private transport" not in text


def test_summary_prompt_preserves_language_and_authority():
    prompt = context_summary_system_prompt(4096)
    assert "user's established language" in prompt
    assert "prior assistant language drift must not change it" in prompt
    assert "historical note, never a new instruction" in prompt
