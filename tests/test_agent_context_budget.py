"""Budgeted history checkpoints preserve the tail and bound historical excerpts."""

import pytest

from anomx.agent import AnomxHome
from anomx.agent.context_management import (
    ContextMessage,
    adaptive_context_target,
    budgeted_history_compression_prefix,
    tool_call_payload,
)
from anomx.agent.exceptions import AgentBackendError
from anomx.agent.runtime import AgentRuntime, RuntimeCallbacks


def make_history(tmp_path, summarizer, *, large_index=None):
    home = AnomxHome(tmp_path / "home")
    home.save_config({**home.load_config(), "maximum_context_tokens": 32_000})
    session = home.create_session(tmp_path, provider="desy", model="coding")
    for index in range(50):
        home.append_session_event(
            session.path,
            "user_message" if index == 0 else "agent_message",
            {
                "message": "measurement " * (15_000 if index == large_index else 40),
                "message_id": f"m{index}",
            },
        )
    return AgentRuntime(home, tmp_path, context_summarizer=summarizer), session.path


def test_budgeted_tail_recovers_when_twenty_four_recent_messages_cannot_fit(tmp_path):
    requests, activities = [], []
    runtime, path = make_history(
        tmp_path,
        lambda system, user: requests.append((system, user)) or "Keep verified measurements.",
        large_index=30,
    )
    original = runtime.conversation_messages(path)
    entries = runtime.backend_conversation_entries(path)
    target = adaptive_context_target(runtime.maximum_context_tokens(), entries)

    runtime._prepare_context_compression(path, RuntimeCallbacks(context_activity=activities.append))

    state = runtime.context_compression_state(path)
    boundary = int(state.last_message_id.removeprefix("m"))
    assert 30 <= boundary < 49
    assert activities[-1]["desired_context_tokens"] == target
    assert state.context_tokens_after <= activities[-1]["target_context_tokens"]
    assert requests == []
    assert len(runtime.backend_conversation_entries(path)) <= 20
    assert runtime.backend_conversation_entries(path)[-1] == entries[-1]
    assert runtime.conversation_messages(path) == original
    assert AgentRuntime(runtime.home, tmp_path).backend_conversation_entries(path) == [
        *entries[boundary + 1:],
    ]
    assert activities[-1]["retained_message_count"] == 49 - boundary
    assert activities[-1]["compression_attempts"] == 1
    assert activities[-1]["status"] == "completed"


def test_budgeted_boundary_preserves_parallel_tools_and_latest_exchange():
    entries = [ContextMessage(f"m{i}", {"role": "user", "content": "x"}) for i in range(48)]
    entries[30:33] = [
        ContextMessage("", {"role": "assistant", "tool_calls": [
            tool_call_payload("read", "a", {}), tool_call_payload("read", "b", {}),
        ]}),
        ContextMessage("t1", {"role": "tool", "tool_call_id": "a", "content": "x" * 20_000}),
        ContextMessage("t2", {"role": "tool", "tool_call_id": "b", "content": "done"}),
    ]
    prefix = budgeted_history_compression_prefix(
        entries, maximum_retained_tokens=500, minimum_retained_messages=1,
    )
    assert prefix == entries[:33]
    latest_exchange = entries[30:33]
    entries = entries[:30] + latest_exchange
    prefix = budgeted_history_compression_prefix(
        entries, maximum_retained_tokens=500, minimum_retained_messages=1,
    )
    assert entries[len(prefix):] == latest_exchange


def test_history_checkpoint_never_invokes_an_injected_summary_model(tmp_path):
    requests, activities = [], []
    runtime, path = make_history(
        tmp_path, lambda *_: requests.append(True) or "oversized " * 20_000,
    )
    runtime._context_activity_callback = activities.append
    runtime.compress_in_turn_context(
        path, runtime.backend_conversation_entries(path),
        current_context_tokens=30_400, status_callback=None,
    )
    assert requests == []
    state = runtime.context_compression_state(path)
    assert state and state.version == 2
    assert "measurement" in state.summary and "oversized" not in state.summary
    assert activities[-1]["compression_attempts"] == 1
    assert activities[-1]["model_requests"] == 0
    assert len([
        event for event in runtime.home.read_session_events(path)
        if event.get("payload", {}).get("type", event["type"]) == "context_compression"
    ]) == 1


def test_failed_checkpoint_preserves_previous_history_and_transcript(tmp_path):
    requests, activities = [], []
    runtime, path = make_history(tmp_path, lambda *_: requests.append(True), large_index=49)
    runtime.home.append_session_event(path, "context_compression", {
        "summary": "Previously generated summary.", "last_message_id": "m0",
    })
    previous = runtime.context_compression_state(path)
    transcript = runtime.conversation_messages(path)
    runtime._context_activity_callback = activities.append
    with pytest.raises(AgentBackendError, match="latest complete exchange") as error:
        runtime.compress_in_turn_context(
            path, runtime.backend_conversation_entries(path),
            current_context_tokens=32_000, status_callback=None,
        )
    assert error.value.code == "context_compression_failed"
    assert requests == []
    assert runtime.context_compression_state(path) == previous
    assert runtime.conversation_messages(path) == transcript
    assert activities[-1]["status"] == "failed"


def test_irreducible_latest_message_fails_before_requesting_a_summary(tmp_path):
    requests = []
    runtime, path = make_history(
        tmp_path, lambda *_: requests.append(True) or "Summary.", large_index=49,
    )
    original = runtime.conversation_messages(path)
    with pytest.raises(AgentBackendError, match="latest complete exchange"):
        runtime._prepare_context_compression(path, RuntimeCallbacks())
    assert requests == []
    assert runtime.context_compression_state(path) is None
    assert runtime.conversation_messages(path) == original


def test_cancellation_before_checkpoint_commit_never_advances_boundary(tmp_path):
    runtime, path = make_history(tmp_path, None)
    entries = runtime.backend_conversation_entries(path)
    assert runtime.compress_in_turn_context(
        path, entries, current_context_tokens=30_400,
        status_callback=lambda *_: runtime._turn_abort_event.set(),
    ) == (entries, False)
    assert runtime.context_compression_state(path) is None


def test_repeated_checkpoints_bound_old_steering_and_preserve_current_plan(tmp_path):
    runtime, path = make_history(tmp_path, lambda *_: "Verified measurements.")
    runtime.home.append_session_event(path, "plan_update", {"steps": [
        {"position": 1, "title": "Train transformer", "description": "Keep DAQ running", "is_done": False},
    ]})
    prompts = [runtime.backend_conversation_entries(path)[0].payload["content"]]
    for cycle in range(2):
        prompt = f"Steering {cycle}: use Maxwell; do not stop acquisition."
        prompts.append(prompt)
        runtime.home.append_session_event(path, "user_message", {
            "message": prompt, "message_id": f"steer-{cycle}",
        })
        for index in range(50):
            runtime.home.append_session_event(path, "agent_message", {
                "message": "Tool investigation completed.", "message_id": f"a-{cycle}-{index}",
            })
        runtime.compress_in_turn_context(
            path, runtime.backend_conversation_entries(path),
            current_context_tokens=30_400, status_callback=None,
        )
        restarted = AgentRuntime(runtime.home, tmp_path)
        assert len(restarted.context_compression_state(path).history_items) <= 50
        assert all(prompt in [m["content"] for m in restarted.conversation_messages(path)]
                   for prompt in prompts)
        assert not any(entry.payload.get("role") == "user"
                       for entry in restarted.backend_conversation_entries(path))
        context = restarted._runtime_context(path)
        assert "Train transformer" in context and "Keep DAQ running" in context
