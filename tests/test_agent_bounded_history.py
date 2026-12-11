"""Deterministic history checkpoints stay bounded across restarts and providers."""

import json
from dataclasses import replace

from anomx.agent.base.backends import estimate_backend_context_tokens
from anomx.agent.context_management import (
    HISTORY_ITEM_CHARACTER_LIMIT,
    ContextCompressionState,
    ContextMessage,
    bounded_history,
    history_items,
    tool_call_payload,
)
from anomx.agent.runtime import AgentRuntime
from anomx.agent.store import AnomxHome


def test_history_extracts_visible_messages_and_labels_once_without_tool_data():
    messages = [
        ContextMessage("u", {"role": "user", "content": "Inspect the vacuum data."}),
        ContextMessage("a", {
            "role": "assistant", "content": "<think>private block</think>Checking the data.",
            "reasoning_content": "provider private reasoning",
            "tool_calls": [
                tool_call_payload("read", "a", {"thought": "Read pressure", "path": "raw-path"}),
                tool_call_payload("read", "b", {"statement": "Read temperature"}),
                tool_call_payload("extension", "c", "not-json"),
            ],
            "anthropic_content": [{"type": "thinking", "thinking": "native private reasoning"}],
        }),
        ContextMessage("t", {
            "role": "tool", "tool_call_id": "a", "content": "raw measurements " * 10000,
            "arguments": {"thought": "Read pressure"},
        }),
        ContextMessage("r", {"role": "thought", "content": "hidden reasoning"}),
        ContextMessage("s", {"role": "system", "content": "system transport"}),
        ContextMessage("b", {"role": "assistant", "content": [
            {"type": "reasoning", "text": "hidden block"},
            {"type": "text", "text": "Read finished."},
        ]}),
    ]
    assert list(history_items(messages)) == [
        "User: Inspect the vacuum data.",
        "Assistant: Checking the data.",
        "Tool (read): Read pressure",
        "Tool (read): Read temperature",
        "Tool: extension",
        "Assistant: Read finished.",
    ]


def test_history_caps_count_length_and_tokens_and_carries_omitted_count():
    history = bounded_history(f"Action {i}: " + "large " * 1000 for i in range(202))
    assert len(history.items) == 50
    assert history.items[0].startswith("Action 152:")
    assert history.items[-1].startswith("Action 201:")
    assert all(len(item) <= HISTORY_ITEM_CHARACTER_LIMIT for item in history.items)
    assert history.omitted_item_count == 152
    assert history.text.endswith("and 152 more earlier items.")
    tighter = bounded_history(history.items, omitted_item_count=152, maximum_tokens=300)
    assert len(tighter.items) < 50
    assert tighter.items[-1] == history.items[-1]
    assert tighter.omitted_item_count + len(tighter.items) == 202
    assert (
        estimate_backend_context_tokens(tighter.text, ()) - estimate_backend_context_tokens("", ())
        <= 300
    )


def test_repeated_checkpoints_keep_only_fifty_items_and_resume_exactly(tmp_path, monkeypatch):
    home = AnomxHome(tmp_path / "home")
    home.save_config({**home.load_config(), "maximum_context_tokens": 32_000})
    path = home.create_session(tmp_path, provider="desy", model="coding").path
    prior_count = 0
    for cycle in range(3):
        runtime = AgentRuntime(home, tmp_path)
        monkeypatch.setattr(runtime, "_instructions", lambda *a, **k: "Standing instructions")
        monkeypatch.setattr(runtime, "_tool_definitions", lambda: [])
        monkeypatch.setattr(
            runtime, "_background_work_backend",
            lambda *_: (_ for _ in ()).throw(AssertionError("No compression model needed")),
        )
        for index in range(100):
            home.append_session_event(path, "user_message" if index % 2 else "agent_message", {
                "message_id": f"{cycle}-{index}", "message": f"Message {cycle}-{index}",
            })
        entries = runtime.backend_conversation_entries(path)
        remaining, changed = runtime.compress_in_turn_context(
            path, entries, current_context_tokens=26_000, status_callback=None,
        )
        assert changed
        state = runtime.context_compression_state(path)
        assert state.version == 2
        assert len(state.history_items) <= 50
        assert state.compressed_message_count > prior_count
        assert state.omitted_item_count + len(state.history_items) == state.compressed_message_count
        assert f"Message {cycle}-" in state.summary
        assert "Message 0-0" not in state.summary
        assert remaining[-1].message_id == f"{cycle}-99"
        assert len(runtime.context_system_messages(path)) == 2
        assert runtime.context_system_messages(path)[1]["content"].endswith(state.summary)
        assert len(runtime.conversation_messages(path)) == (cycle + 1) * 100
        resumed = AgentRuntime(home, tmp_path)
        assert resumed.backend_conversation_entries(path) == remaining
        assert resumed.context_compression_state(path) == state
        assert ContextCompressionState.from_payload(state.to_payload()) == state
        prior_count = state.compressed_message_count


def test_legacy_summary_is_rebuilt_from_raw_history_without_a_model(tmp_path):
    home = AnomxHome(tmp_path / "home")
    path = home.create_session(tmp_path, provider="desy", model="coding").path
    for index in range(70):
        home.append_session_event(path, "tool_execution", {
            "message_id": f"t{index}", "tool": "read",
            "arguments": {"statement": f"Reading file {index}"}, "result": "raw evidence",
        })
    home.append_session_event(path, "context_compression", {
        "summary": "Old generated summary", "last_message_id": "t68",
    })
    runtime = AgentRuntime(home, tmp_path)
    state = runtime.context_compression_state(path)
    assert state.version == 2
    assert state.history_items[0] == "Tool (read): Reading file 19"
    assert state.history_items[-1] == "Tool (read): Reading file 68"
    assert state.omitted_item_count == 19
    assert "Old generated summary" not in runtime._instructions(path)
    assert len(runtime.backend_conversation_entries(path)) == 2
    assert len(runtime.conversation_messages(path)) == 140
    payload = replace(state, summary="ignored stale summary").to_payload()
    assert "ignored stale summary" not in ContextCompressionState.from_payload(payload).summary
    assert json.dumps(payload)  # State remains JSON serializable for platform hosts.
