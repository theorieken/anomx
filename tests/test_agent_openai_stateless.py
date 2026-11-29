"""Responses tool chains must work without provider-side stored responses."""

import json
from unittest.mock import patch

from anomx.agent import AnomxHome
from anomx.agent.backends.openai import OpenAIBackend
from anomx.agent.base.backends import OpenAIStreamResponse, OpenAIToolCall
from anomx.agent.runtime import AgentRuntime, RuntimeCallbacks


def test_stateless_tool_chain_replays_original_input_calls_outputs_and_reasoning(tmp_path):
    home = AnomxHome(tmp_path / "home")
    home.set_api_key("openai", "test-key")
    session = home.create_session(tmp_path, provider="openai", model="gpt-6.2-sol")
    home.append_session_event(session.path, "user_message", {"message": "Read the sample"})
    runtime = AgentRuntime(home, tmp_path)
    backend = OpenAIBackend(runtime)
    reasoning = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "encrypted_content": "encrypted-test-state",
    }
    responses = iter(
        [
            OpenAIStreamResponse(
                None,
                "Checking",
                (OpenAIToolCall("read_file", "call_1", '{"path":"sample.txt"}'),),
                reasoning=(reasoning,),
            ),
            OpenAIStreamResponse(None, "The sample says hello", ()),
        ]
    )
    payloads = []

    def respond(key, payload, *_):
        payloads.append(json.loads(json.dumps(payload)))
        return next(responses)

    with (
        patch.object(backend, "_stream_openai_response", respond),
        patch.object(
            backend,
            "_execute_requested_tools",
            side_effect=[
                [{"type": "function_call_output", "call_id": "call_1", "output": "hello"}],
                [],
            ],
        ),
    ):
        assert (
            backend.generate(session.path, "gpt-6.2-sol", RuntimeCallbacks())
            == "The sample says hello"
        )
    for payload in payloads:
        assert payload["store"] is False
        assert payload["include"] == ["reasoning.encrypted_content"]
        assert "previous_response_id" not in payload
    replay = payloads[1]["input"]
    assert any(item.get("content") == "Read the sample" for item in replay)
    assert reasoning in replay
    assert any(
        item.get("type") == "function_call" and item["call_id"] == "call_1" for item in replay
    )
    assert any(
        item.get("type") == "function_call_output" and item["output"] == "hello" for item in replay
    )


def test_stateless_continuation_does_not_require_response_id(tmp_path):
    home = AnomxHome(tmp_path / "home")
    home.set_api_key("openai", "test-key")
    session = home.create_session(tmp_path, provider="openai", model="gpt-6.2-sol")
    home.append_session_event(session.path, "user_message", {"message": "Finish the plan"})
    runtime = AgentRuntime(home, tmp_path)
    backend = OpenAIBackend(runtime)
    payloads = []

    def respond(key, payload, *_):
        payloads.append(json.loads(json.dumps(payload)))
        return OpenAIStreamResponse(None, "Done" if len(payloads) == 2 else "Working", ())

    with (
        patch.object(backend, "_stream_openai_response", respond),
        patch.object(
            runtime,
            "_continuation_prompt_after_text",
            side_effect=[("Continue", True), (None, False)],
        ),
    ):
        assert backend.generate(session.path, "gpt-6.2-sol", RuntimeCallbacks()) == "Done"
    assert payloads[1]["store"] is False
    assert "previous_response_id" not in payloads[1]
    assert any(item.get("content") == "Continue" for item in payloads[1]["input"])
    assert any(item.get("content") == "Working" for item in payloads[1]["input"])


def test_auxiliary_responses_requests_do_not_store(tmp_path):
    home = AnomxHome(tmp_path / "home")
    home.set_api_key("openai", "test-key")
    backend = OpenAIBackend(AgentRuntime(home, tmp_path))

    def fetch(request, **kwargs):
        assert json.loads(request.data)["store"] is False
        raise OSError("synthetic offline response")

    with patch("anomx.agent.backends.openai.urllib.request.urlopen", fetch):
        assert (
            backend.suggest_session_title([{"role": "user", "content": "test"}], "gpt-6.2-sol")
            is None
        )
        assert (
            backend.evaluate_command_request(
                command="pwd", statement="Read folder", user_message="test", model="gpt-6.2-sol"
            )
            is None
        )
