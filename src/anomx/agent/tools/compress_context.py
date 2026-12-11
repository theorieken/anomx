"""Let agents checkpoint completed work before the hard context safeguard."""

from __future__ import annotations

from typing import Any

from anomx.agent.base.tools import BaseTool, ToolExecutionContext


class CompressContextTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="compress_context",
            description=(
                "Request a substantial context checkpoint at a completed milestone. "
                "After the entire tool batch settles, older history becomes at most 50 short "
                "user/assistant excerpts and tool action labels, plus a count of older items. "
                "Tool results and older details leave context; original events remain on disk. "
                "Save essential constraints and evidence paths in durable notes first. "
                "Continue the same task afterward. Skip this if you can finish directly."
            ),
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
        )

    def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> str:
        if context.session_path is None:
            return context.json_result({"error": "Context compression requires a session."})
        requested = context.runtime.request_context_compression(context.session_path)
        return context.json_result(
            {
                "scheduled": requested,
                "message": (
                    "Checkpoint scheduled after this batch. Continue the current task afterward."
                    if requested
                    else "Compression is unavailable. Continue useful work."
                ),
            }
        )
