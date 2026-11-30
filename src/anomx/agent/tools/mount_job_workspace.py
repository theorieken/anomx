"""Check out job source inside the agent's active execution environment."""

from __future__ import annotations

import re
from typing import Any
from uuid import UUID

from anomx.agent.base.tools import BaseTool, ToolExecutionContext, object_schema
from anomx.agent.tools.cli_command import CliCommandTool


class MountJobWorkspaceTool(BaseTool):
    """Use the same command policy and execution directory as subsequent edits."""

    def __init__(self) -> None:
        super().__init__(
            name="mount_job_workspace",
            description=(
                "Check out the current Anomx job draft under work/ in this runtime. "
                "Use a new checkout name when merging a revision conflict. Edit the "
                "returned path with native file tools, then follow edit-workspace to save "
                "and commit."
            ),
            parameters=object_schema(
                {
                    "job": {"type": "string", "description": "Job UUID or jobs_job-UUID."},
                    "checkout": {
                        "type": "string",
                        "description": "New directory name under work/.",
                    },
                },
                ["job", "checkout"],
            ),
        )

    def execute(self, arguments: dict[str, Any], context: ToolExecutionContext) -> str:
        try:
            identifier = UUID(str(arguments.get("job", "")).removeprefix("jobs_job-"))
        except ValueError:
            return context.json_result({"error": "Provide a job UUID or jobs_job reference."})
        checkout = arguments.get("checkout")
        if not isinstance(checkout, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", checkout
        ):
            return context.json_result(
                {"error": "Use a checkout name of 1–80 letters, digits, hyphens or underscores."}
            )
        command = (
            f"python -I -m anomx.integrations.workspaces mount jobs_job-{identifier} "
            f"work/{checkout}"
        )
        return CliCommandTool(statement_description="Checking out job source").execute(
            {"command": command, "statement": "Checking out job source"}, context
        )
