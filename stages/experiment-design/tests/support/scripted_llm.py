"""A scripted LLM that answers every agent and structured call, for engine flow tests."""

import json
import re

from logos_experiment_design.runtime.llm import LLMResponse, ToolCall
from tests.support.providers import Reader, read_documents


class EndlessProvider(Reader):
    """Reads the required documents, then submits a new Markdown answer every time."""

    def __init__(self, on_complete=lambda: None):
        super().__init__()
        self.answers = 0
        self.on_complete = on_complete

    def complete(self, messages, tools):
        self.on_complete()
        task = json.loads(messages[1]["content"])
        if "input" in task:
            properties = tools[0]["function"]["parameters"]["properties"]
            if "research_type" in properties:
                return LLMResponse(
                    content=None,
                    tokens_in=2,
                    tokens_out=3,
                    tool_calls=[
                        ToolCall(
                            id="infer",
                            name="submit",
                            arguments=json.dumps({"research_type": "unclear"}),
                        )
                    ],
                )
            if "experiments" in properties:
                payload = task["input"]
                heading = next(
                    line
                    for line in payload["plan"].splitlines()
                    if line.startswith("## Experiment")
                )
                body = {
                    "plan_sha256": payload["plan_sha256"],
                    "experiments": [
                        {
                            "experiment_id": "E1",
                            "type": "base",
                            "hypothesis_ids": re.findall(
                                r"^## (H\d+)\b", payload["hypotheses"], re.M
                            )
                            or ["H1"],
                            "datasets": [],
                            "baselines": [],
                            "metrics": [],
                            "controls": [],
                            "seeds": 3,
                            "compute_budget": "equal",
                            "plan_section": heading,
                        }
                    ],
                }
            elif "queries" in properties:
                body = {"queries": [], "tasks": [], "mentions": []}
            elif "choices" in properties:
                body = {"choices": [], "additions": []}
            else:
                raise AssertionError("Unexpected structured model")
            return LLMResponse(
                content=None,
                tokens_in=2,
                tokens_out=3,
                tool_calls=[ToolCall(id="structured", name="submit", arguments=json.dumps(body))],
            )
        calls = self.reading_calls(messages)
        if not calls:
            self.answers += 1
            markdown = (
                f"# Output {self.answers}\n## Experiment E1: Scripted design\n"
                "Use 3 seeds and equal compute.\n"
            )
            body = json.dumps({"markdown": markdown})
            if task.get("task", "").startswith("Role: revision."):
                records = json.loads(read_documents(messages).get("revision_findings", "[]"))
                body = json.dumps(
                    {
                        "markdown": markdown,
                        "responses": [
                            {
                                "finding_id": f["finding_id"],
                                "outcome": "not_fixed",
                                "note": "Scripted fixture did not supply a disposition",
                            }
                            for f in records
                        ],
                    }
                )
            calls = [ToolCall(id=f"submit-{self.answers}", name="submit", arguments=body)]
        return LLMResponse(content=None, tool_calls=calls, tokens_in=2, tokens_out=3)

    def close(self):
        pass
