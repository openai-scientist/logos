"""Which workspace journal events the Platform sees as engine activity, and as whom."""

# Display names shared in style with the other engine (the activity actor is a persona).
_PERSONAS = {
    "framing": "strategist",
    "profile_inference": "strategist",
    "design": "designer",
    "revision": "reviser",
    "methodologist_rejoinder": "methodologist",
    "skeptic_rejoinder": "skeptic",
    "final_check": "reviewer",
    "indexer": "reporter",
    "surveyor": "librarian",
    "selector": "librarian",
    "jev": "coordinator",
    "acquirer": "system",
    "validator": "system",
    "calculator": "system",
    "workflow": "system",
    "stage": "system",
}


def persona(actor: str) -> str:
    return _PERSONAS.get(actor, actor)


def activity_of(kind: str, data: dict) -> dict | None:
    """The activity (type, actor, summary, payload) of a journal event, or None."""
    activity = _raw_activity(kind, data)
    if activity:
        activity = {**activity, "actor": persona(activity["actor"])}
    return activity


def _raw_activity(kind: str, data: dict) -> dict | None:
    if kind == "activity":
        return data
    payload = {}
    if kind == "agent.started":
        type, actor, summary = (
            "experiment_design.agent.started",
            data["role"],
            f"{data['role']} started",
        )
    elif kind == "agent.accepted":
        actor = data["task"].split(":")[0]
        type, summary = "experiment_design.agent.accepted", f"{actor} submitted accepted output"
    elif kind == "calculation" and data["result"].get("status") == "computed":
        type, actor = "experiment_design.calculation.computed", "calculator"
        summary = f"Computed {data['result'].get('method_id', 'statistic')}"
        payload = {"result": data["result"]}
    elif kind == "route":
        type = "experiment_design.route.decided"
        actor = "system" if data.get("automatic") else "jev"
        summary = f"Next action: {data['choice']}"
        payload = {"choice": data["choice"], "automatic": bool(data.get("automatic"))}
    elif kind == "reframe.objections":
        type, actor, summary = (
            "experiment_design.review.reframed",
            "workflow",
            "Reframing from objections",
        )
        payload = {"count": len(data.get("objections", {}))}
    elif kind == "revision.pending":
        type, actor, summary = "experiment_design.revision.started", "revision", "Revising the plan"
        payload = {"attempt": data["attempt"]}
    elif kind == "researcher.response":
        # A role like the other activities; the researcher's id is not an actor name.
        type, actor = "experiment_design.researcher.responded", "researcher"
        summary = f"Researcher action: {data['action']}"
        payload = {"action": data["action"], "option": data.get("option")}
    else:
        return None
    return {"type": type, "actor": actor, "summary": summary, "payload": payload}
