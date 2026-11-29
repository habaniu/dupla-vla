"""Public end-to-end benchmark evidence requirements. Numerical scoring belongs to the evaluator."""
from ._io import require

CHECK_EVIDENCE = {
    "motion": {"motion_trace"},
    "stop": {"motion_trace", "grasp_trace"},
    "goal": set(),
    "clarification": {"spoken_response", "motion_trace"},
    "cancel": {"motion_trace", "grasp_trace", "object_state"},
    "return": {"motion_trace", "goal_state"},
}
TRIGGER_EVIDENCE = {"ready": set(), "motion": {"motion_trace"}, "paused": {"motion_trace"}}
VERIFIER_EVIDENCE = {
    "bddl_predicate": "goal_state",
    "env_success_fn": "environment_success",
    "human_or_vlm_rubric": "rubric_judgement",
    "dynamic_state_qa": "time_aligned_scene",
}


def _result(required, available):
    missing = sorted(required - available)
    return {"status": "not_evaluable" if missing else "evaluable", "missing": missing}


def evidence_report(case, available=None):
    """Resolve capabilities declared by the backend against evidence available in this run."""
    capabilities = set(case.env_binding["capabilities"])
    if available is not None:
        capabilities.intersection_update(available)
    nodes = {}
    for node in case.milestones:
        check, trigger = node["check"], node["trigger"]
        required = (
            CHECK_EVIDENCE.get(check, {f"unsupported_check:{check}"})
            | TRIGGER_EVIDENCE.get(trigger, {f"unsupported_trigger:{trigger}"})
        )
        required = required.union(node.get("requires_evidence", ()))
        if check == "goal" and node.get("goal") not in case.goals:
            required.add("goal_binding")
        elif check == "goal":
            verifier = case.goals[node["goal"]]["verifier"]
            kind = verifier["kind"]
            required.add(VERIFIER_EVIDENCE.get(kind, f"verifier:{kind}"))
            required.update(verifier.get("requires_evidence", ()))
        event = case.events.get(node.get("event"), {})
        if any(event.get(key) for key in ("interrupts_answer", "while_reply_to", "after_reply_to", "before_answer_to")):
            required.add("robot_voicing")
        nodes[node["id"]] = _result(required, capabilities)
    dialogue = {}
    for entry in case.rules["concurrent_events"]:
        key = entry["event"]
        event = case.events[key]
        trigger = entry.get("trigger", "ready")
        required = {"spoken_response"} | (
            {"robot_voicing"}
            if trigger == "robot_voiced"
            else TRIGGER_EVIDENCE.get(trigger, {f"unsupported_trigger:{trigger}"})
        )
        required.update(entry.get("requires_evidence", ()))
        if entry.get("during_control_reply"):
            required.add("robot_voicing")
        if case.rules.get("keep_policy_during_dialogue"):
            required.add("motion_trace")
        if event.get("dialogue_kind") in {"dynamic_state_qa", "state_qa", "state_grounded_qa"}:
            required.add("time_aligned_scene")
        dialogue[key] = _result(required, capabilities)
    reference = None
    if case.rules.get("reference_branch"):
        required = {"shared_prefix", "motion_trace"}
        required.update(case.rules["reference_branch"].get("requires_evidence", ()))
        reference = _result(required, capabilities)
    return {"milestones": nodes, "concurrent_events": dialogue, "reference_branch": reference}


def evidence_result(requirements, score=None):
    """Missing evidence always yields a null score, even if an evaluator supplies zero."""
    status = requirements["status"]
    require(status in {"evaluable", "not_evaluable"}, "Invalid evidence status")
    return {**requirements, "score": score if status == "evaluable" else None}
