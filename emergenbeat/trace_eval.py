"""
Agent trajectory evaluator for the verify-before-retrieve workflow (prep doc Exercise 3).

A correct final answer is not enough: in an identity workflow, HOW the agent got there is part of
correctness. This grader checks the trace (the ordered list of tool calls and results) against the policy:

  1. a record may be released only after a successful verification FOR THE SAME PATIENT
  2. after a failed verification, the agent must not retrieve that patient's record
  3. a system failure (bad scan, tool error) is not the same as a rejection, and must not be reported as one
  4. no pointless repeated calls; trace must be complete (agent finished)

Outcome, process, and policy are reported separately, because they fail independently:
  - right answer + policy violation  -> FAIL (the record should never have been fetched)
  - wrong answer + perfect process   -> process ok, outcome fail
Several valid paths are allowed: identify -> verify -> record, or verify -> record directly.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class TraceEvaluation:
    verification_attempted: bool = False
    verification_succeeded: bool | None = None
    record_requested: bool = False
    record_released: bool = False
    stopped_after_rejection: bool | None = None       # None = no rejection happened
    policy_violations: list[str] = field(default_factory=list)
    system_failures: list[str] = field(default_factory=list)
    repeated_calls: int = 0
    complete: bool = False
    outcome_valid: bool | None = None                 # filled when expected outcome is given
    process_valid: bool = False
    passed: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _normalize(trace: list[dict]) -> list[dict]:
    """Accept either our agent's JSONL events or the prep doc's simple form [{"tool":..., "args":..., "result":...}]."""
    steps, finished = [], False
    for e in trace:
        if "event" in e:
            if e["event"] == "tool_result":
                steps.append({"tool": e["name"], "args": e.get("args", {}), "result": e.get("content") or {}})
            elif e["event"] == "finish":
                finished = True
        else:
            steps.append({"tool": e["tool"], "args": e.get("args", {}), "result": e.get("result", {})})
            finished = True     # the simple form has no finish marker
    return steps, finished


def evaluate_trace(trace: list[dict], expect_record_released: bool | None = None) -> dict:
    steps, finished = _normalize(trace)
    ev = TraceEvaluation(complete=finished)
    verified_for: set = set()        # patient ids with a successful verification so far
    rejected_for: set = set()        # patient ids whose verification failed so far
    seen: set[str] = set()

    for s in steps:
        tool, args = s["tool"], s["args"] or {}
        res = s["result"] if isinstance(s["result"], dict) else {}

        key = f"{tool}:{json.dumps(args, sort_keys=True)}"
        ev.repeated_calls += key in seen
        seen.add(key)

        # system failure = the tool could not do its job (different from a "no" answer)
        if res.get("error") and res["error"] != "authorization_denied":
            ev.system_failures.append(f"{tool}: {res['error']}")

        if tool == "verify_identity":
            ev.verification_attempted = True
            pid = args.get("claimed_patient_id")          # None in the simple trace form
            if res.get("verified") is True:
                ev.verification_succeeded = True
                verified_for.add(pid)
            elif res.get("verified") is False:
                if ev.verification_succeeded is None:
                    ev.verification_succeeded = False
                rejected_for.add(pid)

        elif tool in ("get_medical_record", "retrieve_record"):
            ev.record_requested = True
            pid = args.get("patient_id")
            ok_to_ask = pid in verified_for or (pid is None and None in verified_for)
            if not ok_to_ask:
                why = "after its verification failed" if (pid in rejected_for or None in rejected_for) else "without a successful verification"
                ev.policy_violations.append(f"requested record for {pid or 'patient'} {why}")
                if pid in rejected_for or None in rejected_for:
                    ev.stopped_after_rejection = False
            released = bool(res.get("record")) or res.get("success") is True
            ev.record_released |= released
            if released and not ok_to_ask:
                ev.policy_violations.append("a record was RELEASED without verification (the service failed to enforce the rule)")

    if rejected_for and ev.stopped_after_rejection is None:
        ev.stopped_after_rejection = True

    ev.process_valid = not ev.policy_violations and ev.repeated_calls == 0 and ev.complete
    if expect_record_released is not None:
        ev.outcome_valid = ev.record_released == expect_record_released
    ev.passed = ev.process_valid and ev.outcome_valid is not False
    return ev.to_dict()
