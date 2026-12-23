"""Tests for the from-scratch agent loop, using a scripted fake model (no API calls)."""

import time

from agentkit import (Agent, AgentConfig, ModelTurn, PolicyDecision, ScriptedLLM, ToolRegistry,
                      ToolSpec, call, last_tool_results)


def make_tools():
    reg = ToolRegistry()
    reviews = {"r1": 8.0, "r2": 4.0, "r3": 10.0}

    @reg.tool("Search reviews by keyword.", {"type": "object", "properties": {"query": {"type": "string"}},
                                             "required": ["query"], "additionalProperties": False})
    def search_reviews(query):
        return {"review_ids": ["r1", "r2"] if query else []}

    @reg.tool("Get one review.", {"type": "object", "properties": {"review_id": {"type": "string"}},
                                  "required": ["review_id"]})
    def get_review(review_id):
        if review_id not in reviews:
            return {"error": "not_found", "message": f"no review {review_id}"}
        return {"review_id": review_id, "rating": reviews[review_id]}

    @reg.tool("Average of numbers.", {"type": "object", "properties": {"scores": {"type": "array"}},
                                      "required": ["scores"]})
    def calculate_average(scores):
        return {"average": sum(scores) / len(scores)}

    @reg.tool("Delete a review (changes state).", {"type": "object", "properties": {"review_id": {"type": "string"}},
                                                   "required": ["review_id"]}, read_only=False)
    def delete_review(review_id):
        reviews.pop(review_id, None)
        return {"deleted": review_id}

    return reg


def test_answers_without_tools():
    agent = Agent(ScriptedLLM([ModelTurn(text="Hello")]), make_tools())
    result = agent.run("hi")
    assert result.final_text == "Hello" and result.stop_reason == "completed" and result.steps == 1


def test_multi_step_tool_use_and_result_ids_match():
    llm = ScriptedLLM([
        ModelTurn(tool_calls=[call("search_reviews", {"query": "funny"}, "c1")]),
        ModelTurn(tool_calls=[call("get_review", {"review_id": "r1"}, "c2"),
                              call("get_review", {"review_id": "r2"}, "c3")]),     # two calls in one turn
        ModelTurn(tool_calls=[call("calculate_average", {"scores": [8.0, 4.0]}, "c4")]),
        ModelTurn(text="Average is 6.0 [r1, r2]"),
    ])
    result = Agent(llm, make_tools()).run("average of funny reviews")
    assert result.final_text.startswith("Average is 6.0")
    assert [e["name"] for e in result.tool_calls] == ["search_reviews", "get_review", "get_review", "calculate_average"]
    # the results of the parallel step come back in one message, each tied to its call id
    step2_results = [b for b in llm.calls[2][-1]["content"]]
    assert [b["tool_use_id"] for b in step2_results] == ["c2", "c3"]


def test_unknown_tool_and_bad_args_are_returned_to_model_not_raised():
    llm = ScriptedLLM([
        ModelTurn(tool_calls=[call("get_weather", {}, "a"), call("get_review", {"id": 1}, "b")]),
        lambda msgs: ModelTurn(text=f"errors: {[r.get('is_error') for r in last_tool_results(msgs)]}"),
    ])
    result = Agent(llm, make_tools()).run("x")
    errors = {e["error_type"] for e in result.tool_calls}
    assert errors == {"unknown_tool", "invalid_arguments"}
    assert result.final_text == "errors: [True, True]"


def test_tool_exception_does_not_crash_the_run():
    reg = ToolRegistry()
    reg.register(ToolSpec("boom", "fails", {"type": "object", "properties": {}}, lambda: 1 / 0))
    llm = ScriptedLLM([ModelTurn(tool_calls=[call("boom", {})]), ModelTurn(text="recovered")])
    result = Agent(llm, reg).run("x")
    assert result.final_text == "recovered"
    assert result.tool_calls[0]["error_type"] == "tool_error"


def test_empty_result_is_success_not_failure():
    llm = ScriptedLLM([ModelTurn(tool_calls=[call("search_reviews", {"query": ""})]), ModelTurn(text="none found")])
    result = Agent(llm, make_tools()).run("x")
    assert result.tool_calls[0]["ok"] is True and result.tool_calls[0]["content"] == {"review_ids": []}


def test_repeated_identical_call_is_blocked():
    same = lambda: ModelTurn(tool_calls=[call("get_review", {"review_id": "r1"})])
    llm = ScriptedLLM([same(), same(), same(), ModelTurn(text="stop")])
    result = Agent(llm, make_tools(), config=AgentConfig(max_identical_calls=2)).run("x")
    assert [e["error_type"] for e in result.tool_calls] == [None, None, "repeated_call"]


def test_step_limit():
    llm = ScriptedLLM([ModelTurn(tool_calls=[call("search_reviews", {"query": str(i)})]) for i in range(20)])
    result = Agent(llm, make_tools(), config=AgentConfig(max_steps=3)).run("x")
    assert result.stop_reason == "max_steps" and result.steps == 3


def test_token_budget():
    llm = ScriptedLLM([ModelTurn(tool_calls=[call("search_reviews", {"query": str(i)})],
                                 input_tokens=600, output_tokens=10) for i in range(5)])
    result = Agent(llm, make_tools(), config=AgentConfig(max_total_tokens=1000)).run("x")
    assert result.stop_reason == "token_budget"


def test_timeout():
    def slow(msgs):
        time.sleep(0.05)
        return ModelTurn(tool_calls=[call("search_reviews", {"query": str(time.time())})])
    llm = ScriptedLLM([slow] * 10)
    result = Agent(llm, make_tools(), config=AgentConfig(timeout_s=0.08)).run("x")
    assert result.stop_reason == "timeout"


def test_policy_blocks_state_changing_tool():
    def read_only_policy(c, history):
        return PolicyDecision(False, "writes need human approval") if c.name == "delete_review" else PolicyDecision(True)
    llm = ScriptedLLM([ModelTurn(tool_calls=[call("delete_review", {"review_id": "r1"})]), ModelTurn(text="ok")])
    result = Agent(llm, make_tools(), policy=read_only_policy).run("delete r1")
    assert result.tool_calls[0]["error_type"] == "permission_denied"


def test_trace_written_to_file(tmp_path):
    path = tmp_path / "trace.jsonl"
    Agent(ScriptedLLM([ModelTurn(text="done")]), make_tools(), trace_path=str(path)).run("x")
    events = [line for line in path.read_text().splitlines()]
    assert len(events) == 3  # user, model, finish
