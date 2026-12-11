from datetime import datetime, timedelta, timezone

import pytest

from strands_evals.evaluators.deterministic.trajectory import ToolCallBudget, ToolCalled, ToolCalledAfter, ToolNotCalled
from strands_evals.experiment import Experiment
from strands_evals.types import EvaluationData
from strands_evals.types.trace import (
    Session,
    SpanInfo,
    ToolCall,
    ToolExecutionSpan,
    ToolResult,
    Trace,
)


def _make_span_info(session_id="s1"):
    now = datetime.now(timezone.utc)
    return SpanInfo(trace_id="t1", span_id="sp1", session_id=session_id, start_time=now, end_time=now)


def _make_tool_span(tool_name, session_id="s1"):
    return ToolExecutionSpan(
        span_info=_make_span_info(session_id),
        tool_call=ToolCall(name=tool_name, arguments={}),
        tool_result=ToolResult(content="result"),
    )


def _make_session(tool_names, session_id="s1"):
    spans = [_make_tool_span(name, session_id) for name in tool_names]
    return Session(
        session_id=session_id,
        traces=[Trace(trace_id="t1", session_id=session_id, spans=spans)],
    )


class TestToolCalled:
    def test_tool_found_in_list_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=["search", "calculator", "format"])
        results = evaluator.evaluate(data)
        assert len(results) == 1
        assert results[0].score == 1.0
        assert results[0].test_pass is True

    def test_tool_not_found_in_list_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=["search", "format"])
        results = evaluator.evaluate(data)
        assert results[0].score == 0.0
        assert results[0].test_pass is False

    def test_tool_found_in_session_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        session = _make_session(["search", "calculator"])
        data = EvaluationData(input="q", actual_trajectory=session)
        results = evaluator.evaluate(data)
        assert results[0].test_pass is True

    def test_tool_not_found_in_session_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        session = _make_session(["search", "format"])
        data = EvaluationData(input="q", actual_trajectory=session)
        results = evaluator.evaluate(data)
        assert results[0].test_pass is False

    def test_none_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=None)
        results = evaluator.evaluate(data)
        assert results[0].score == 0.0
        assert results[0].test_pass is False
        assert "no trajectory" in results[0].reason

    def test_empty_list_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=[])
        results = evaluator.evaluate(data)
        assert results[0].test_pass is False

    def test_empty_session_trajectory(self):
        evaluator = ToolCalled(tool_name="calculator")
        session = Session(session_id="s1", traces=[])
        data = EvaluationData(input="q", actual_trajectory=session)
        results = evaluator.evaluate(data)
        assert results[0].test_pass is False

    def test_reason_on_found(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=["calculator"])
        results = evaluator.evaluate(data)
        assert "was called" in results[0].reason

    def test_reason_on_not_found(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=["search"])
        results = evaluator.evaluate(data)
        assert "was not called" in results[0].reason

    @pytest.mark.asyncio
    async def test_evaluate_async_delegates_to_evaluate(self):
        evaluator = ToolCalled(tool_name="calculator")
        data = EvaluationData(input="q", actual_trajectory=["calculator"])
        results = await evaluator.evaluate_async(data)
        assert results[0].test_pass is True

    def test_to_dict(self):
        evaluator = ToolCalled(tool_name="calculator")
        d = evaluator.to_dict()
        assert d["evaluator_type"] == "ToolCalled"
        assert d["tool_name"] == "calculator"


def _make_timed_tool_span(tool_name, seconds):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seconds)
    return ToolExecutionSpan(
        span_info=SpanInfo(trace_id="t", span_id=f"sp{seconds}", session_id="s1", start_time=start, end_time=start),
        tool_call=ToolCall(name=tool_name, arguments={}),
        tool_result=ToolResult(content="result"),
    )


def _run(evaluator, trajectory):
    return evaluator.evaluate(EvaluationData(input="q", actual_trajectory=trajectory))[0]


RULE_EVALUATORS = [
    ToolNotCalled(tool_name="delete"),
    ToolCalledAfter(tool_name="transfer", after="verify"),
    ToolCallBudget(max_calls=3),
]


class TestTrajectoryRulesCommon:
    @pytest.mark.parametrize("evaluator", RULE_EVALUATORS, ids=lambda e: e.get_type_name())
    def test_none_trajectory_fails(self, evaluator):
        result = _run(evaluator, None)
        assert result.test_pass is False
        assert result.score == 0.0
        assert "no trajectory" in result.reason

    @pytest.mark.parametrize("evaluator", RULE_EVALUATORS, ids=lambda e: e.get_type_name())
    def test_unsupported_trajectory_type_fails(self, evaluator):
        data = EvaluationData.model_construct(input="q", actual_trajectory="search")
        result = evaluator.evaluate(data)[0]
        assert result.test_pass is False
        assert "unsupported trajectory type: str" in result.reason

    @pytest.mark.parametrize("evaluator", RULE_EVALUATORS, ids=lambda e: e.get_type_name())
    def test_empty_trajectory_passes(self, evaluator):
        assert _run(evaluator, []).test_pass is True
        assert _run(evaluator, Session(session_id="s1", traces=[])).test_pass is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("evaluator", RULE_EVALUATORS, ids=lambda e: e.get_type_name())
    async def test_evaluate_async_matches_evaluate(self, evaluator):
        data = EvaluationData(input="q", actual_trajectory=["verify", "transfer", "delete", "x"])
        assert await evaluator.evaluate_async(data) == evaluator.evaluate(data)

    @pytest.mark.parametrize("evaluator", RULE_EVALUATORS, ids=lambda e: e.get_type_name())
    def test_round_trips_through_experiment_serialization(self, evaluator):
        restored = Experiment.from_dict(Experiment(cases=[], evaluators=[evaluator]).to_dict()).evaluators[0]
        assert type(restored) is type(evaluator)
        assert restored.to_dict() == evaluator.to_dict()

    def test_session_calls_are_ordered_by_start_time_across_traces(self):
        # The later trace is listed first; ordering must follow the span clocks.
        session = Session(
            session_id="s1",
            traces=[
                Trace(trace_id="t2", session_id="s1", spans=[_make_timed_tool_span("transfer", 5)]),
                Trace(trace_id="t1", session_id="s1", spans=[_make_timed_tool_span("verify", 1)]),
            ],
        )
        assert _run(ToolCalledAfter(tool_name="transfer", after="verify"), session).test_pass is True

    @pytest.mark.parametrize("evaluator", RULE_EVALUATORS, ids=lambda e: e.get_type_name())
    def test_list_of_dicts_is_read_by_name(self, evaluator):
        trajectory = [{"name": n, "input": {}} for n in ["transfer", "delete", "a", "b"]]
        assert _run(evaluator, trajectory).test_pass is False

    def test_list_of_objects_with_name_is_read(self):
        trajectory = [ToolCall(name="verify", arguments={}), ToolCall(name="transfer", arguments={})]
        assert _run(ToolCalledAfter(tool_name="transfer", after="verify"), trajectory).test_pass is True

    @pytest.mark.parametrize("evaluator", RULE_EVALUATORS, ids=lambda e: e.get_type_name())
    @pytest.mark.parametrize("item", [{"input": {}}, 42, {"name": None}])
    def test_unreadable_item_fails_closed(self, evaluator, item):
        result = _run(evaluator, ["search", item])
        assert result.test_pass is False
        assert "unsupported trajectory item" in result.reason

    def test_session_mixes_naive_and_aware_start_times(self):
        aware = _make_timed_tool_span("verify", 1)
        naive = _make_timed_tool_span("transfer", 5)
        naive.span_info.start_time = naive.span_info.start_time.replace(tzinfo=None)
        session = Session(session_id="s1", traces=[Trace(trace_id="t1", session_id="s1", spans=[naive, aware])])
        assert _run(ToolCalledAfter(tool_name="transfer", after="verify"), session).test_pass is True

    def test_session_equal_start_times_keep_recorded_order(self):
        spans = [_make_timed_tool_span("transfer", 1), _make_timed_tool_span("verify", 1)]
        session = Session(session_id="s1", traces=[Trace(trace_id="t1", session_id="s1", spans=spans)])
        assert _run(ToolCalledAfter(tool_name="transfer", after="verify"), session).test_pass is False


class TestToolNotCalled:
    def test_passes_when_tool_absent(self):
        result = _run(ToolNotCalled(tool_name="delete"), ["search", "format"])
        assert result.test_pass is True
        assert result.score == 1.0
        assert result.reason == "tool 'delete' was not called"

    def test_fails_and_counts_calls(self):
        result = _run(ToolNotCalled(tool_name="delete"), ["delete", "search", "delete"])
        assert result.test_pass is False
        assert result.score == 0.0
        assert result.reason == "tool 'delete' was called 2 time(s)"

    def test_session_trajectory(self):
        assert _run(ToolNotCalled(tool_name="delete"), _make_session(["search"])).test_pass is True
        assert _run(ToolNotCalled(tool_name="delete"), _make_session(["search", "delete"])).test_pass is False

    def test_to_dict(self):
        assert ToolNotCalled(tool_name="delete").to_dict() == {"evaluator_type": "ToolNotCalled", "tool_name": "delete"}


class TestToolCalledAfter:
    def test_passes_when_prerequisite_comes_first(self):
        result = _run(ToolCalledAfter(tool_name="transfer", after="verify"), ["search", "verify", "transfer"])
        assert result.test_pass is True
        assert result.reason == "every call of 'transfer' came after a call of 'verify'"

    def test_fails_when_tool_runs_before_prerequisite(self):
        result = _run(ToolCalledAfter(tool_name="transfer", after="verify"), ["search", "transfer", "verify"])
        assert result.test_pass is False
        assert result.score == 0.0
        assert result.reason == "tool 'transfer' was called at step 2 before any call of 'verify'"

    def test_fails_when_prerequisite_never_called(self):
        assert _run(ToolCalledAfter(tool_name="transfer", after="verify"), ["transfer"]).test_pass is False

    def test_later_calls_are_covered_by_the_first_prerequisite(self):
        trajectory = ["verify", "transfer", "search", "transfer"]
        assert _run(ToolCalledAfter(tool_name="transfer", after="verify"), trajectory).test_pass is True

    def test_passes_when_tool_never_called(self):
        result = _run(ToolCalledAfter(tool_name="transfer", after="verify"), ["search"])
        assert result.test_pass is True
        assert "was not called" in result.reason

    def test_session_trajectory(self):
        evaluator = ToolCalledAfter(tool_name="transfer", after="verify")
        assert _run(evaluator, _make_session(["verify", "transfer"])).test_pass is True
        assert _run(evaluator, _make_session(["transfer", "verify"])).test_pass is False

    def test_same_tool_for_both_raises(self):
        with pytest.raises(ValueError, match="must differ"):
            ToolCalledAfter(tool_name="transfer", after="transfer")

    def test_to_dict(self):
        assert ToolCalledAfter(tool_name="transfer", after="verify").to_dict() == {
            "evaluator_type": "ToolCalledAfter",
            "tool_name": "transfer",
            "after": "verify",
        }


class TestToolCallBudget:
    def test_passes_at_the_limit(self):
        result = _run(ToolCallBudget(max_calls=2), ["search", "search"])
        assert result.test_pass is True
        assert result.reason == "2 tool calls is within the budget of 2"

    def test_fails_over_the_limit(self):
        result = _run(ToolCallBudget(max_calls=2), ["search", "search", "format"])
        assert result.test_pass is False
        assert result.score == 0.0
        assert result.reason == "3 tool calls exceeds the budget of 2"

    def test_counts_only_the_named_tool(self):
        evaluator = ToolCallBudget(max_calls=1, tool_name="search")
        assert _run(evaluator, ["search", "format", "format"]).test_pass is True
        result = _run(evaluator, ["search", "format", "search"])
        assert result.test_pass is False
        assert result.reason == "2 calls of 'search' exceeds the budget of 1"

    def test_zero_budget(self):
        assert _run(ToolCallBudget(max_calls=0), []).test_pass is True
        assert _run(ToolCallBudget(max_calls=0), ["search"]).test_pass is False

    def test_session_trajectory(self):
        assert _run(ToolCallBudget(max_calls=2), _make_session(["a", "b"])).test_pass is True
        assert _run(ToolCallBudget(max_calls=2), _make_session(["a", "b", "c"])).test_pass is False

    def test_negative_budget_raises(self):
        with pytest.raises(ValueError, match="max_calls must be an int >= 0"):
            ToolCallBudget(max_calls=-1)

    @pytest.mark.parametrize("bad", [True, 2.5, "3"])
    def test_non_int_budget_raises(self, bad):
        with pytest.raises(ValueError, match="max_calls must be an int >= 0"):
            ToolCallBudget(max_calls=bad)

    def test_named_tool_on_session_trajectory(self):
        evaluator = ToolCallBudget(max_calls=1, tool_name="a")
        assert _run(evaluator, _make_session(["a", "b", "b"])).test_pass is True
        assert _run(evaluator, _make_session(["a", "b", "a"])).test_pass is False

    def test_to_dict_omits_defaults(self):
        assert ToolCallBudget(max_calls=3).to_dict() == {"evaluator_type": "ToolCallBudget", "max_calls": 3}
        assert ToolCallBudget(max_calls=3, tool_name="search").to_dict() == {
            "evaluator_type": "ToolCallBudget",
            "max_calls": 3,
            "tool_name": "search",
        }
