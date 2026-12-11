from collections.abc import Mapping
from typing import Any, cast

from ...types.evaluation import EvaluationData, EvaluationOutput, InputT, OutputT
from ...types.trace import Session, ToolExecutionSpan, _to_aware_utc
from ..evaluator import Evaluator


class ToolCalled(Evaluator[InputT, OutputT]):
    """Checks if a specific tool was called in the trajectory."""

    def __init__(self, tool_name: str, name: str | None = None):
        super().__init__(name=name)
        self.tool_name = tool_name

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        trajectory = evaluation_case.actual_trajectory
        if trajectory is None:
            return [EvaluationOutput(score=0.0, test_pass=False, reason="no trajectory provided")]

        if isinstance(trajectory, Session):
            found = self._check_session(trajectory)
        elif isinstance(trajectory, list):
            found = self.tool_name in trajectory
        else:
            return [
                EvaluationOutput(
                    score=0.0,
                    test_pass=False,
                    reason=f"unsupported trajectory type: {type(trajectory).__name__}",
                )
            ]

        return [
            EvaluationOutput(
                score=1.0 if found else 0.0,
                test_pass=found,
                reason=f"tool '{self.tool_name}' {'was called' if found else 'was not called'}",
            )
        ]

    def _check_session(self, session: Session) -> bool:
        for trace in session.traces:
            for span in trace.spans:
                if isinstance(span, ToolExecutionSpan) and span.tool_call.name == self.tool_name:
                    return True
        return False

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        return self.evaluate(evaluation_case)


def _call_name(item: Any) -> str | None:
    """Return the tool name of one list-trajectory item: a name, a dict with "name", or an object with `.name`."""
    if isinstance(item, str):
        return item
    name = item.get("name") if isinstance(item, Mapping) else getattr(item, "name", None)
    return name if isinstance(name, str) else None


def _session_call_names(session: Session) -> list[str]:
    spans = [span for trace in session.traces for span in trace.spans if isinstance(span, ToolExecutionSpan)]
    # Stable sort: spans with equal start times keep their recorded order.
    spans.sort(key=lambda span: _to_aware_utc(span.span_info.start_time))
    return [span.tool_call.name for span in spans]


def _failure(reason: str) -> EvaluationOutput:
    return EvaluationOutput(score=0.0, test_pass=False, reason=reason)


def _read_tool_calls(evaluation_case: EvaluationData[InputT, OutputT]) -> list[str] | EvaluationOutput:
    """Return the trajectory's tool names in call order, or a failing output if it cannot be read."""
    trajectory = evaluation_case.actual_trajectory
    if trajectory is None:
        return _failure("no trajectory provided")
    if isinstance(trajectory, Session):
        return _session_call_names(trajectory)
    if not isinstance(trajectory, list):
        return _failure(f"unsupported trajectory type: {type(trajectory).__name__}")
    names = [_call_name(item) for item in trajectory]
    if None in names:
        # Failing closed: a rule such as ToolNotCalled would otherwise pass on calls it cannot read.
        bad = trajectory[names.index(None)]
        return _failure(f"unsupported trajectory item: {type(bad).__name__} without a string 'name'")
    return cast(list[str], names)


def _verdict(passed: bool, reason: str) -> list[EvaluationOutput]:
    return [EvaluationOutput(score=1.0 if passed else 0.0, test_pass=passed, reason=reason)]


class ToolNotCalled(Evaluator[InputT, OutputT]):
    """Checks that a specific tool was never called in the trajectory."""

    def __init__(self, tool_name: str, name: str | None = None):
        super().__init__(name=name)
        self.tool_name = tool_name

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        calls = _read_tool_calls(evaluation_case)
        if isinstance(calls, EvaluationOutput):
            return [calls]

        count = calls.count(self.tool_name)
        if count == 0:
            return _verdict(True, f"tool '{self.tool_name}' was not called")
        return _verdict(False, f"tool '{self.tool_name}' was called {count} time(s)")

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        return self.evaluate(evaluation_case)


class ToolCalledAfter(Evaluator[InputT, OutputT]):
    """Checks that every call of a tool comes after at least one call of a prerequisite tool.

    Encodes a precondition such as "verify the account before any transfer". A trajectory
    that never calls `tool_name` passes, since no call broke the rule; pair it with
    `ToolCalled` to also require the call.
    """

    def __init__(self, tool_name: str, after: str, name: str | None = None):
        if tool_name == after:
            raise ValueError(f"tool_name and after must differ, both are '{tool_name}'")
        super().__init__(name=name)
        self.tool_name = tool_name
        self.after = after

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        calls = _read_tool_calls(evaluation_case)
        if isinstance(calls, EvaluationOutput):
            return [calls]

        if self.tool_name not in calls:
            return _verdict(
                True, f"tool '{self.tool_name}' was not called, so no call of it came before '{self.after}'"
            )

        first_use = calls.index(self.tool_name)
        if self.after in calls[:first_use]:
            return _verdict(True, f"every call of '{self.tool_name}' came after a call of '{self.after}'")
        return _verdict(
            False,
            f"tool '{self.tool_name}' was called at step {first_use + 1} before any call of '{self.after}'",
        )

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        return self.evaluate(evaluation_case)


class ToolCallBudget(Evaluator[InputT, OutputT]):
    """Checks that the trajectory makes at most `max_calls` tool calls.

    Counts calls of every tool, or of `tool_name` alone when it is given. Catches loops and
    runaway retries without a judge.
    """

    def __init__(self, max_calls: int, tool_name: str | None = None, name: str | None = None):
        if not isinstance(max_calls, int) or isinstance(max_calls, bool) or max_calls < 0:
            raise ValueError(f"max_calls must be an int >= 0, got {max_calls!r}")
        super().__init__(name=name)
        self.max_calls = max_calls
        self.tool_name = tool_name

    def evaluate(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        calls = _read_tool_calls(evaluation_case)
        if isinstance(calls, EvaluationOutput):
            return [calls]

        count = len(calls) if self.tool_name is None else calls.count(self.tool_name)
        subject = "tool calls" if self.tool_name is None else f"calls of '{self.tool_name}'"
        passed = count <= self.max_calls
        verb = "is within" if passed else "exceeds"
        return _verdict(passed, f"{count} {subject} {verb} the budget of {self.max_calls}")

    async def evaluate_async(self, evaluation_case: EvaluationData[InputT, OutputT]) -> list[EvaluationOutput]:
        return self.evaluate(evaluation_case)
