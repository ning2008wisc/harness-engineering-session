"""The agent loop: sessions, the finish tool, caps, and error handling."""

from __future__ import annotations

import copy
import json
import re
import shlex
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

from shipharness.cost import CapExceeded, CostScope, CostTracker, Reservation
from shipharness.events import EventBus
from shipharness.harness.base import Harness, LayerContext
from shipharness.runner import git
from shipharness.runner.model import ModelClient, ModelResponse, classify_openai_error
from shipharness.runner.models import (
    AgentRunResult,
    AgentRunSpec,
    ClaimValue,
    Phase,
    RunStatus,
    SessionResult,
    ToolCall,
    ToolResult,
)
from shipharness.runner.pacing import GroqCallPacer, retry_after_seconds
from shipharness.runner.prompts import (
    BUILD_CONTINUE_REMINDER,
    BUILD_HANDOFF_IMPLEMENT,
    BUILD_HANDOFF_PLAN,
    BUILD_HANDOFF_REPAIR,
    BUILD_HANDOFF_RETRY,
    BUILD_IMPLEMENT_REMINDER,
    BUILD_PHASE,
    NEUTRAL_RESUME,
    REMINDER,
    core_system_prompt,
    phase_prompt_for_test,
    wrapup_message,
)
from shipharness.runner.tools import TOOL_NAMES, ToolBox, patch_paths, tool_schemas
from shipharness.sandbox.base import Sandbox
from shipharness.tracing import Tracer

# Runs inside the sandbox (never host git on the agent's repo); --no-verify skips repo hooks.
SETUP_COMMIT = (
    "git add -A && git -c user.name=shipharness -c user.email=harness@shipharness.invalid "
    'commit -q --no-verify -m "harness setup"'
)

_ERROR_TEXT = {
    "abort_auth": "Cerebras rejected the request: check CEREBRAS_API_KEY (authentication failed).",
    "abort_billing": (
        "Cerebras credit or billing limit reached; "
        "verify trial balance or purchased credits."
    ),
    "abort_other": "Cerebras request failed",
    "retry": "Cerebras request kept failing after retries",
}


_T = TypeVar("_T")


@dataclass
class RunOptions:
    wrapup_turns: int = 3
    explore_implement_handoff: bool = False  # opt-in, identical for both A/B arms
    max_request_tokens: int | None = None  # Cerebras configured token-aware single-request ceiling
    tool_timeout_s: int = 120
    run_timeout_s: int = 300  # agent working time only; harness work is excluded
    harness_timeout_s: float | None = None  # harness work (HARNESS_TIMEOUT_S); None = no limit
    max_attempts: int = 3
    policy_summary: str = ""
    tool_log_dir: Path | None = None
    snapshot_dir: Path | None = None  # session working-tree snapshots (outside the workspace)
    diff_path: Path | None = None
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    tags: list[str] = field(default_factory=list)


class _ModelFailure(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def _text_item(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "content": [{"type": "input_text", "text": text}]}


def estimate_input_tokens(items: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    """Rough input size for the cost pre-check: the transcript plus the tool schemas, which are
    sent (and billed) with every call."""
    return (len(json.dumps(items, default=str)) + len(json.dumps(tools))) // 3 + 200


def compact_model_context(
    items: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    max_input_tokens: int,
) -> bool:
    """Bound stateless Groq history, preserving original instructions and tool pairs.

    Historical tool output is expendable: the model can re-read narrower ranges.
    Never send orphaned function_call or function_call_output entries. The old
    version always kept two exchanges, even when those alone exceeded budget.
    """
    if estimate_input_tokens(items, tools) <= max_input_tokens:
        return False
    changed = False
    results = [i for i, item in enumerate(items)
               if item.get("type") == "function_call_output"]

    # Keep two recent exchanges readable when possible, but make older output
    # deliberately small instead of carrying entire source files indefinitely.
    for idx in results[:-2]:
        output = items[idx].get("output", "")
        if isinstance(output, str) and len(output) > 250:
            items[idx]["output"] = (
                output[:200] + "\n[older tool output truncated; re-read narrowly if needed]"
            )
            changed = True

    # For short sessions with only one or two calls, these can be the largest
    # files in the transcript; trim them too before dropping any whole calls.
    if estimate_input_tokens(items, tools) > max_input_tokens:
        for idx in results[-2:]:
            output = items[idx].get("output", "")
            if isinstance(output, str) and len(output) > 800:
                items[idx]["output"] = (
                    output[:650]
                    + "\n[tool output shortened to fit Cerebras configured token budget]"
                )
                changed = True

    # Drop the oldest complete exchange until under budget. In particular,
    # allow dropping the final two exchanges if that is the only way to fit.
    # Never delete the first two stable developer/ticket messages.
    while estimate_input_tokens(items, tools) > max_input_tokens:
        old_result = next(
            (i for i, item in enumerate(items)
             if i >= 2 and item.get("type") == "function_call_output"),
            None,
        )
        if old_result is None:
            break
        # Only remove a contiguous prefix ending in a result when its matching
        # call is inside that prefix. This prevents unmatched result entries.
        result_id = items[old_result].get("call_id")
        if not any(
            item.get("type") == "function_call"
            and item.get("call_id") == result_id
            for item in items[2:old_result]
        ):
            break
        del items[2:old_result + 1]
        changed = True

    return changed


def _target(call: ToolCall) -> str:
    args = call.arguments
    value = args.get("path") or args.get("command") or args.get("pattern") or args.get("selector")
    if call.name == "apply_patch":
        value = ", ".join(patch_paths(str(args.get("patch", "")))[0])
    if call.name == "finish":
        value = args.get("claim")
    return str(value or "")[:200]


def _next_session_runs(phase: Phase, ended_by: str) -> bool:
    """Whether the phase goes on to its next session (if it has one). A spent turn budget always
    does. In the build phase, a finish(claim="not_done") ends only that session: before the last
    build session it means "out of turns here", not "give up" (pilot runs 3 and 4, F2, both arms).
    Every other ending (done, timeout, cap, error, no tool call) ends the phase."""
    return ended_by == "turn_budget" or (phase == "build" and ended_by == "claim_not_done")


class _Run:
    """State for one arm's run. Not reused."""

    def __init__(
        self,
        spec: AgentRunSpec,
        harness: Harness,
        sandbox: Sandbox,
        bus: EventBus,
        cost: CostTracker,
        tracer: Tracer,
        client: ModelClient,
        options: RunOptions,
    ) -> None:
        self.spec, self.harness, self.sandbox, self.bus = spec, harness, sandbox, bus
        self.cost, self.tracer, self.client, self.options = cost, tracer, client, options
        self.ctx = LayerContext(
            spec=spec,
            phase=spec.phases[0],
            session_index=0,
            turn=0,
            workspace=spec.workspace,
            sandbox=sandbox,
            bus=bus,
        )
        self.ctx.time_left = self.harness_time_left
        self.toolbox = ToolBox(
            spec.workspace,
            sandbox,
            bus,
            spec.run_id,
            spec.arm,
            guard=lambda call: harness.before_tool(self.ctx, call),
            tool_log_dir=options.tool_log_dir,
            tool_timeout_s=options.tool_timeout_s,
            visible_tests_dir=spec.visible_tests_dir,
        )
        # Fixed for the run (cached prompt prefix); equal to TOOL_SCHEMAS for tests/visible.
        self.tools = tool_schemas(spec.visible_tests_dir)
        self.scope: CostScope = cost.scope("run", spec.run_id, spec.cost_limit_usd)
        self.started = options.clock()
        self.sessions: list[SessionResult] = []
        self.status: RunStatus = "completed"
        self.claim: ClaimValue = "none"
        self.claims: dict[Phase, ClaimValue] = {}
        self.claim_summary = ""
        self.error: str | None = None
        self.abort_reason: str | None = None
        self.turns_total = 0
        self.harness_s = 0.0  # wall time spent in deterministic harness work
        self._work_start: float | None = None  # start of the harness work running now
        self.harness_over = False
        self.diff_base: str | None = None  # set to the harness setup commit for harness arms

    # -- events --------------------------------------------------------------------------------

    def emit(self, type_: str, data: Any) -> None:
        self.bus.publish(type_, data, run_id=self.spec.run_id, arm=self.spec.arm)  # type: ignore[arg-type]

    # -- model calls -------------------------------------------------------------------------------

    def call_model(
        self, items: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None
    ) -> tuple[ModelResponse, Reservation]:
        """One model call. Its worst-case cost is reserved against every cap first (so a
        concurrent arm cannot spend the same room); the caller settles the reservation with the
        actual usage. A failed call releases it."""
        active_tools = self.tools if tools is None else tools
        if self.options.max_request_tokens is not None:
            max_input = self.options.max_request_tokens - self.spec.max_output_tokens
            if max_input <= 0:
                raise _ModelFailure(
                    "Cerebras request budget is smaller than MAX_OUTPUT_TOKENS; "
                    "increase GROQ_MAX_REQUEST_TOKENS or lower MAX_OUTPUT_TOKENS"
                )
            if compact_model_context(items, active_tools, max_input_tokens=max_input):
                self.emit("context_compacted", {
                    "estimated_input_tokens": estimate_input_tokens(items, active_tools),
                    "max_input_tokens": max_input,
                })
            if estimate_input_tokens(items, active_tools) > max_input:
                base_tokens = estimate_input_tokens(items[:2], active_tools)
                total_tokens = estimate_input_tokens(items, active_tools)
                raise _ModelFailure(
                    "Cerebras context exceeds configured request budget after compaction: "
                    f"estimated input {total_tokens}, permitted input {max_input}; "
                    f"base prompts + tool schemas estimate {base_tokens}. "
                    "If base alone exceeds the budget, increase GROQ_MAX_REQUEST_TOKENS "
                    "only within your actual Cerebras configured token plan, "
                    "or reduce the task prompt. "
                    "Otherwise reduce MAX_OUTPUT_TOKENS."
                )
        reservation = self.cost.reserve(
            self.scope,
            self.spec.model,
            estimate_input_tokens(items, active_tools),
            self.spec.max_output_tokens,
            service_tier=self.spec.service_tier,  # worst case at the requested tier's rates
        )
        try:
            return self._respond(items, active_tools), reservation
        except BaseException:
            self.cost.release(reservation)
            raise

    def _respond(
        self, items: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelResponse:
        attempt = 0
        while True:
            try:
                return self.client.respond(
                    items,
                    tools,
                    model=self.spec.model,
                    effort=self.spec.reasoning_effort,
                    max_output_tokens=self.spec.max_output_tokens,
                    service_tier=self.spec.service_tier,
                )
            except CapExceeded:
                raise
            except Exception as exc:  # noqa: BLE001 - classified below; never re-raised raw
                kind = classify_openai_error(exc)
                attempt += 1
                if kind != "retry" or attempt >= self.options.max_attempts:
                    detail = _ERROR_TEXT[kind]
                    if kind in {"abort_other", "retry"}:
                        # Never include provider exception messages or request/response
                        # bodies: those can contain secrets, prompts and tool output.
                        status = getattr(exc, "status_code", None)
                        status_text = status if isinstance(status, int) else "n/a"
                        detail = (
                            f"{detail}: {type(exc).__name__} "
                            f"(status {status_text}, attempts {attempt})"
                        )
                    raise _ModelFailure(detail) from None
                pacer = getattr(self.client, "pacer", None)
                if isinstance(pacer, GroqCallPacer) and getattr(exc, "status_code", None) == 429:
                    # Schedule all future calls across arms after Groq's cooldown.
                    # A fallback wait is used if the provider omits Retry-After.
                    delay = retry_after_seconds(exc) or max(15.0, float(2 ** (attempt - 1)))
                    pacer.defer(delay)
                else:
                    self.options.sleep(float(2 ** (attempt - 1)))

    def record_usage(
        self,
        response: ModelResponse,
        reservation: Reservation,
        session_index: int,
        turn: int,
        turns_left: int,
    ) -> None:
        usage = response.usage
        try:
            call_usd = self.cost.settle(reservation, usage, service_tier=response.service_tier)
        finally:
            excerpt = response.text[:200]
            if not excerpt:
                names = [
                    i.get("name", "")
                    for i in response.output_items
                    if i.get("type") == "function_call"
                ]
                excerpt = ", ".join(names)
            self.emit(
                "turn",
                {
                    "session_index": session_index,
                    "turn": turn,
                    "turns_left": turns_left,
                    "input_tokens": usage.input_tokens,
                    "cached_tokens": usage.cached_tokens,
                    "cache_write_tokens": usage.cache_write_tokens,
                    "output_tokens": usage.output_tokens,
                    "reasoning_tokens": usage.reasoning_tokens,
                    "message_excerpt": excerpt,
                },
            )
        summary = self.cost.summary()
        self.emit(
            "cost",
            {
                "scope": "run",
                "model": self.spec.model,
                "call_usd": round(call_usd, 6),
                "run_usd": round(self.scope.spent_usd, 6),
                "session_usd": round(
                    summary.experiment_total_usd
                    if summary.experiment
                    else summary.session_total_usd,
                    6,
                ),
                "limit_usd": self.scope.limit_usd,
            },
        )

    # -- tool calls -------------------------------------------------------------------------------

    def parse_call(self, item: dict[str, Any]) -> tuple[ToolCall | None, str]:
        call_id = str(item.get("call_id") or item.get("id") or "call_unknown")
        name = str(item.get("name", ""))
        try:
            arguments = json.loads(item.get("arguments") or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be a JSON object")
        except (ValueError, TypeError) as exc:
            return None, f"invalid arguments for {name}: not valid JSON ({exc})"
        if name not in TOOL_NAMES:
            return None, f"unknown tool: {name!r}"
        return ToolCall(call_id=call_id, name=name, arguments=arguments), ""  # type: ignore[arg-type]

    def handle_finish(self, call: ToolCall, phase: Phase) -> tuple[ToolResult, str | None]:
        """Returns the tool result and the session end reason (None = keep going)."""
        result = self.toolbox.execute(call)
        if not result.ok:
            return result, None
        claim = call.arguments["claim"]
        summary = str(call.arguments.get("summary", ""))
        self.claim, self.claim_summary = claim, summary
        self.claims[phase] = claim
        # I-5: layers read the claim (the scope layer's status, the verify gate) from state.
        self.ctx.state["last_claim"] = {"phase": phase, "claim": claim, "summary": summary}
        gate_id: str | None = None
        end: str | None = "claim_not_done"
        output = "accepted"
        if claim == "done":
            decision = self.harness_work("gate", lambda: self.harness.on_claim_done(self.ctx), None)
            gate_id = decision.data.get("gate_id") if decision else None
            if self.harness_over:
                end = "timeout"
                output = f"Not accepted. {self.abort_reason}; the run ends."
            elif decision is not None and decision.kind == "gate_fail":
                end = None
                output = f"Not accepted. {decision.message}"
            else:
                end = "claim_done"
        self.emit("claim", {"phase": phase, "claim": claim, "summary": summary, "gate_id": gate_id})
        return result.model_copy(update={"output": output}), end

    # -- time budgets ----------------------------------------------------------------------------

    def harness_work(self, what: str, work: Callable[[], _T], skipped: _T) -> _T:
        """Run deterministic harness work (workspace preparation, setup commit, gate baseline,
        gates, tool checks, session and phase hooks) on its own clock. Its time never counts
        toward the agent's RUN_TIMEOUT_S, so both arms get equal agent time. Past
        HARNESS_TIMEOUT_S the run ends with the reason, and no further harness work runs."""
        if self.harness_over:
            return skipped
        start = self.options.clock()
        self._work_start = start
        try:
            return work()
        finally:
            self._work_start = None
            self.harness_s += self.options.clock() - start
            limit = self.options.harness_timeout_s
            if limit is not None and self.harness_s > limit:
                self.harness_over = True
                self.abort(
                    "ABORTED: timeout",
                    f"harness time limit: HARNESS_TIMEOUT_S {limit:g} s exceeded during {what} "
                    f"({self.harness_s:.1f} s of harness work)",
                )

    def snapshot(self) -> str:
        """Tree id of the working tree now (S2 session boundaries); "" without a snapshot dir."""
        if self.options.snapshot_dir is None:
            return ""
        return git.snapshot_tree(self.spec.workspace, self.options.snapshot_dir / "store.git")

    def harness_time_left(self) -> float | None:
        """Seconds of harness work left under HARNESS_TIMEOUT_S, counting the work running now."""
        limit = self.options.harness_timeout_s
        if limit is None:
            return None
        running = 0.0 if self._work_start is None else self.options.clock() - self._work_start
        return max(0.0, limit - self.harness_s - running)

    def agent_s(self) -> float:
        """Agent working time so far: wall time minus harness work."""
        return self.options.clock() - self.started - self.harness_s

    def abort(self, status: RunStatus, reason: str) -> None:
        """Mark the run aborted; the first reason wins."""
        if self.status == "completed":
            self.status, self.abort_reason = status, reason

    def fail(self, error: str) -> None:
        """Mark the run ERROR, unless it already ended (an abort keeps its status and reason;
        the error is still recorded)."""
        if self.status == "completed":
            self.status = "ERROR"
        self.error = self.error or error

    # -- sessions ------------------------------------------------------------------------------

    def base_items(self, phase: Phase, resume: bool) -> list[dict[str, Any]]:
        where = self.spec.visible_tests_dir
        prefix = "\n\n".join([core_system_prompt(where), *self.harness.context_prefix(self.ctx)])
        phase_text = BUILD_PHASE if phase == "build" else phase_prompt_for_test(where)
        items = [
            _text_item("developer", prefix),
            _text_item("user", f"{phase_text}\n\nTicket:\n{self.spec.ticket_text}"),
        ]
        if resume:
            extra = self.harness.on_session_start(self.ctx)
            items.append(_text_item("user", "\n\n".join([NEUTRAL_RESUME, *extra])))
        return items

    def run_session(self, phase: Phase, index: int, budget: int, resume: bool) -> SessionResult:
        self.ctx.session_index, self.ctx.turn = index, 0
        start_sha = git.head_sha(self.spec.workspace)
        start_tree = self.snapshot()
        items = self.base_items(phase, resume)
        initial_items = copy.deepcopy(items)
        handoff_requested = False
        handoff_complete = False
        handoff_active = False
        patch_applied = False
        production_patch_applied = False
        post_handoff_reads = [6]
        failed_validations = 0
        rejected_patches = 0
        patch_refresh_budget = [5]  # automatic targeted refreshes, separate from 6 reads
        validated_patch = False
        validated_layers: set[str] = set()
        completion_checkpoint_pending = False
        completion_checkpoint_sent = False
        turns, text_only, wrapup_sent = 0, 0, False
        exploration_calls = 0
        implementation_started = False
        implement_reminder_sent = False
        ended_by: str = "turn_budget"
        with self.tracer.child(f"session:{index}", "chain", turn_budget=budget, phase=phase):
            while turns < budget:
                remaining = budget - turns
                # Opt-in handoff: first ask for a plan without tools, then start a
                # clean implementation transcript with relevant tool output.
                # This still uses a normal turn and the regular cost/time caps.
                if (
                    self.options.explore_implement_handoff
                    and phase == "build"
                    and not handoff_requested
                    and not handoff_complete
                    and not implementation_started
                    and turns >= 3
                    and exploration_calls >= 4
                    and remaining >= 3
                ):
                    items.append(_text_item("user", BUILD_HANDOFF_PLAN))
                    handoff_requested = True
                # After sustained exploration, redirect a stalled build toward an
                # actual patch while there is still time for implementation and tests.
                # This is advisory, fires at most once, and never bypasses tool guards.
                if (
                    phase == "build"
                    and not implement_reminder_sent
                    and not implementation_started
                    and not self.options.explore_implement_handoff
                    and turns >= 3
                    and exploration_calls >= 4
                    and remaining >= 2
                ):
                    items.append(_text_item("user", BUILD_IMPLEMENT_REMINDER))
                    implement_reminder_sent = True
                    self.emit(
                        "build_implementation_reminder",
                        {
                            "session_index": index,
                            "turn": turns,
                            "exploration_calls": exploration_calls,
                        },
                    )
                if not wrapup_sent and remaining <= self.options.wrapup_turns and budget > 1:
                    items.append(
                        _text_item(
                            "user", wrapup_message(remaining, self.harness.wrapup_text(self.ctx))
                        )
                    )
                    wrapup_sent = True
                if self.harness_over:
                    ended_by = "timeout"
                    break
                if self.agent_s() > self.options.run_timeout_s:
                    ended_by = "timeout"
                    self.abort(
                        "ABORTED: timeout",
                        f"agent time limit: RUN_TIMEOUT_S {self.options.run_timeout_s} s",
                    )
                    break
                try:
                    active_tools = None
                    if handoff_requested and not handoff_complete:
                        active_tools = []  # text-only Explore handoff
                    elif handoff_active:
                        # After a verified API/service/repository vertical slice, give
                        # the agent one explicit review/finish checkpoint. A focused
                        # read can uncover missing behavior; following turns may
                        # patch again. Passing visible tests alone never claims done.
                        checkpoint_turn = completion_checkpoint_pending
                        allowed = (
                            {"finish"} if checkpoint_turn
                            else {"apply_patch", "finish"}
                        )
                        if patch_applied and not checkpoint_turn:
                            allowed.add("run_visible_tests")
                        # Generic shell runs allow unlimited cat/sed/tail exploration.
                        # Automatic syntax/tests still run through the guarded toolbox.
                        if post_handoff_reads[0] > 0:
                            allowed.add("read_file")
                        active_tools = [tool for tool in self.tools if tool["name"] in allowed]
                    response, reservation = self.call_model(items, tools=active_tools)
                    if handoff_active and completion_checkpoint_pending:
                        completion_checkpoint_pending = False
                    turns += 1
                    self.turns_total += 1
                    self.ctx.turn = turns
                    self.record_usage(response, reservation, index, turns, budget - turns)
                except CapExceeded as exc:
                    ended_by = "cap"
                    self.abort("ABORTED: cap", str(exc))
                    break
                except _ModelFailure as failure:
                    ended_by = "error"
                    self.fail(failure.message)
                    break
                if handoff_requested and not handoff_complete:
                    handoff_complete = True
                    plan = response.text.strip()
                    if not plan:
                        # Do not discard exploration when the model returns no plan.
                        items.extend(response.output_items)
                        items.append(_text_item("user", BUILD_CONTINUE_REMINDER))
                        continue
                    # Prioritize source files named in the plan, rather than the
                    # latest five (often irrelevant) discovery results. Focused
                    # reads use the ordinary guarded tool path, not host IO or shell.
                    excerpts = self.handoff_source_excerpts(plan, index, turns)
                    size = sum(len(output) for output in excerpts)
                    seen = set(excerpts)
                    for previous in reversed(items):
                        if previous.get("type") != "function_call_output":
                            continue
                        output = previous.get("output", "")
                        if not isinstance(output, str) or not output:
                            continue
                        clipped = output[:2000]
                        if clipped in seen or size + len(clipped) > 12500:
                            continue
                        excerpts.append(clipped)
                        seen.add(clipped)
                        size += len(clipped)
                        if len(excerpts) >= 6:
                            break
                    handoff_text = (
                        BUILD_HANDOFF_IMPLEMENT
                        + "\n\nExplore plan:\n" + plan[:7000]
                        + "\n\nPriority API/service/repository source and other context:\n"
                        + "\n\n".join(excerpts)
                    )
                    items = copy.deepcopy(initial_items)
                    items.append(_text_item("user", handoff_text))
                    handoff_active = True
                    text_only = 0
                    continue
                items.extend(response.output_items)
                calls = [i for i in response.output_items if i.get("type") == "function_call"]
                if not calls:
                    if (
                        handoff_active
                        and response.status == "incomplete"
                        and response.incomplete_reason == "max_output_tokens"
                    ):
                        items.append(_text_item("user", BUILD_HANDOFF_RETRY))
                    text_only += 1
                    # Build agents sometimes answer with prose after exploring code.
                    # Give one extra, action-oriented chance before ending the phase.
                    # Test keeps its original two-text-only limit. Both still honor
                    # the turn budget, timeout and cost caps.
                    no_tool_limit = 3 if phase == "build" else 2
                    if text_only >= no_tool_limit:
                        ended_by, self.claim = "no_tool_call", "none"
                        self.claims[phase] = "none"
                        break
                    reminder = (
                        BUILD_CONTINUE_REMINDER if phase == "build" and text_only == 2
                        else REMINDER
                    )
                    items.append(_text_item("user", reminder))
                    continue
                text_only = 0
                if phase == "build":
                    exploration_calls += sum(
                        call.get("name") in {"read_file", "list_dir", "search"}
                        for call in calls
                    )
                    if any(call.get("name") == "apply_patch" for call in calls):
                        implementation_started = True
                results: list[tuple[ToolCall | None, ToolResult]] = []
                end = self.process_calls(
                    calls,
                    items,
                    phase,
                    results=results,
                    exploration_quota=post_handoff_reads if handoff_active else None,
                    block_prepatch_run=handoff_active and not patch_applied,
                    block_handoff_shell=handoff_active,
                    require_production_first=(
                        handoff_active and not production_patch_applied
                    ),
                    require_validation=handoff_active and not validated_patch,
                )
                if end is not None:
                    ended_by = end
                    break
                if handoff_active and phase == "build":
                    rejected = [
                        outcome for call, outcome in results
                        if call is not None
                        and call.name == "apply_patch"
                        and not outcome.ok
                    ]
                    if rejected:
                        # A rejected syntax patch is already rolled back by the
                        # ToolBox. Format errors do not change the workspace.
                        # Refresh the CURRENT source after either failure, not the
                        # candidate snippets printed by the syntax precheck.
                        failures = [
                            (call, outcome)
                            for call, outcome in results
                            if call is not None
                            and call.name == "apply_patch"
                            and not outcome.ok
                        ]
                        last_failure = rejected[-1].output
                        syntax_rejected = "SYNTAX PRECHECK REJECTED" in last_failure
                        bad_format = (
                            "*** Replace All" in last_failure
                            or "unexpected line" in last_failure
                            or "lines of a new file start with" in last_failure
                        )
                        stale = [
                            call
                            for call, outcome in failures
                            if any(token in outcome.output.lower() for token in (
                                "hunk", "no change", "does not apply",
                            ))
                        ]
                        needs_refresh = syntax_rejected or bad_format or bool(stale)
                        refreshed = ""
                        if needs_refresh and patch_refresh_budget[0] > 0:
                            changed_paths = [
                                path
                                for call, _outcome in failures
                                for path in patch_paths(
                                    str(call.arguments.get("patch", ""))
                                )[0]
                            ]
                            refreshed = self.refresh_patch_context(
                                changed_paths, index, turns, patch_refresh_budget,
                            )
                            if refreshed and stale and not (syntax_rejected or bad_format):
                                items.append(_text_item(
                                    "user",
                                    "Patch context mismatch. Use these CURRENT file "
                                    "lines to make your next patch (not old context):\n"
                                    + refreshed,
                                ))
                        rejected_patches += len(rejected)
                        if rejected_patches >= 4:
                            self.claim_summary = (
                                "Four malformed or no-op patch attempts; last error: "
                                + last_failure[:300]
                            )
                            ended_by = "no_tool_call"
                            break
                        if syntax_rejected:
                            repair = (
                                "SYNTAX REPAIR: The failed patch was rolled back. "
                                "Do not patch the rejected candidate or copy its "
                                "bad indentation. Fix only the reported syntax error "
                                "against the CURRENT source using a small Update File "
                                "hunk. The tool's numbered error excerpt describes "
                                "the REJECTED candidate, not the workspace."
                            )
                        elif bad_format:
                            repair = (
                                "PATCH FORMAT ERROR: *** Replace All is unsupported. "
                                "Do not use *** Replace All, whole-file replacement, "
                                "or prose instead of a tool call. Submit exactly this "
                                "supported format with real existing source lines:\n"
                                "*** Begin Patch\n"
                                "*** Update File: app/repositories/issues.py\n"
                                "@@\n"
                                "-old line copied from CURRENT source\n"
                                "+corrected line\n"
                                "*** End Patch\n"
                                "For a different file, change the Update File path. "
                                "The rejected patch changed nothing."
                            )
                        else:
                            repair = (
                                "Send a REAL apply_patch tool call with a non-empty "
                                "*** Update File section and changes to the current file. "
                                "Do not put 'apply_patch' in prose, and do not submit "
                                "no-op or whitespace-only patches. If unsure, use a "
                                "remaining targeted read_file call."
                            )
                        if refreshed and (syntax_rejected or bad_format):
                            repair += (
                                "\nCURRENT workspace source (not the rejected patch):\n"
                                + refreshed
                            )
                        items.append(_text_item(
                            "user",
                            "Patch was rejected: " + last_failure[:1100] + "\n" + repair,
                        ))
                    patches = [
                        call for call, outcome in results
                        if call is not None
                        and call.name == "apply_patch"
                        and outcome.ok
                        and "REVERTED:" not in outcome.output
                    ]
                    if patches:
                        rejected_patches = 0
                        patch_applied = True
                        if any(
                            path != "tests"
                            and not path.startswith("tests/")
                            for patch in patches
                            for path in patch_paths(str(patch.arguments.get("patch", "")))[0]
                        ):
                            production_patch_applied = True
                        passed, detail = self.validate_build_patch(items, patches, index, turns)
                        self.emit(
                            "build_patch_validation",
                            {
                                "session_index": index,
                                "turn": turns,
                                "passed": passed,
                                "detail": detail[:500],
                                "patch_files": sorted(
                                    {
                                        path
                                        for patch in patches
                                        for path in patch_paths(
                                            str(patch.arguments.get("patch", ""))
                                        )[0]
                                    }
                                ),
                            },
                        )
                        # Always refresh the changed source after a successful
                        # patch, including when validation failed. The next patch
                        # must use the post-edit file, not pre-edit excerpts.
                        if patch_refresh_budget[0] > 0:
                            refreshed = self.refresh_patch_context(
                                [
                                    path for patch in patches
                                    for path in patch_paths(
                                        str(patch.arguments.get("patch", ""))
                                    )[0]
                                ],
                                index, turns, patch_refresh_budget,
                            )
                            if refreshed:
                                items.append(_text_item(
                                    "user",
                                    "Updated source after patch (current workspace):\n"
                                    + refreshed,
                                ))
                        if passed:
                            validated_patch = True
                            for patch in patches:
                                for path in patch_paths(
                                    str(patch.arguments.get("patch", ""))
                                )[0]:
                                    for layer in ("api", "services", "repositories"):
                                        if (
                                            path.startswith(f"app/{layer}/")
                                            and path.endswith(".py")
                                        ):
                                            validated_layers.add(layer)
                            if (
                                not completion_checkpoint_sent
                                and validated_layers == {"api", "services", "repositories"}
                            ):
                                completion_checkpoint_sent = True
                                completion_checkpoint_pending = True
                                self.emit(
                                    "build_completion_checkpoint",
                                    {"session_index": index, "turn": turns,
                                     "validated_layers": sorted(validated_layers)},
                                )
                                items.append(_text_item(
                                    "user",
                                    "COMPLETION CHECKPOINT: API, services and repositories "
                                    "have each passed automatic syntax and visible tests. "
                                    "Do not create probe files or speculative patches. "
                                    "Compare the implementation with the ticket, including "
                                    "tenant isolation, 404/422, archived/deleted rows, "
                                    "literal search and cursor pagination. "
                                    "On your NEXT turn choose finish(claim='done', summary="
                                    "'implemented and validated ...') ONLY if all requirements "
                                    "are met, or use one focused read_file to investigate a "
                                    "specific missing requirement. If blocked, finish "
                                    "claim='not_done' with the remaining gap. "
                                    "A successful test alone is not sufficient for done.",
                                ))
                            items.append(
                                _text_item(
                                    "user",
                                    "Automatic syntax and visible tests passed, but this is "
                                    "not proof that the ticket is complete. Compare the "
                                    "implementation against the remaining API behavior, "
                                    "tenant-isolation, pagination and error requirements. "
                                    "If complete, call finish(claim='done') with evidence; "
                                    "otherwise use targeted read_file (if available) and "
                                    "apply_patch only for missing functionality. Do not "
                                    "resume broad exploration.",
                                )
                            )
                        else:
                            validated_patch = False
                            failed_validations += 1
                            if failed_validations > 2:
                                self.claim_summary = (
                                    "Automatic validation failed after three patch attempts: "
                                    + detail[:300]
                                )
                                ended_by = "no_tool_call"
                                break
                            items.append(
                                _text_item(
                                    "user",
                                    BUILD_HANDOFF_REPAIR
                                    + "\n\nFailure (first traceback preferred):\n"
                                    + detail[:10000],
                                )
                            )
        result = SessionResult(
            index=index,
            phase=phase,
            turns=turns,
            ended_by=ended_by,  # type: ignore[arg-type]
            start_sha=start_sha,
            end_sha=git.head_sha(self.spec.workspace),
            start_tree=start_tree,
            end_tree=self.snapshot(),
        )
        self.harness_work("session end", lambda: self.harness.on_session_end(self.ctx, result), [])
        return result

    def handoff_source_excerpts(
        self, plan: str, index: int, turn: int
    ) -> list[str]:
        """Fetch up to three plan-named source files through the normal guarded tools.

        Only API/service/repository Python modules are eligible for automatic reads.
        The agent may still use six focused read_file calls after handoff.
        """
        matches = re.findall(
            r"(?<![\w./-])app/(?:api|services|repositories)/[A-Za-z_][\w-]*\.py",
            plan,
        )
        selected: list[str] = []
        for layer in ("api", "services", "repositories"):
            for path in matches:
                if path.startswith(f"app/{layer}/") and path not in selected:
                    selected.append(path)
                    break
        excerpts: list[str] = []
        for number, path in enumerate(selected):
            call_id = f"handoff_source_{index}_{turn}_{number}"
            call = {
                "type": "function_call",
                "call_id": call_id,
                "name": "read_file",
                "arguments": json.dumps(
                    {"path": path, "start_line": 1, "max_lines": 180}
                ),
            }
            outputs: list[tuple[ToolCall | None, ToolResult]] = []
            # Do not splice unmatched tool-call/result pairs into the fresh
            # model transcript. Give the agent only the successful source text.
            self.process_calls([call], [], "build", results=outputs)
            result = outputs[0][1]
            if result.ok:
                excerpts.append(result.output[:3200])
        return excerpts

    def refresh_patch_context(
        self,
        paths: list[str],
        index: int,
        turn: int,
        budget: list[int],
    ) -> str:
        """Refresh at most three changed Python files via the guarded read_file tool.

        A global per-session budget prevents repeated failures from flooding the
        transcript. This is distinct from the agent's six explicit reads.
        """
        if budget[0] <= 0:
            return ""
        budget[0] -= 1
        excerpts: list[str] = []
        seen: set[str] = set()
        for number, path in enumerate(paths):
            if (
                path in seen
                or not path.endswith(".py")
                or not path.startswith("app/")
                or len(excerpts) >= 3
            ):
                continue
            seen.add(path)
            call = {
                "type": "function_call",
                "call_id": f"patch_refresh_{index}_{turn}_{number}",
                "name": "read_file",
                "arguments": json.dumps({
                    "path": path, "start_line": 1, "max_lines": 120,
                }),
            }
            outcomes: list[tuple[ToolCall | None, ToolResult]] = []
            # Keep synthetic tool calls out of the model transcript, while
            # enforcing workspace path safety and ordinary tool checks.
            self.process_calls([call], [], "build", results=outcomes)
            outcome = outcomes[0][1]
            if outcome.ok:
                excerpts.append(outcome.output[:2500])
        return "\n\n".join(excerpts)

    def process_calls(
        self,
        calls: list[dict[str, Any]],
        items: list[dict[str, Any]],
        phase: Phase,
        *,
        results: list[tuple[ToolCall | None, ToolResult]] | None = None,
        exploration_quota: list[int] | None = None,
        block_prepatch_run: bool = False,
        block_handoff_shell: bool = False,
        require_production_first: bool = False,
        require_validation: bool = False,
    ) -> str | None:
        end: str | None = None
        for item in calls:
            call, problem = self.parse_call(item)
            call_id = str(item.get("call_id") or item.get("id") or "call_unknown")
            name = str(item.get("name", ""))
            self.emit(
                "tool_call",
                {"call_id": call_id, "name": name, "target": _target(call) if call else ""},
            )
            refusal = self._ended_refusal(end)
            if refusal is not None:
                # The run or session ended earlier in this response (harness time limit, an
                # accepted finish): nothing more runs unchecked, and every call still gets a
                # result so the transcript stays well formed.
                result = ToolResult(call_id=call_id, ok=False, output=refusal)
            elif call is None:
                result = ToolResult(call_id=call_id, ok=False, output=problem)
            elif (
                require_production_first
                and call.name == "apply_patch"
                and (paths := patch_paths(str(call.arguments.get("patch", "")))[0])
                and all(path.startswith("tests/") for path in paths)
            ):
                result = ToolResult(
                    call_id=call_id,
                    ok=False,
                    output=(
                        "Build requires a real production implementation before test-only "
                        "patches. Apply changes to the API, service, or repository code "
                        "first; then add or update tests. Do not create probe tests."
                    ),
                )
            elif block_handoff_shell and call.name == "run":
                result = ToolResult(
                    call_id=call_id,
                    ok=False,
                    output=(
                        "No shell commands in the Implement handoff: use apply_patch, "
                        "remaining read_file calls, or finish. Syntax and visible "
                        "tests run automatically after patches."
                    ),
                )
            elif block_prepatch_run and call.name in {"run", "run_visible_tests"}:
                result = ToolResult(
                    call_id=call_id,
                    ok=False,
                    output=(
                        "Implement stage: shell commands and tests are unavailable "
                        "until an apply_patch succeeds; use the six permitted "
                        "read_file calls if necessary, then apply_patch or finish not_done."
                    ),
                )
            elif (
                exploration_quota is not None
                and call.name in {"read_file", "list_dir", "search"}
                and (call.name != "read_file" or exploration_quota[0] <= 0)
            ):
                result = ToolResult(
                    call_id=call_id,
                    ok=False,
                    output="Explore handoff read limit reached; apply_patch or finish not_done.",
                )
            elif (
                call.name == "finish"
                and require_validation
                and call.arguments.get("claim") == "done"
            ):
                result = ToolResult(
                    call_id=call_id,
                    ok=False,
                    output="Cannot claim done before a patch passes automatic validation.",
                )
            elif call.name == "finish":
                result, end = self.handle_finish(call, phase)
            else:
                if exploration_quota is not None and call.name == "read_file":
                    exploration_quota[0] -= 1
                with self.tracer.child(f"tool:{call.name}", "tool", target=_target(call)):
                    result = self.toolbox.execute(call)
                check = partial(self.harness.after_tool, self.ctx, call, result)
                decisions = self.harness_work("tool check", check, [])
                notes = [d.message for d in decisions if d.kind in ("block", "revert")]
                if notes:  # the agent must see why its change was undone
                    reverted = "\n".join(f"REVERTED: {m}" for m in notes)
                    result = result.model_copy(update={"output": f"{result.output}\n{reverted}"})
            self.emit(
                "tool_result",
                {
                    "call_id": call_id,
                    "ok": result.ok,
                    "exit_code": result.exit_code,
                    "duration_ms": result.duration_ms,
                    "files_changed": result.files_changed,
                    "output_excerpt": result.output[:500],
                },
            )
            items.append(
                {"type": "function_call_output", "call_id": call_id, "output": result.output}
            )
            if results is not None:
                results.append((call, result))
        return end

    def validate_build_patch(
        self,
        items: list[dict[str, Any]],
        patches: list[ToolCall],
        index: int,
        turn: int,
    ) -> tuple[bool, str]:
        """Run guarded syntax and visible-test checks; replay their paired tool results."""
        paths: set[str] = set()
        for patch in patches:
            paths.update(patch_paths(str(patch.arguments.get("patch", "")))[0])
        python_files = sorted(path for path in paths if path.endswith(".py"))
        checks: list[tuple[str, dict[str, Any]]] = []
        if python_files:
            command = "python -m py_compile " + " ".join(
                shlex.quote(path) for path in python_files
            )
            checks.append(("run", {"command": command}))
        checks.append(("run_visible_tests", {}))
        for number, (name, arguments) in enumerate(checks):
            call_id = f"auto_validate_{index}_{turn}_{number}"
            item = {
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": json.dumps(arguments),
            }
            items.append(item)
            results: list[tuple[ToolCall | None, ToolResult]] = []
            self.process_calls([item], items, "build", results=results)
            outcome = results[0][1]
            if not outcome.ok:
                detail = f"{name}: {outcome.output}"
                if name == "run_visible_tests":
                    # The ordinary pytest tool intentionally reports only a
                    # compact failure list. On failure, rerun with -x so Repair
                    # receives the first actual traceback rather than 22
                    # truncated one-line failures. This is Runner-owned and
                    # never exposes unrestricted shell access to the agent.
                    first_failure = {
                        "type": "function_call",
                        "call_id": f"auto_diagnose_{index}_{turn}",
                        "name": "run",
                        "arguments": json.dumps({
                            "command": (
                                "python -m pytest "
                                + shlex.quote(self.spec.visible_tests_dir)
                                + " -x -q --tb=long --no-header "
                                "-p no:cacheprovider"
                            ),
                        }),
                    }
                    items.append(first_failure)
                    diagnosis: list[tuple[ToolCall | None, ToolResult]] = []
                    self.process_calls(
                        [first_failure], items, "build", results=diagnosis
                    )
                    if diagnosis and diagnosis[0][1].output:
                        detail += (
                            "\n\nFirst failure traceback (diagnostic run):\n"
                            + diagnosis[0][1].output[:8000]
                        )
                return False, detail
        return True, "Python syntax and visible tests passed"

    def _ended_refusal(self, end: str | None) -> str | None:
        """The tool result for a call that comes after the run or session ended in the same
        model response; None while the call may run."""
        if self.harness_over:
            return f"Refused, not run: the run ended ({self.abort_reason})."
        if self.status != "completed":
            return f"Refused, not run: the run ended ({self.abort_reason or self.status})."
        if end is not None:
            return f"Refused, not run: the session ended earlier in this response ({end})."
        return None

    # -- phases --------------------------------------------------------------------------------

    def _run_phases(self, phase_shas: dict[Phase, tuple[str, str]]) -> str | None:
        trace_url: str | None = None
        tags = [self.spec.arm, *self.options.tags]
        with self.tracer.agent_run("agent_run", self.spec.public_dict(), tags=tags) as root:
            trace_url = self.tracer.url(root)
            if trace_url:
                self.emit("trace_link", {"url": trace_url, "kind": "agent"})
            self.harness_work("workspace preparation", self._prepare, None)
            session_index = 0
            for phase in self.spec.phases:
                if self.status != "completed":
                    break
                # The test prompt assumes the implementation is available.
                # A failed/unclaimed build is not a valid handoff to that phase.
                # Standalone test-only runs remain supported.
                if (
                    phase == "test"
                    and "build" in self.claims
                    and self.claims["build"] != "done"
                ):
                    break
                self.ctx.phase = phase
                self.claims[phase] = "none"
                phase_start = git.head_sha(self.spec.workspace)
                budgets = (
                    self.spec.session_budget if phase == "build" else [self.spec.test_phase_turns]
                )
                with self.tracer.child(f"phase:{phase}", "chain", session_count=len(budgets)):
                    for position, budget in enumerate(budgets):
                        session_index += 1
                        if position > 0:
                            self.emit(
                                "session_resume",
                                {
                                    "session_index": session_index,
                                    "start_sha": git.head_sha(self.spec.workspace),
                                    "prefix_blocks": ["core", *sorted(self.harness.names)],
                                },
                            )
                        result = self.run_session(phase, session_index, budget, position > 0)
                        self.sessions.append(result)
                        if not _next_session_runs(phase, result.ended_by):
                            break
                        if position < len(budgets) - 1:
                            self.emit(
                                "session_stop",
                                {
                                    "session_index": session_index,
                                    "ended_by": result.ended_by,
                                    "end_sha": result.end_sha,
                                    "handoff_path": self._handoff_path(),
                                },
                            )
                    self.harness_work("phase end", lambda: self.harness.on_phase_end(self.ctx), [])
                phase_shas[phase] = (phase_start, git.head_sha(self.spec.workspace))
            if trace_url is None:  # the link lookup can fail transiently; try once more
                trace_url = self.tracer.url(root)
                if trace_url:
                    self.emit("trace_link", {"url": trace_url, "kind": "agent"})
            root.set_outputs({"status": self.status, "claim": self.claim})
        return trace_url

    def _prepare(self) -> None:
        self.harness.prepare_workspace(self.ctx)  # includes the verify layer's gate baseline
        self._commit_harness_setup()

    def _commit_harness_setup(self) -> None:
        """Commit the files the layers placed (AGENTS.md, progress.md, feature_list.json, ...) in
        the sandbox, and diff the harness arm against that commit, so setup files never count as
        the arm's work. The bare arm has no layers: no commit, diff against the checkpoint."""
        if not self.harness.layers:
            return
        status = self.sandbox.exec("git status --porcelain", self.options.tool_timeout_s)
        if status.exit_code == 0 and status.output.strip():  # layers may have committed already
            self.sandbox.exec(SETUP_COMMIT, self.options.tool_timeout_s)
        setup_sha = git.head_sha(self.spec.workspace)
        if setup_sha:
            self.diff_base = setup_sha
            self.ctx.state["harness.setup_sha"] = setup_sha

    def _handoff_path(self) -> str | None:
        value = self.ctx.state.get("state.handoff_path")
        return str(value) if value else None

    def run(self) -> AgentRunResult:
        self.emit(
            "run_start",
            {"spec": self.spec.public_dict(), "policy_summary": self.options.policy_summary},
        )
        base_sha = ""
        phase_shas: dict[Phase, tuple[str, str]] = {}
        trace_url: str | None = None
        try:
            base_sha = git.initial_sha(self.spec.workspace)
            trace_url = self._run_phases(phase_shas)
        except Exception as exc:  # noqa: BLE001 - the run always ends with a result and run_end
            self.fail(f"internal error: {type(exc).__name__}")
        diff_out = self.options.diff_path or (self.spec.workspace.parent / "diff.patch")
        diff_path = None
        try:
            diff_path = git.write_diff(self.spec.workspace, self.diff_base or base_sha, diff_out)
        except Exception as exc:  # noqa: BLE001
            self.error = self.error or f"diff failed: {type(exc).__name__}"
        total_s = self.options.clock() - self.started
        wall_s = round(total_s, 3)
        result = AgentRunResult(
            run_id=self.spec.run_id,
            arm=self.spec.arm,
            status=self.status,
            claim=self.claim,
            claim_summary=self.claim_summary,
            claims=self.claims,
            sessions=self.sessions,
            phase_shas=phase_shas,
            diff_path=diff_path,
            cost_usd=round(self.scope.spent_usd, 6),
            turns_total=self.turns_total,
            wall_s=wall_s,
            agent_wall_s=round(total_s - self.harness_s, 3),
            harness_wall_s=round(self.harness_s, 3),
            trace_url=trace_url,
            error=self.error,
            abort_reason=self.abort_reason,
        )
        self.emit(
            "run_end",
            {
                "status": self.status,
                "claim": self.claim,
                "cost_usd": result.cost_usd,
                "turns_total": self.turns_total,
                "wall_s": wall_s,
            },
        )
        return result


def run_agent(
    spec: AgentRunSpec,
    harness: Harness,
    sandbox: Sandbox,
    bus: EventBus,
    cost: CostTracker,
    tracer: Tracer,
    client: ModelClient,
    options: RunOptions | None = None,
) -> AgentRunResult:
    """Run one arm on one task. Always emits run_start and run_end, even on caps and errors."""
    return _Run(spec, harness, sandbox, bus, cost, tracer, client, options or RunOptions()).run()
