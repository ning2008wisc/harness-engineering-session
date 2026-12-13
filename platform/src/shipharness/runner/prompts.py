"""Prompt text shared by both arms. Byte-stable: it is part of the cached prompt prefix.

Harness layers add their own blocks after this text; nothing here mentions the harness.
"""

from __future__ import annotations

from shipharness.runner.models import TEAMTRACK_VISIBLE_TESTS

CORE_SYSTEM_PROMPT = """\
You are a software engineer working on a ticket in a git repository. The repository is your \
working directory. You work only through the tools provided.

Tools:
- list_dir, read_file, search: explore the repository.
- apply_patch: change files with a patch ('*** Begin Patch' with *** Add File, \
*** Update File and *** Delete File sections, or a unified diff).
- run: run a shell command in the repository. There is no network access; all dependencies are \
already installed.
- run_visible_tests: run the repository's visible test suite in tests/visible.
- finish: end the current phase. Call finish with claim="done" when the phase's work is complete, \
or claim="not_done" if you stop without completing it. Include a short summary of what you did and \
how you checked it.

Work in small steps. Read the relevant code before changing it. Run the tests that cover your \
change. Commit your work to git with descriptive messages when it is in a good state."""

BUILD_PHASE = (
    "Phase: build. Implement the ticket below in this repository; this is an implementation "
    "task, not an audit of whether the feature already exists. Start by reading the ticket, "
    "the applicable repository instructions, and the smallest set of source files needed "
    "to locate the API, service, and repository changes. Once you know what is missing, "
    "call apply_patch to implement a minimal, tenant-safe vertical slice. Do not repeatedly "
    "check the same missing route or postpone the first patch for exhaustive exploration. "
    "Then run relevant visible tests, fix defects, and call finish with claim='done' only "
    "when the work is complete. If a necessary fact is missing, read that specific file; "
    "if blocked, call finish with claim='not_done' and explain the blocker."
)

TEST_PHASE = (
    "Phase: test. The feature from the ticket below is implemented. Write tests for it as new test "
    "files under tests/visible/. When the tests are written and pass, call finish with "
    'claim="done".'
)

NEUTRAL_WRAPUP = "This session is ending soon."

NEUTRAL_RESUME = "A previous session worked on this ticket and was stopped."

REMINDER = "Call a tool, or call finish to end this phase."

BUILD_IMPLEMENT_REMINDER = (
    "Build implementation checkpoint: several exploration calls have already been made, "
    "but there is no apply_patch attempt in this session. The goal is to IMPLEMENT the "
    "ticket, not to prove repeatedly that a route or feature is missing. Use what you "
    "have learned about the API, service, and repository to make the smallest tenant-safe "
    "code change with apply_patch now. If one exact detail blocks a safe patch, perform "
    "one focused read before implementing. Do not claim success without changes and tests; "
    "if blocked, call finish with claim='not_done' and explain the blocker."
)

BUILD_HANDOFF_PLAN = (
    "Exploration checkpoint. Do NOT call tools in this turn. Write a concise, actionable "
    "implementation handoff using what you already learned: exact files, API/service/repository "
    "edits, tenant isolation, pagination, first patch, and any missing fact. "
    "Write the plan now, without claiming the feature is done."
)

BUILD_HANDOFF_IMPLEMENT = (
    "Implementation stage: exploration has finished. Use the plan and source excerpts below "
    "to implement a minimal tenant-safe vertical slice with apply_patch. Do not repeat broad "
    "discovery. If a critical fact is missing, read only that specific file (six reads maximum). "
    "Call apply_patch as a tool, not as prose. Provide a non-empty patch that changes "
    "real source lines; do not send no-op patches or unrelated edits to database models. "
    "Build production code first (API, service and repository), then add tests; "
    "never create placeholder or probe test files to discover file existence. "
    "For existing files use *** Update File:, not *** Add File:. Never use both for one path. "
    "The shell tool 'run' is unavailable throughout Implement and Repair; "
    "do not use cat/sed/tail substitutes for read_file. "
    "Syntax and visible tests run automatically after each successful patch. "
    "After a patch, the harness supplies fresh bounded source excerpts from "
    "the modified files. Use those current lines for any follow-up patch; never "
    "reuse stale hunk context. After each patch, review the remaining ticket requirements, including "
    "tenant isolation, filters, pagination and error behavior. Automatic tests "
    "are necessary but not sufficient; if the feature is complete, finish done "
    "with a concise implementation and verification summary; otherwise apply "
    "a focused repair. Never claim done merely because syntax checks pass."
)

BUILD_HANDOFF_RETRY = (
    "The previous implementation response exhausted the output token budget without a tool "
    "call. Do not spend another entire response thinking. Use apply_patch to implement the "
    "smallest safe change, or finish with claim='not_done' if blocked."
)

BUILD_HANDOFF_REPAIR = (
    "An automatic syntax or visible-test check failed. Repair the concrete failure using "
    "apply_patch; preserve tenant isolation and the required API behavior. The existing "
    "changes remain in the workspace, so make an incremental correction, not a fresh patch. "
    "Two repair attempts are allowed before this session stops."
)

BUILD_CONTINUE_REMINDER = (
    "The build phase is not complete, and there is still a turn available. "
    "Do not stop at a text-only planning response. If you have enough context, "
    "use apply_patch to make the smallest safe implementation and then run a relevant test. "
    "If you need essential information, call the specific read/search tool for it. "
    "Otherwise call finish with claim='not_done' and explain the blocker. "
    "Continue through a tool call, not prose alone."
)


def core_system_prompt(visible_tests_dir: str = TEAMTRACK_VISIBLE_TESTS) -> str:
    """CORE_SYSTEM_PROMPT naming the visible-test directory of the run (unchanged for
    tests/visible)."""
    old = f"visible test suite in {TEAMTRACK_VISIBLE_TESTS}."
    return CORE_SYSTEM_PROMPT.replace(old, f"visible test suite in {visible_tests_dir}.")


def phase_prompt_for_test(visible_tests_dir: str = TEAMTRACK_VISIBLE_TESTS) -> str:
    """TEST_PHASE naming the visible-test directory of the run (unchanged for
    tests/visible)."""
    old = f"files under {TEAMTRACK_VISIBLE_TESTS}/."
    return TEST_PHASE.replace(old, f"files under {visible_tests_dir}/.")


def wrapup_message(turns_left: int, harness_text: str | None) -> str:
    text = f"{NEUTRAL_WRAPUP} Turns left in this session: {turns_left}."
    return f"{text}\n\n{harness_text}" if harness_text else text
