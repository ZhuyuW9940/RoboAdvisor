"""
tests/test_slot_counter_logic.py

Verifies per-slot attempt counter behaviour in RoboAdvisorChat.

Must be run TWICE:
  1. On bug code  → T1, T3, T4 fail  (proves tests catch the bug)
  2. On fix code  → all 4 tests pass

LLM responses are fully mocked; run_chat_loop's real counter logic executes.
"""

import io, sys, os
from contextlib import redirect_stdout
from itertools import chain, repeat
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.client_profiler import RoboAdvisorChat, SLOT_KEYS


# ── Mock infrastructure ───────────────────────────────────────────────────────

FALLBACK_COMPLETE = (
    "[PROFILE COMPLETE]\n\n"
    "PROFILE_SUMMARY:\n"
    "- primary_goal: retirement\n"
    "- time_horizon: 25 years\n"
    "- capital_and_contributions: $50,000 initial / $800 monthly\n"
    "- risk_tolerance: [DEFAULT_ASSUMED] client unable to specify after 3 attempts\n"
    "- liquidity_needs: [DEFAULT_ASSUMED] client unable to specify after 3 attempts\n"
)


def _slots_resp(collected: dict) -> str:
    """Return a fake SLOTS_STATUS LLM response."""
    lines = [
        f"- {k}: {collected[k]}" if k in collected else f"- {k}: MISSING"
        for k in SLOT_KEYS
    ]
    return "QUESTION: Next question.\n\nSLOTS_STATUS:\n" + "\n".join(lines)


class _LLMMock:
    """
    Scripted LLM mock.

    Returns FALLBACK_COMPLETE when:
      • An exhausted-slot [SYSTEM] nudge appears within the last 4 messages
        (the nudge sits at messages[-2] after the loop re-calls input()).
      • An all-collected [SYSTEM] nudge is the last message.
      • The scripted queue is empty.
    Otherwise pops the next scripted response.
    """

    def __init__(self, scripted: list[str]) -> None:
        self._queue = list(scripted)

    def call(self, messages: list[dict]) -> str:
        recent = [m.get("content", "") for m in messages[-4:]]
        if any("[SYSTEM] The client has been unable to specify" in c for c in recent):
            return FALLBACK_COMPLETE
        if messages and "[SYSTEM] All 5 slots" in messages[-1].get("content", ""):
            return FALLBACK_COMPLETE
        return self._queue.pop(0) if self._queue else FALLBACK_COMPLETE


def _run(scripted: list[str], inputs: list[str]) -> RoboAdvisorChat:
    """
    Spin up a RoboAdvisorChat, run run_chat_loop with mocked LLM + input,
    suppress all print output, and return the instance for state inspection.
    """
    chat = RoboAdvisorChat()
    mock_llm = _LLMMock(scripted)
    inp = chain(inputs, repeat("exit"))

    with (
        patch("src.agents.client_profiler.llm", mock_llm),
        patch("builtins.input", lambda _: next(inp)),
        redirect_stdout(io.StringIO()),
    ):
        chat.run_chat_loop()

    return chat


# ── T1 ────────────────────────────────────────────────────────────────────────

def test_T1_unasked_slots_not_incremented():
    """
    Three turns each clearly answering one slot.
    risk_tolerance and liquidity_needs are never asked ambiguously
    → their slot_attempts must remain 0.

    BUG: counter fires for ALL None slots each turn;
         by turn 3 both unasked slots hit MAX_ATTEMPTS and get force-filled.
    FIX: only the current-focus slot (first uncollected) is counted.
    """
    scripted = [
        _slots_resp({"primary_goal": "retirement"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000 / $800/month"}),
        # fix-code path: agent properly asks the remaining two
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000 / $800/month",
                     "risk_tolerance": "hold and wait"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000 / $800/month",
                     "risk_tolerance": "hold and wait",
                     "liquidity_needs": "no short-term needs"}),
    ]
    chat = _run(scripted, ["retirement", "20 years", "$50k", "hold and wait", "no needs"])

    assert chat.slot_attempts["risk_tolerance"] == 0, (
        f"BUG DETECTED — risk_tolerance.slot_attempts="
        f"{chat.slot_attempts['risk_tolerance']} (expected 0). "
        "Counter incremented for a slot that was never asked."
    )
    assert chat.slot_attempts["liquidity_needs"] == 0, (
        f"BUG DETECTED — liquidity_needs.slot_attempts="
        f"{chat.slot_attempts['liquidity_needs']} (expected 0). "
        "Counter incremented for a slot that was never asked."
    )


# ── T2 ────────────────────────────────────────────────────────────────────────

def test_T2_only_asked_slot_incremented():
    """
    First 3 slots answered clearly; risk_tolerance is uncertain 3 times.
    Only risk_tolerance should accumulate 3 attempts;
    liquidity_needs (never asked) must stay at 0.

    BUG: background accumulation already drives risk AND liquidity to 3
         before the uncertain-answer turns are even reached.
    FIX: liquidity_needs stays 0 because it was never the current-focus.
    """
    scripted = [
        _slots_resp({"primary_goal": "retirement"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000"}),
        # risk_tolerance answered with pure uncertainty phrases → _UNCERTAIN_RE fullmatch → None
        # (use standalone phrases only; compound phrases like "maybe hold" are now
        # correctly collected as real values under the fullmatch fix)
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000",
                     "risk_tolerance": "I'm not sure"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000",
                     "risk_tolerance": "not sure"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000",
                     "risk_tolerance": "dunno"}),
    ]
    chat = _run(
        scripted,
        ["retirement", "20 years", "$50k", "I'm not sure", "maybe", "dunno"],
    )

    assert chat.slot_attempts["liquidity_needs"] == 0, (
        f"BUG DETECTED — liquidity_needs.slot_attempts="
        f"{chat.slot_attempts['liquidity_needs']} (expected 0). "
        "Counter fired for a slot that was never the focus."
    )


# ── T3 ────────────────────────────────────────────────────────────────────────

def test_T3_no_premature_default_after_clear_answers():
    """
    Reproduces the original bug scenario exactly.
    User answers the first 3 slots clearly; risk_tolerance and
    liquidity_needs must NOT appear in forced_defaults — they have not
    been asked yet.

    BUG: both slots get force-filled as [DEFAULT_ASSUMED] after turn 3
         because their counters hit MAX_ATTEMPTS via background accumulation.
    FIX: agent asks them normally after turn 3 and they are answered.
    """
    scripted = [
        _slots_resp({"primary_goal": "retirement"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000"}),
        # fix-code path: proper subsequent questions
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000",
                     "risk_tolerance": "hold and wait"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000",
                     "risk_tolerance": "hold and wait",
                     "liquidity_needs": "no needs"}),
    ]
    chat = _run(scripted, ["retirement", "20 years", "$50k", "hold and wait", "no needs"])

    assert "risk_tolerance" not in chat.forced_defaults, (
        "BUG DETECTED — risk_tolerance was force-filled as [DEFAULT_ASSUMED] "
        "after 3 turns collecting OTHER slots. It was never actually asked."
    )
    assert "liquidity_needs" not in chat.forced_defaults, (
        "BUG DETECTED — liquidity_needs was force-filled as [DEFAULT_ASSUMED] "
        "after 3 turns collecting OTHER slots. It was never actually asked."
    )


# ── T4 ────────────────────────────────────────────────────────────────────────

def test_T4_out_of_order_llm_no_spurious_counts():
    """
    LLM violates the ordering rule: collects primary_goal on turn 1,
    then jumps ahead to collect liquidity_needs on turn 2
    (skipping time_horizon, capital, risk_tolerance).

    Counter must only fire for the first-uncollected slot in SLOT_KEYS order
    (current_focus). capital_and_contributions and risk_tolerance are behind
    the current focus and must NEVER be counted.

    BUG: all None slots accumulate counts; capital and risk both reach 3
         and get prematurely force-filled.
    FIX: only current_focus (time_horizon on turn 2) may be counted;
         capital and risk stay at 0.
    """
    scripted = [
        # Turn 1: primary_goal collected
        _slots_resp({"primary_goal": "retirement"}),
        # Turn 2: LLM jumps ahead — collects liquidity_needs, skips middle 3
        _slots_resp({"primary_goal": "retirement",
                     "liquidity_needs": "no short-term needs"}),
        # Turn 3 onward: collect the remaining slots in order
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "liquidity_needs": "no short-term needs"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000",
                     "liquidity_needs": "no short-term needs"}),
        _slots_resp({"primary_goal": "retirement", "time_horizon": "20 years",
                     "capital_and_contributions": "$50,000",
                     "risk_tolerance": "hold steady",
                     "liquidity_needs": "no short-term needs"}),
    ]
    chat = _run(
        scripted,
        ["retirement", "no short-term needs", "20 years", "$50k", "hold steady"],
    )

    assert chat.slot_attempts["capital_and_contributions"] == 0, (
        f"BUG DETECTED — capital_and_contributions.slot_attempts="
        f"{chat.slot_attempts['capital_and_contributions']} (expected 0). "
        "LLM jumped past this slot; it was never the current_focus."
    )
    assert chat.slot_attempts["risk_tolerance"] == 0, (
        f"BUG DETECTED — risk_tolerance.slot_attempts="
        f"{chat.slot_attempts['risk_tolerance']} (expected 0). "
        "LLM jumped past this slot; it was never the current_focus."
    )
