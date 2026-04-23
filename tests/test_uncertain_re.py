"""
tests/test_uncertain_re.py

Verifies _UNCERTAIN_RE scoping behaviour in _parse_slots.

Run order (iron rule: fail first, then fix):
  1. On bug code  → T_regex_1 fails  (proves over-matching exists)
  2. On fix code  → T_regex_1 + T_regex_2 both pass

T_regex_3 re-runs the counter-logic tests to confirm the slot_attempts
fix (Option B) is not disturbed by the regex change.
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.client_profiler import _parse_slots


# ── helpers ──────────────────────────────────────────────────────────────────

def _slots_block(slot_key: str, value: str) -> str:
    """Minimal SLOTS_STATUS block for one slot."""
    return f"QUESTION: Next question.\n\nSLOTS_STATUS:\n- {slot_key}: {value}\n"


# ── T_regex_1 — hedge words inside a real value must NOT be rejected ─────────

def test_Tr1_probably_with_amount():
    """
    'probably $1,000/month' — LLM paraphrase of a clear user answer.
    Must be collected as a string, not treated as uncertainty.

    BUG: _UNCERTAIN_RE.search() fires on 'probably' → slot set to None
    FIX: fullmatch() only triggers when the ENTIRE value is a hedge phrase
    """
    slots = _parse_slots(_slots_block("capital_and_contributions", "probably $1,000/month"))
    assert slots["capital_and_contributions"] is not None, (
        "BUG DETECTED — 'probably $1,000/month' was rejected as uncertain. "
        "_UNCERTAIN_RE.search() matched 'probably' inside a real dollar amount."
    )


def test_Tr1_maybe_with_years():
    """
    'maybe 25 years' — LLM paraphrase of a stated horizon.
    Must be collected.

    BUG: 'maybe' triggers search() → None
    FIX: fullmatch() sees 'maybe 25 years' != just 'maybe' → passes
    """
    slots = _parse_slots(_slots_block("time_horizon", "maybe 25 years"))
    assert slots["time_horizon"] is not None, (
        "BUG DETECTED — 'maybe 25 years' was rejected as uncertain. "
        "_UNCERTAIN_RE.search() matched 'maybe' inside a real horizon."
    )


def test_Tr1_uncertain_as_modifier_in_risk():
    """
    'moderate — can tolerate some uncertainty' — legitimate risk description.
    The word 'uncertainty' here is a financial term, not a hedge.
    """
    slots = _parse_slots(_slots_block("risk_tolerance", "moderate — can tolerate some uncertainty"))
    assert slots["risk_tolerance"] is not None, (
        "BUG DETECTED — 'moderate — can tolerate some uncertainty' was rejected. "
        "'uncertainty' appearing as a financial descriptor should not trigger uncertainty guardrail."
    )


def test_Tr1_probably_earlier_goal():
    """'retirement, probably earlier' — a stated goal with a soft modifier."""
    slots = _parse_slots(_slots_block("primary_goal", "retirement, probably earlier"))
    assert slots["primary_goal"] is not None, (
        "BUG DETECTED — 'retirement, probably earlier' was rejected as uncertain."
    )


# ── T_regex_2 — pure uncertainty phrases MUST still be rejected ──────────────

def test_Tr2_not_sure():
    slots = _parse_slots(_slots_block("risk_tolerance", "not sure"))
    assert slots["risk_tolerance"] is None, (
        "REGRESSION — 'not sure' should be treated as uncertain (→ None)."
    )


def test_Tr2_i_dont_know():
    slots = _parse_slots(_slots_block("time_horizon", "I don't know"))
    assert slots["time_horizon"] is None, (
        "REGRESSION — 'I don't know' should be treated as uncertain (→ None)."
    )


def test_Tr2_maybe_alone():
    slots = _parse_slots(_slots_block("primary_goal", "maybe"))
    assert slots["primary_goal"] is None, (
        "REGRESSION — bare 'maybe' should be treated as uncertain (→ None)."
    )


def test_Tr2_unsure():
    slots = _parse_slots(_slots_block("liquidity_needs", "unsure"))
    assert slots["liquidity_needs"] is None, (
        "REGRESSION — 'unsure' should be treated as uncertain (→ None)."
    )


def test_Tr2_dunno():
    slots = _parse_slots(_slots_block("capital_and_contributions", "dunno"))
    assert slots["capital_and_contributions"] is None, (
        "REGRESSION — 'dunno' should be treated as uncertain (→ None)."
    )


def test_Tr2_tbd():
    slots = _parse_slots(_slots_block("goal_amount", "tbd"))
    assert slots.get("goal_amount") is None or slots.get("primary_goal") is None, (
        "REGRESSION — 'tbd' should be treated as uncertain (→ None)."
    )


# ── T_regex_3 — re-run Option B counter tests to confirm no regression ───────

from tests.test_slot_counter_logic import (
    test_T1_unasked_slots_not_incremented,
    test_T2_only_asked_slot_incremented,
    test_T3_no_premature_default_after_clear_answers,
)


def test_Tr3_counter_T1():
    test_T1_unasked_slots_not_incremented()


def test_Tr3_counter_T2():
    test_T2_only_asked_slot_incremented()


def test_Tr3_counter_T3():
    test_T3_no_premature_default_after_clear_answers()
