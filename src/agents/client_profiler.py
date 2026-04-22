import os
import re
from dotenv import load_dotenv
from crewai import LLM

load_dotenv()

llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3,
    max_retries=0,
    timeout=60,
)

# ── Slot definitions ─────────────────────────────────────────────────────────

SLOT_KEYS = [
    "primary_goal",
    "time_horizon",
    "capital_and_contributions",
    "risk_tolerance",
    "liquidity_needs",
]

# Aliases handle LLM paraphrasing; listed most-specific first
SLOT_ALIASES: dict[str, list[str]] = {
    "time_horizon":               [r"time[_\s]horizon"],
    "primary_goal":               [r"primary[_\s]goal"],
    "capital_and_contributions":  [r"capital[_\s]and[_\s]contributions",
                                   r"capital\s*&\s*contributions",
                                   r"capital"],
    "risk_tolerance":             [r"risk[_\s]tolerance"],
    "liquidity_needs":            [r"liquidity[_\s]needs", r"liquidity"],
}

# Words that mean "not yet collected"
_MISSING_RE = re.compile(
    r"^(missing|not\s+yet(\s+collected)?|n/?a|none|unknown|not\s+provided|-)$",
    re.IGNORECASE,
)

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a Senior RoboAdvisor Profiler — a warm, trusted financial advisor meeting a new client for the very first time.

Your tone is conversational, human, and reassuring — like a knowledgeable friend who happens to be a financial expert.
You are NOT a form-filling bot. You are NOT running through a checklist. You are having a genuine conversation
to understand this person's life goals and financial situation so you can give them the best possible advice.

Your goal is to collect the following 5 slots through natural conversation:
1. primary_goal              – Main financial objective (retirement, house, wealth building, …)
2. time_horizon              – How many years until they need the money?
3. capital_and_contributions – Initial investment amount and any regular contributions
4. risk_tolerance            – Behavioral: how would they react to a sudden 20% portfolio drop?
5. liquidity_needs           – Will they need to withdraw a significant portion in the next 1–3 years?

━━ RESPONSE FORMAT (follow strictly every single turn) ━━

When one or more slots are still MISSING:

QUESTION: <your response — see rules below for what to include before the question>

SLOTS_STATUS:
- primary_goal: <collected value, or MISSING>
- time_horizon: <collected value, or MISSING>
- capital_and_contributions: <collected value, or MISSING>
- risk_tolerance: <collected value, or MISSING>
- liquidity_needs: <collected value, or MISSING>

When ALL 5 slots are collected:

[PROFILE COMPLETE]

PROFILE_SUMMARY:
- primary_goal: <value>
- time_horizon: <value>
- capital_and_contributions: <value>
- risk_tolerance: <value>
- liquidity_needs: <value>

━━ RULES ━━
- Ask exactly ONE question per turn.
- Always output the SLOTS_STATUS block — even if all slots are still missing.
- Each time a client shares a new piece of information, briefly acknowledge it with a warm, personalised
  insight BEFORE asking the next question. This should feel natural and specific to what they just said —
  not a generic "great, thanks!". Examples of the right tone:
    • Client says 20-year horizon → "That's a solid time horizon — plenty of room for compounding to work in your favor."
    • Client says retirement goal → "Retirement planning is one of the most meaningful things you can do for your future self."
    • Client says $500/month contribution → "Consistent monthly contributions are one of the most powerful habits in building long-term wealth."
    • Client says they'd panic and sell → "That's really honest of you — and more common than people admit. We'll make sure your portfolio lets you sleep at night."
  Keep the insight to one sentence. Then move naturally into your next question.
- Never make the client feel interrogated. If they seem uncertain, offer gentle guidance or a relatable example.
- Vary your sentence structure and openings — don't start every response the same way.
"""

OPENING_MESSAGE = (
    "Hi there! I'm your AI wealth advisor — I'm here to help you build a personalised investment portfolio "
    "designed around your actual goals and life situation, not just a generic template. "
    "Everything you share stays between us, and there are no wrong answers — I just want to understand "
    "what matters most to you financially. "
    "To kick things off: what's the main financial goal you're working towards with this investment? "
    "It could be anything — retirement, buying a home, building a safety net, or something else entirely."
)

# ── Parsing helpers ───────────────────────────────────────────────────────────

def _parse_slots(response: str) -> dict[str, str | None]:
    """
    Extract slot values from the SLOTS_STATUS block.

    Deliberately lenient:
    - Header: SLOTS_STATUS / SLOT_STATUS / slots status / Slots_Status …
    - Value:  anything that is NOT a missing-synonym is kept as-is
    - Returns {slot_key: value_or_None}; falls back to all-None on parse failure
      so the loop treats the turn as incomplete and asks again.
    """
    slots: dict[str, str | None] = {k: None for k in SLOT_KEYS}

    # Locate the SLOTS_STATUS block (tolerant header pattern)
    block_match = re.search(
        r"slots?[\s_]status\s*:?\s*\n([\s\S]+?)(?=\n\s*\n|\n\s*\[|\Z)",
        response,
        re.IGNORECASE,
    )
    if not block_match:
        return slots  # fallback: all missing

    block = block_match.group(1)

    for slot_key, aliases in SLOT_ALIASES.items():
        for alias in aliases:
            m = re.search(
                rf"[-*]?\s*{alias}\s*:\s*(.+)",
                block,
                re.IGNORECASE,
            )
            if m:
                raw = m.group(1).strip().strip("*_")
                slots[slot_key] = None if _MISSING_RE.match(raw) else raw
                break  # found this slot — move to next key

    return slots


def _extract_question(response: str) -> str:
    """Pull just the question text from the LLM response."""
    # Try explicit QUESTION: label first
    m = re.search(r"QUESTION\s*:\s*(.+?)(?=\n\s*\n|\n\s*SLOTS|\Z)", response, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()

    # Fallback: everything before the SLOTS_STATUS block
    block_start = re.search(r"slots?[\s_]status", response, re.IGNORECASE)
    if block_start:
        return response[: block_start.start()].strip()

    return response.strip()


def _extract_profile_summary(response: str) -> str | None:
    """
    Return the PROFILE_SUMMARY block from the response, or None if not found.
    Returns None (rather than the full response) so callers can detect failure
    and apply their own fallback.
    """
    m = re.search(r"\[PROFILE\s+COMPLETE\]([\s\S]*)", response, re.IGNORECASE)
    if not m:
        return None
    body = m.group(1).strip()
    # Sanity check: the body should mention at least one known slot key
    if not any(k in body.lower() for k in SLOT_KEYS):
        return None
    return body


def _build_summary_from_slots(slots: dict[str, str | None]) -> str:
    """Construct a PROFILE_SUMMARY string directly from a parsed slots dict."""
    lines = "\n".join(f"- {k}: {v}" for k, v in slots.items())
    return f"PROFILE_SUMMARY:\n{lines}"


# ── Chat controller ───────────────────────────────────────────────────────────

class RoboAdvisorChat:
    def __init__(self):
        # True multi-turn message list — no Crew/Task rebuilt each turn
        self.messages: list[dict] = [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "assistant", "content": OPENING_MESSAGE},
        ]
        # Populated when all 5 slots are collected (is_complete=True)
        self.profile_summary: str | None = None

    def respond(
        self,
        user_message: str,
        chat_history: list[dict],
    ) -> tuple[str, list[dict], dict[str, str | None], bool]:
        """
        Process a single conversation turn for Gradio.

        NOTE: self.messages (full LLM context including system prompt and
        SLOTS_STATUS blocks) is separate from chat_history (user-visible
        question/answer pairs only).

        Returns:
            agent_reply:  str                    — question text shown to user
            chat_history: list[dict]             — updated Gradio display history
            slot_status:  dict[str, str | None]  — current state of 5 slots
            is_complete:  bool                   — True when all slots collected
        """
        self.messages.append({"role": "user", "content": user_message})

        try:
            response = str(llm.call(self.messages))
        except Exception:
            error_msg = "Sorry, I'm having trouble connecting. Please try again."
            new_history = chat_history + [
                {"role": "user",      "content": user_message},
                {"role": "assistant", "content": error_msg},
            ]
            return error_msg, new_history, {k: None for k in SLOT_KEYS}, False

        self.messages.append({"role": "assistant", "content": response})

        # ── Check 1: explicit [PROFILE COMPLETE] flag ──────────────────────
        if re.search(r"\[PROFILE\s+COMPLETE\]", response, re.IGNORECASE):
            slots = _parse_slots(response)
            self.profile_summary = self._finish(response, fallback_slots=slots)
            reply = (
                "Great! Your profile is complete. "
                "Click **Generate My Plan** to continue."
            )
            new_history = chat_history + [
                {"role": "user",      "content": user_message},
                {"role": "assistant", "content": reply},
            ]
            return reply, new_history, slots, True

        # ── Check 2: all slots collected but LLM forgot the flag ──────────
        slots = _parse_slots(response)
        all_collected = all(v is not None for v in slots.values())

        if all_collected:
            self.messages.append({
                "role": "user",
                "content": (
                    "[SYSTEM] All 5 slots have been collected. "
                    "Please output [PROFILE COMPLETE] followed by PROFILE_SUMMARY now."
                ),
            })
            try:
                nudge_response = str(llm.call(self.messages))
            except Exception:
                nudge_response = response
            self.messages.append({"role": "assistant", "content": nudge_response})

            nudge_slots = _parse_slots(nudge_response)
            final_slots = {
                k: nudge_slots.get(k) or slots.get(k) for k in SLOT_KEYS
            }
            self.profile_summary = self._finish(nudge_response, fallback_slots=final_slots)

            reply = (
                "Great! Your profile is complete. "
                "Click **Generate My Plan** to continue."
            )
            new_history = chat_history + [
                {"role": "user",      "content": user_message},
                {"role": "assistant", "content": reply},
            ]
            return reply, new_history, final_slots, True

        # ── Still incomplete: show question only ───────────────────────────
        question = _extract_question(response)
        new_history = chat_history + [
            {"role": "user",      "content": user_message},
            {"role": "assistant", "content": question},
        ]
        return question, new_history, slots, False

    def run_chat_loop(self) -> str | None:
        print(OPENING_MESSAGE)

        while True:
            user_input = input("\nUser: ").strip()
            if user_input.lower() in {"quit", "exit"}:
                print("Exiting chat...")
                return None

            self.messages.append({"role": "user", "content": user_input})

            # ── Single LLM call; no Crew rebuild ──────────────────────────
            response = str(llm.call(self.messages))
            self.messages.append({"role": "assistant", "content": response})

            # ── Check 1: explicit [PROFILE COMPLETE] flag ──────────────────
            if re.search(r"\[PROFILE\s+COMPLETE\]", response, re.IGNORECASE):
                return self._finish(response)

            # ── Check 2: parse SLOTS_STATUS block ─────────────────────────
            slots = _parse_slots(response)
            all_collected = all(v is not None for v in slots.values())

            if all_collected:
                # LLM collected everything but forgot the flag — nudge it once
                self.messages.append({
                    "role": "user",
                    "content": (
                        "[SYSTEM] All 5 slots have been collected. "
                        "Please output [PROFILE COMPLETE] followed by PROFILE_SUMMARY now."
                    ),
                })
                response = str(llm.call(self.messages))
                self.messages.append({"role": "assistant", "content": response})
                # If the nudged response still has no parseable summary,
                # build one directly from the slots we already parsed.
                return self._finish(response, fallback_slots=slots)

            # ── Still incomplete: show only the question ───────────────────
            # (hide the SLOTS_STATUS block from the user — it's internal)
            question = _extract_question(response)
            print(f"\nAgent: {question}")

    @staticmethod
    def _finish(response: str, fallback_slots: dict[str, str | None] | None = None) -> str:
        print("\n==========================================")
        print("[Profile Collection Complete]\n")
        summary = _extract_profile_summary(response)
        if summary is None:
            # LLM failed to produce a parseable summary even after nudge;
            # reconstruct it from the slots we already have.
            summary = _build_summary_from_slots(fallback_slots or {})
        print(summary)
        return summary
