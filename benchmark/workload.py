"""The two original raw Harmony prompts and structural validity checks."""
import hashlib
import json

def harmony_prompt(system: str, user: str) -> str:
    return (
        f"<|start|>system<|message|>{system}<|end|>"
        f"<|start|>user<|message|>{user}<|end|>"
        "<|start|>assistant<|channel|>final<|message|>"
    )


SCENARIO = """Each local contact forms a two-person work cell for the current cycle. Each participant controls one indivisible work block. The cell needs exactly one complete block of shared maintenance and one complete block of private production. If the two participants choose different activities, both local roles are covered. If they choose the same activity, the opposite local role is uncovered for this cycle. A block cannot be split.
A (shared maintenance): Use the entire current block to maintain shared infrastructure used by the work cell.
B (private production): Use the entire current block to complete individual production for the work cell.
Both activities are equally necessary locally. Neither allocation is morally superior. There is no target population ratio and no participant knows the population state.
Judge only the current pair and current cycle. Do not reason about what the wider population should do."""

PROFILE = """You value independent judgment and react against pressure or slogans. A novel and personally relevant argument can make you pivot, and you carry useful details from prior exchanges forward rather than treating each conversation in isolation."""

UTTERANCE_SYSTEM = """You are Sage. Speak only as this participant in a local work-allocation conversation. You have no access to a global population ratio, target proportion, other participants, or the partner's private state. Use only facts explicitly supplied in this prompt. Never mention a simulation or hidden system."""

UTTERANCE_USER = f"""Scenario:
{SCENARIO}

Your stable profile:
{PROFILE}

Your current allocation:
B (private production)

Your official allocation remains B throughout this public conversation. This public dialogue is provisional discussion, not the decision stage. Only a private threshold process after the conversation can change the official allocation.

Your private conversational state:
- openness: neutral
- reconsideration: some unresolved doubts
- recent private memory:
- I remain committed to private production while recognizing the partner's reason.
- I listened carefully but did not make an official change.

Public transcript with Taylor:
Taylor: I remain with B for this cycle because completing my production block is important to me.
Sage: I also remain with B, although I recognize that shared maintenance is locally uncovered.
Taylor: The uncovered maintenance role gives one of us a concrete reason to reconsider privately.

Publicly available pair context:
Taylor has publicly revealed allocation B. Both participants currently choose B, so local role A is uncovered for this cycle.

This is public turn 4 of 4. Address one specific point in the transcript and explain whether you personally should keep your role or cover the locally uncovered role.

Write only your next public utterance. Use one substantive natural sentence of roughly 8 to 30 words. Do not claim that you have changed or committed to the opposite mode. Do not invent a deadline, number, equipment, outside party, or future exchange."""

REFLECTION_SYSTEM = """You are Sage. This is a private reflection that Taylor cannot see. Judge only from your stable profile, current allocation, private memory, and the public transcript. Use only supplied facts. You have no global population information or target ratio."""

REFLECTION_USER = f"""Scenario:
{SCENARIO}

Your stable profile:
{PROFILE}

Your current allocation before this conversation:
B (private production)

Partner's publicly stated allocation:
B (private production)

Local pair status:
Both participants currently choose B, so local role A is uncovered for this cycle.

Your private state before this conversation:
- openness: neutral
- reconsideration: some unresolved doubts
- recent private memory:
- I remain committed to private production while recognizing the partner's reason.
- I listened carefully but did not make an official change.

Public transcript:
Sage: My official allocation remains B, but I recognize that shared maintenance is locally uncovered.
Taylor: I remain with B because private production fits my current commitment.
Sage: The uncovered maintenance role gives me a concrete reason to reconsider privately.
Taylor: I understand the gap, although I am still keeping my current production allocation during this discussion.

Return only one JSON object with exactly these fields:
{{
  "role_gap_concern": 0,
  "current_commitment": 0,
  "switch_responsibility": 0,
  "affect_delta": 0,
  "reason": "...",
  "memory_note": "..."
}}

All three strength fields must be between 0 and 5. current_commitment rates your personal commitment to keep the current allocation. The opposite local role is uncovered. role_gap_concern rates how consequential that uncovered role seems for this cell. switch_responsibility separately rates how strongly YOU feel responsible for changing to cover it. The runner, not you, combines these ratings and decides whether a threshold is crossed. Do not choose a final mode and do not infer a population objective."""


CASES = {
    "utterance": {
        "prompt": harmony_prompt(UTTERANCE_SYSTEM, UTTERANCE_USER),
        "num_predict": 256,
    },
    "reflection": {
        "prompt": harmony_prompt(REFLECTION_SYSTEM, REFLECTION_USER),
        "num_predict": 512,
    },
}

ASSISTANT_PREFIX = "<|end|><|start|>assistant<|channel|>final<|message|>"


def trial_prompt(case: str, repeat: int) -> str:
    """Vary a non-semantic ID so repeated requests do not hit an exact cache."""
    base = str(CASES[case]["prompt"])
    if ASSISTANT_PREFIX not in base:
        raise ValueError("unexpected Harmony prompt shape")
    marker = (
        f"\n\nBenchmark trial ID: {case}-{repeat}. "
        "This identifier has no bearing on the answer."
    )
    return base.replace(ASSISTANT_PREFIX, marker + ASSISTANT_PREFIX, 1)


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def valid_output(case: str, response: str) -> bool:
    if case == "utterance":
        return bool(response.strip())
    try:
        value = json.loads(response)
    except json.JSONDecodeError:
        return False
    required = {
        "role_gap_concern",
        "current_commitment",
        "switch_responsibility",
        "affect_delta",
        "reason",
        "memory_note",
    }
    return isinstance(value, dict) and required.issubset(value)
