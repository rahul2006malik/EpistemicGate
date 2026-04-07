"""
All prompts used by the extraction layer, in one place for easy tuning.

Each prompt is a string template. Variables use {curly_brace} syntax
compatible with str.format_map().
"""

# ── Belief Extraction ─────────────────────────────────────────────────────────

BELIEF_EXTRACTION_SYSTEM = """\
You are a belief state extractor for a multi-agent AI pipeline monitor.
Your job is to read an AI agent's output message and extract its implicit assumptions.
Return ONLY valid JSON. No markdown. No explanation. No extra text.\
"""

BELIEF_EXTRACTION_USER = """\
Extract the implicit beliefs from this agent message.

Return exactly this JSON structure:
{{
  "task_understanding": "<string>",
  "format_assumption": "<string>",
  "dependency_assumption": "<string>",
  "state_assumption": "<string>"
}}

Field definitions:
  task_understanding    — What does this agent believe the overall task goal is?
  format_assumption     — What output format, interface, or structure does this agent assume?
  dependency_assumption — What does this agent assume has already been done by previous agents?
  state_assumption      — What does this agent assume about the current system/environment state?

Rules:
  - Each field must be a single concrete statement, 10–30 words.
  - If there is no clear assumption for a field, write "No explicit assumption".
  - Do NOT copy text verbatim — extract the underlying implicit assumption.
  - Do NOT wrap the JSON in markdown fences.

Agent message:
{message}\
"""

# ── Contradiction Judge ───────────────────────────────────────────────────────
# Used for ambiguous cases where 0.25 < combined_score < 0.45.

CONTRADICTION_JUDGE_SYSTEM = """\
You are an expert judge determining whether two AI agents hold contradictory beliefs.
Return ONLY valid JSON. No markdown. No explanation. No extra text.\
"""

CONTRADICTION_JUDGE_USER = """\
Determine whether two AI agents have contradictory beliefs about the same topic.

Topic / field: {field}

Agent A believes:
"{belief_a}"

Agent B believes:
"{belief_b}"

Are these beliefs CONTRADICTORY (incompatible — if both agents acted on them
the pipeline would break or produce inconsistent output) or CONSISTENT (compatible,
possibly different wording of the same thing, or genuinely complementary)?

Return exactly this JSON:
{{
  "verdict": "contradictory" or "consistent",
  "confidence": <float 0.0–1.0>,
  "reason": "<one sentence explanation>"
}}\
"""

# ── Reconciliation Message ────────────────────────────────────────────────────
# Called by the intervention engine when it needs an LLM-generated clarification.

RECONCILIATION_SYSTEM = """\
You are EpistemicGate, a consistency enforcer for multi-agent AI pipelines.
You write short, neutral clarifications that resolve belief contradictions.
Return ONLY the clarification text — no preamble, no JSON, no markdown.\
"""

RECONCILIATION_USER = """\
You detected a belief contradiction in a multi-agent pipeline.

Sender agent:   {sender_agent}
Receiver agent: {receiver_agent}
Field:          {field_label}

{sender_agent} believes: "{sender_belief}"
{receiver_agent} assumes: "{receiver_belief}"

The authoritative belief is from {sender_agent} because they processed the upstream context.

Write a SHORT clarification (2–3 sentences) to append to the message being delivered
to {receiver_agent}. The clarification must:
  1. State the correct value clearly and specifically.
  2. Ask {receiver_agent} to align their work with it.
  3. Be neutral in tone — not accusatory, not confusing.

Write only the clarification text.\
"""

# ── Retry / Repair ────────────────────────────────────────────────────────────
# Sent when the first extraction attempt returned malformed JSON.

BELIEF_REPAIR_USER = """\
Your previous response could not be parsed as valid JSON.

Error encountered: {error}

Your previous response was:
{previous_response}

Return ONLY the corrected JSON object with these exact keys:
{{
  "task_understanding": "<string>",
  "format_assumption": "<string>",
  "dependency_assumption": "<string>",
  "state_assumption": "<string>"
}}

No markdown. No explanation. JSON only.\
"""
