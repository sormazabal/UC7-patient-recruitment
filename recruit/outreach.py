"""LLM-powered outreach recommendations for underserved patient groups."""
from __future__ import annotations

import json

_SYSTEM = (
    "You are a clinical trial recruitment strategist specializing in diversity, equity, "
    "and inclusion (DEI). You provide practical, compliant outreach strategies to increase "
    "participation from underrepresented groups in clinical trials. "
    "Your recommendations must be culturally sensitive, comply with FDA guidance on "
    "diverse clinical trial populations (2022), and avoid discriminatory targeting. "
    "Be specific and actionable."
)

_PROMPT_TEMPLATE = """
Indication: {indication}
Trial phase: {phase}

The following patient groups are underrepresented compared to US Census benchmarks:
{groups_text}

For each underserved group, provide a brief outreach strategy with:
1. Recommended recruitment channels (community clinics, patient advocacy orgs, social media, etc.)
2. Key messaging considerations (language, cultural, trust-related)
3. Potential partner organizations
4. One specific caution or compliance note

Respond as JSON with this structure:
{{
  "strategies": [
    {{
      "dimension": "<race|ethnicity|sex|age_band>",
      "group": "<group name>",
      "channels": ["..."],
      "messaging": "...",
      "partners": ["..."],
      "compliance_note": "..."
    }}
  ],
  "general_recommendations": ["..."]
}}
""".strip()


def recommend_outreach(
    underserved_groups: list[dict],
    indication: str,
    phase: str = "Phase 2",
    llm=None,
) -> dict:
    """Generate per-group outreach strategies via LLM.

    Args:
        underserved_groups: List of dicts from representativeness()["underserved_groups"].
        indication: Disease/condition name for context.
        phase: Trial phase string.
        llm: LLMClient instance; uses default_client() if None.

    Returns:
        Parsed dict with "strategies" and "general_recommendations".
    """
    if not underserved_groups:
        return {
            "strategies": [],
            "general_recommendations": [
                "Patient pool appears broadly representative. "
                "Continue standard recruitment practices and monitor demographics prospectively."
            ],
        }

    if llm is None:
        from recruit.llm import default_client
        llm = default_client()

    groups_text = "\n".join(
        f"- {g['dimension'].capitalize()}: {g['group']} "
        f"(pool {g['pool_pct']*100:.1f}% vs benchmark {g['benchmark_pct']*100:.1f}%)"
        for g in underserved_groups
    )

    prompt = _PROMPT_TEMPLATE.format(
        indication=indication,
        phase=phase,
        groups_text=groups_text,
    )

    raw = llm.complete(
        messages=[{"role": "user", "content": prompt}],
        system=_SYSTEM,
    )

    # Strip markdown fences if present
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "strategies": [],
            "general_recommendations": [],
            "raw_response": raw,
            "parse_error": "LLM response was not valid JSON; see raw_response.",
        }
