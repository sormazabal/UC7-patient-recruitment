"""interpret.py — Pure interpretation helpers for UC7 dashboard.

Maps raw numeric outputs to business-readable badges and summaries.
No Streamlit dependency; import anywhere.
"""
from __future__ import annotations

from typing import Optional


# ── Completion rate ───────────────────────────────────────────────────────────

def completion_badge(rate: Optional[float]) -> tuple[str, str]:
    """Return (emoji, label) describing a historical trial completion rate.

    Thresholds:
        >= 0.70  → strong precedent
        0.40–0.70 → moderate precedent
        < 0.40   → high-risk / low precedent
        None     → insufficient data
    """
    if rate is None:
        return "⚪", "insufficient data"
    if rate >= 0.70:
        return "🟢", "strong precedent"
    if rate >= 0.40:
        return "🟠", "moderate precedent"
    return "🔴", "high-risk / low precedent"


# ── Representativeness ────────────────────────────────────────────────────────

def representativeness_badge(score: Optional[float]) -> tuple[str, str]:
    """Return (emoji, label) for a representativeness score (0–1).

    Thresholds:
        >= 0.85  → broadly representative
        0.65–0.85 → partial gaps
        < 0.65   → significant gaps
    """
    if score is None:
        return "⚪", "unavailable"
    if score >= 0.85:
        return "🟢", "broadly representative"
    if score >= 0.65:
        return "🟠", "partial gaps"
    return "🔴", "significant gaps"


# ── Timeline ──────────────────────────────────────────────────────────────────

def timeline_badge(months: Optional[float | int | str]) -> tuple[str, str]:
    """Return (emoji, label) for an enrollment timeline estimate.

    Thresholds (months):
        <= 12  → on-track (typical Phase 2 target)
        12–24  → extended
        > 24   → at-risk timeline
        N/A    → unavailable
    """
    if months is None or months == "N/A":
        return "⚪", "unavailable"
    try:
        m = float(months)
    except (ValueError, TypeError):
        return "⚪", "unavailable"
    if m <= 12:
        return "🟢", "on-track"
    if m <= 24:
        return "🟠", "extended"
    return "🔴", "at-risk timeline"


# ── Precedent confidence ──────────────────────────────────────────────────────

def confidence_from_n(n_trials: int) -> tuple[str, str]:
    """Return (emoji, label) for statistical confidence based on trial count.

    Thresholds:
        >= 10  → high confidence
        3–9    → moderate confidence
        1–2    → low confidence
        0      → no precedent
    """
    if n_trials >= 10:
        return "🟢", "high confidence"
    if n_trials >= 3:
        return "🟠", "moderate confidence"
    if n_trials >= 1:
        return "🔴", "low confidence — interpret with caution"
    return "⚫", "no precedent — estimates are speculative"


# ── Executive summary ─────────────────────────────────────────────────────────

def exec_summary(
    indication: str,
    phase: str,
    target_n: int,
    n_trials: int,
    hist_rate: Optional[float],
    top_region: Optional[str],
    top_region_score: Optional[float],
    screen_needed: Optional[int],
    months_to_target: Optional[float | str],
    n_underserved: int,
) -> str:
    """Return a single-line markdown executive summary for display at top of report."""
    rate_emoji, rate_label = completion_badge(hist_rate)
    rate_str = f"**{hist_rate*100:.0f}% ({rate_label})**" if hist_rate is not None else "**N/A**"

    region_str = f"**{top_region}**" if top_region else "—"
    if top_region_score is not None:
        region_str += f" (score {top_region_score:.0f}/100)"

    screen_str = f"~{screen_needed:,}" if screen_needed else "—"

    t_emoji, t_label = timeline_badge(months_to_target)
    timeline_str = (
        f"~{months_to_target} months ({t_label})"
        if months_to_target not in (None, "N/A")
        else "timeline unavailable"
    )

    diversity_str = (
        f"**{n_underserved} underrepresented group{'s' if n_underserved != 1 else ''} flagged**"
        if n_underserved > 0
        else "diversity looks broadly representative"
    )

    conf_emoji, conf_label = confidence_from_n(n_trials)

    return (
        f"{phase} · **{indication}** · target **{target_n:,}** patients &nbsp;|&nbsp; "
        f"{rate_emoji} precedent track record {rate_str} across {n_trials} trials ({conf_label}) &nbsp;|&nbsp; "
        f"top site {region_str} &nbsp;|&nbsp; "
        f"screen {screen_str} patients &nbsp;|&nbsp; "
        f"{t_emoji} {timeline_str} &nbsp;|&nbsp; "
        f"{diversity_str}"
    )


# ── Self-check ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # completion_badge thresholds
    assert completion_badge(0.92) == ("🟢", "strong precedent")
    assert completion_badge(0.70) == ("🟢", "strong precedent")
    assert completion_badge(0.55) == ("🟠", "moderate precedent")
    assert completion_badge(0.40) == ("🟠", "moderate precedent")
    assert completion_badge(0.39) == ("🔴", "high-risk / low precedent")
    assert completion_badge(None) == ("⚪", "insufficient data")

    # representativeness_badge thresholds
    assert representativeness_badge(0.90)[0] == "🟢"
    assert representativeness_badge(0.85)[0] == "🟢"
    assert representativeness_badge(0.75)[0] == "🟠"
    assert representativeness_badge(0.64)[0] == "🔴"
    assert representativeness_badge(None)[0] == "⚪"

    # timeline_badge
    assert timeline_badge(12)[0] == "🟢"
    assert timeline_badge(18)[0] == "🟠"
    assert timeline_badge(25)[0] == "🔴"
    assert timeline_badge("N/A")[0] == "⚪"
    assert timeline_badge(None)[0] == "⚪"

    # confidence_from_n
    assert confidence_from_n(15)[0] == "🟢"
    assert confidence_from_n(5)[0] == "🟠"
    assert confidence_from_n(2)[0] == "🔴"
    assert confidence_from_n(0)[0] == "⚫"

    print("All interpret.py self-checks passed.")
