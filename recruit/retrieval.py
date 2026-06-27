"""Fetch and cache trials from ClinicalTrials.gov API v2."""
from __future__ import annotations

import json
import re
from pathlib import Path

import requests

_CACHE_DIR = Path(__file__).resolve().parent.parent / "data"
_TERMINAL_STATUSES = {"COMPLETED", "TERMINATED", "WITHDRAWN", "SUSPENDED"}


def _phase_token(phase: str | None) -> str | None:
    """Normalize a phase label to CT.gov's token, e.g. 'Phase 3' -> 'PHASE3'.

    Returns None when no specific phase is requested.
    """
    if not phase:
        return None
    m = re.search(r"([1-4])", phase)
    return f"PHASE{m.group(1)}" if m else None


def _cache_path(condition: str, phase: str | None = None) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", condition.lower()).strip("_")
    token = _phase_token(phase)
    if token:
        slug = f"{slug}_{token.lower()}"
    return _CACHE_DIR / f"trials_{slug}.json"


def _matches_phase(trial: dict, token: str) -> bool:
    phases = (
        trial.get("protocolSection", {})
        .get("designModule", {})
        .get("phases", [])
    )
    return token in {str(p).upper() for p in phases}


def fetch_trials(condition: str, max_results: int = 100, phase: str | None = None) -> list[dict]:
    """Fetch trials for condition from CT.gov v2 API; cache locally.

    When ``phase`` is given (e.g. "Phase 3"), results are filtered to that phase so
    precedents, site ranking, and enrollment projection reflect the requested phase.
    """
    cache = _cache_path(condition, phase)
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    resp = requests.get(
        "https://clinicaltrials.gov/api/v2/studies",
        params={"query.cond": condition, "pageSize": max_results},
        timeout=30,
    )
    resp.raise_for_status()
    studies = resp.json().get("studies", [])

    token = _phase_token(phase)
    if token:
        studies = [s for s in studies if _matches_phase(s, token)]

    _CACHE_DIR.mkdir(exist_ok=True)
    cache.write_text(json.dumps(studies), encoding="utf-8")
    return studies


def nct_id(trial: dict) -> str:
    return (
        trial.get("protocolSection", {})
        .get("identificationModule", {})
        .get("nctId", "UNKNOWN")
    )


def overall_status(trial: dict) -> str:
    return (
        trial.get("protocolSection", {})
        .get("statusModule", {})
        .get("overallStatus", "")
        .upper()
    )


def enrollment_count(trial: dict) -> int | None:
    val = (
        trial.get("protocolSection", {})
        .get("designModule", {})
        .get("enrollmentInfo", {})
        .get("count")
    )
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def historical_success_rate(trials: list[dict]) -> tuple[float | None, dict]:
    """Completion rate from CT.gov overallStatus across terminal trials."""
    completed = 0
    terminal_total = 0
    for t in trials:
        s = overall_status(t)
        if s in _TERMINAL_STATUSES:
            terminal_total += 1
            if s == "COMPLETED":
                completed += 1
    if terminal_total == 0:
        return None, {"completed": 0, "terminal_total": 0}
    return completed / terminal_total, {"completed": completed, "terminal_total": terminal_total}
