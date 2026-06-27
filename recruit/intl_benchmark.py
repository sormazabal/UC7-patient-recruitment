"""International (non-US) demographic benchmarks for geography-linked diversity.

The US geography path keys demographics by state (`us_census_by_state.json`). Any
non-US geography (a country name like "Canada" / "Netherlands" / "United Kingdom",
since CT.gov foreign locations usually lack a US-style state) misses that lookup
and would otherwise be *excluded* from the diversity projection, biasing the result
toward US-only sites.

This module resolves a geography label to a country and returns that country's
demographic benchmark, harmonized to the US Core race/ethnicity scheme, so foreign
geographies are projected and compared against *their own* national census
(per-country-national logic) instead of being dropped.

Data flow per country:
    fetch-once-then-cache (live API) -> harmonize via crosswalk.json -> cache JSON.
On any network/parse failure it falls back to a bundled offline snapshot of the same
shape, so the pipeline always runs (online first run populates the cache; thereafter
offline). The crosswalk between national category schemes is approximate and lossy;
see the per-country `_note` fields and crosswalk.json.

# ponytail: live fetchers are best-effort stubs returning None, so the system runs on
# the bundled snapshots. Upgrade path: implement _fetch_live_* against StatCan WDS /
# CBS OData / ONS Nomis and harmonize with crosswalk.json when fresher data is needed.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_INTL_DIR = Path(__file__).resolve().parent.parent / "data" / "benchmarks" / "intl"
_CACHE_DIR = _INTL_DIR / "cache"
_STATE_BENCHMARK_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "benchmarks" / "us_census_by_state.json"
)

US = "US"
GENERIC = "GENERIC"

# Canonical country -> bundled snapshot filename.
_COUNTRY_FILES: dict[str, str] = {
    "Canada": "canada.json",
    "Netherlands": "netherlands.json",
    "United Kingdom": "united_kingdom.json",
    GENERIC: "generic.json",
}

# Lower-cased aliases (CT.gov country/state spellings) -> canonical country.
_ALIASES: dict[str, str] = {
    "canada": "Canada",
    "netherlands": "Netherlands",
    "the netherlands": "Netherlands",
    "holland": "Netherlands",
    "united kingdom": "United Kingdom",
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "great britain": "United Kingdom",
    "england": "United Kingdom",
    "scotland": "United Kingdom",
    "wales": "United Kingdom",
    "northern ireland": "United Kingdom",
}

_us_states_cache: set[str] | None = None
_subnational_cache: dict[str, str] | None = None


def _us_state_names() -> set[str]:
    """Set of US state names from the per-state census benchmark (cached)."""
    global _us_states_cache
    if _us_states_cache is None:
        data = json.loads(_STATE_BENCHMARK_PATH.read_text(encoding="utf-8"))
        _us_states_cache = set(data.get("states", {}))
    return _us_states_cache


def _subnational_index() -> dict[str, str]:
    """Lower-cased province/region name -> canonical country (from bundled files)."""
    global _subnational_cache
    if _subnational_cache is None:
        idx: dict[str, str] = {}
        for country, fname in _COUNTRY_FILES.items():
            if country == GENERIC:
                continue
            data = json.loads((_INTL_DIR / fname).read_text(encoding="utf-8"))
            for region in data.get("states", {}):
                if region != country:  # skip the country self-key
                    idx[region.lower()] = country
        _subnational_cache = idx
    return _subnational_cache


def resolve_country(geography: str) -> str:
    """Classify an allocation geography label into a country bucket.

    Returns "US" for US states, a canonical country name for known non-US
    geographies, or "GENERIC" for any other (non-empty) geography so it still
    gets a benchmark instead of being excluded.
    """
    geo = (geography or "").strip()
    if not geo:
        return GENERIC
    if geo in _us_state_names():
        return US
    alias = _ALIASES.get(geo.lower())
    if alias:
        return alias
    if geo in _COUNTRY_FILES:
        return geo
    sub = _subnational_index().get(geo.lower())
    if sub:
        return sub
    return GENERIC


def _load_snapshot(country: str) -> dict:
    """Load the bundled offline snapshot for a country."""
    fname = _COUNTRY_FILES.get(country, _COUNTRY_FILES[GENERIC])
    return json.loads((_INTL_DIR / fname).read_text(encoding="utf-8"))


def _fetch_live(country: str) -> dict | None:
    """Best-effort live fetch of a country's harmonized benchmark.

    Returns a dict in the same shape as the bundled snapshots, or None on any
    failure (caller falls back to the snapshot). Intentionally a stub: real
    StatCan/CBS/ONS integration goes here, harmonized via crosswalk.json.
    """
    # ponytail: no validated upstream parser yet; return None to use the snapshot.
    return None


def load_country_benchmark(country: str, allow_live: bool = True) -> dict:
    """Return a country's benchmark (national + subnational), harmonized.

    Shape mirrors us_census_by_state.json: top-level `_default_sex` /
    `_default_age_band`, a `national` block (race/ethnicity) used as the
    comparison benchmark, and a `states` map (provinces/regions, plus the
    country name itself) used for the allocation-weighted projection.

    Strategy: return a cached harmonized fetch if present; else try a live fetch
    and cache it on success; else fall back to the bundled offline snapshot.
    """
    cache = _CACHE_DIR / f"{country.lower().replace(' ', '_')}.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            logger.warning("Corrupt intl benchmark cache for %s; refetching.", country)

    if allow_live:
        try:
            live = _fetch_live(country)
        except Exception as exc:  # noqa: BLE001 - never let a fetch break the pipeline
            logger.warning("Live benchmark fetch failed for %s: %s", country, exc)
            live = None
        if live:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(live, indent=2), encoding="utf-8")
            return live

    return _load_snapshot(country)
