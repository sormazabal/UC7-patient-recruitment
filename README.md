# UC7 — Patient Recruitment & Diversity Optimization

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://uc7-patient-recruitment.streamlit.app)

> **UCB AI Use Case 7** — ML ranks clinical trial sites, projects enrollment timelines, identifies demographic gaps, and recommends targeted outreach strategies. Powered by ClinicalTrials.gov (live data) and US Census 2020.

---

## What it does

| Step | Capability | Data source |
|------|-----------|-------------|
| 1 | Fetch and summarize precedent trials (phase-filtered) | ClinicalTrials.gov v2 API |
| 2 | Rank sites/geographies by trial frequency, completion rate, and enrollment — with a plain-language "why this site" rationale | CT.gov (geography proxy) |
| 3 | Project enrollment timeline and allocate target N across top sites | Heuristic from step 2 |
| 4 | **Geography-linked** diversity gap: demographics implied by your top-ranked sites (allocation-weighted state census) vs the benchmark (US Census 2020 or disease-specific epidemiology prior) | Per-state US Census + optional Synthea pool overlay |
| 5 | LLM outreach recommendations for underrepresented groups | Configurable LLM provider |

Every run exports a **Markdown brief** (CLI `--out`, or download button in the app) plus a **rankings CSV**.

**Expected ROI (per UCB strategy doc):** 10–20% recruitment conversion uplift; improved DEI trial representation.

---

## Live demo

Deploy to [Streamlit Community Cloud](https://share.streamlit.io) — see [deployment instructions](#streamlit-community-cloud-deployment) below. Add your API key under **Secrets** and the app is live in minutes.

---

## Quick start (local)

### 1. Prerequisites

Python 3.11+ and one of:

- [`uv`](https://github.com/astral-sh/uv) (recommended): `pip install uv`
- Or plain `pip` with `requirements.txt`

### 2. Clone and install

```bash
git clone https://github.com/sormazabal/UC7-patient-recruitment.git
cd UC7-patient-recruitment
uv venv && uv sync
```

Windows (PowerShell):

```powershell
uv venv; uv sync
.venv\Scripts\Activate.ps1
```

Or with pip:

```bash
pip install -r requirements.txt
```

### 3. Configure secrets

```bash
cp .env.example .env
# Edit .env — set at least one LLM provider key:
# ANTHROPIC_API_KEY=sk-ant-...
# GROQ_API_KEY=gsk_...
```

Supported providers: Anthropic, OpenAI, Google Gemini, Groq, Ollama.
The app falls back through providers in order until one succeeds.

### 4. Run the Streamlit app

```bash
streamlit run app.py
# Opens http://localhost:8501
```

### 5. (Optional) Generate synthetic patient pool

The Synthea pool is an optional overlay in Step 4 (the app works without it):

```bash
python scripts/generate_synthea_patients.py
# Creates 300 synthetic patients in data/synthea/
```

### 6. CLI

```bash
python cli.py --indication "Parkinson disease" --phase "Phase 2" --target-n 200
python cli.py --indication "Epilepsy" --target-n 150 --json
python cli.py --indication "Parkinson disease" --phase "Phase 3" --out brief.md
```

`--phase` filters the precedent set on CT.gov, so site ranking, enrollment, and diversity all reflect the requested phase.

### 7. Offline tests

```bash
python test_uc7.py
# Expected: "All tests passed."
```

---

## Streamlit Community Cloud deployment

1. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
2. Connect this repository (`sormazabal/UC7-patient-recruitment`).
3. Set **Main file path** to `app.py`.
4. Under **Advanced settings → Secrets**, add your API key:
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   ```
   See `.streamlit/secrets.toml.example` for all available keys.
5. Click **Deploy**. The app fetches trial data from CT.gov on first run, then caches it via `@st.cache_data`.

> **Note:** The Synthea synthetic patient pool (`data/synthea/`) is gitignored and not required for deployment. Step 4 runs in geography-linked mode without it. To include it, generate locally and push the `data/synthea/` folder, or add a startup step in `app.py` that calls `scripts/generate_synthea_patients.py` on boot.

---

## Methodology

### Site score (0–100)

Composite score per geography, normalized across all ranked geographies (100 = best available, not an absolute benchmark):

| Factor | Weight | What it measures |
| ------ | ------ | ---------------- |
| Number of trials | 35% | How frequently a region hosts this indication |
| Trial completion rate | 35% | Historical ability to complete enrolled trials |
| Total enrollment | 20% | Absolute patient volume across all trials |
| Median enrollment per trial | 10% | Typical site throughput |

### Representativeness score (0–1)

Total Variation Distance (TVD) between projected patient demographics and the benchmark, converted to a 0–1 score (1 = perfect match). Computed per demographic dimension (race, ethnicity, sex, age band) then averaged.

### Confidence levels

| Precedent trials | Confidence |
| ---------------- | ---------- |
| ≥ 10 | High |
| 3–9 | Moderate |
| 1–2 | Low — interpret with caution |
| 0 | No precedent — speculative |

---

## Limitations

- **Site ranking uses trial-level enrollment, not per-site data.** ClinicalTrials.gov does not report which fraction of enrollment came from each location. The geographic score is a frequency + completion-rate proxy, not a true per-site enrollment prediction. Real per-site RWD would unlock a learned model.
- **Diversity (Step 4) is geography-linked, not per-patient.** It projects who you would recruit given your top-ranked sites' state demographics, weighted by enrollment allocation, compared to the benchmark. Per-state sex/age use a national approximation.
- **The Synthea pool is an optional secondary overlay.** Replace with de-identified real-world data before any clinical operations use.
- **Outreach recommendations are AI-generated.** Review for compliance with FDA diversity guidance (2022) and local IRB requirements before implementation.

---

## Project structure

```
.
├── app.py                          # Streamlit entry point
├── cli.py                          # Argparse CLI
├── test_uc7.py                     # Offline self-check (no network, no LLM)
├── requirements.txt                # Pinned deps for Streamlit Cloud
├── pyproject.toml                  # Local uv project
├── .env.example                    # Environment variable template
├── .streamlit/
│   └── secrets.toml.example        # Streamlit secrets template
├── recruit/
│   ├── __init__.py
│   ├── llm.py                      # Multi-provider LLM client (st.secrets + env fallback)
│   ├── retrieval.py                # ClinicalTrials.gov v2 fetch + cache
│   ├── sites.py                    # Site/geography ranking + "why this site" rationale
│   ├── enrollment.py               # Enrollment projection and site allocation
│   ├── diversity.py                # Diversity gap core (TVD) + Synthea pool path
│   ├── geo_diversity.py            # Geography-linked diversity projection
│   ├── intl_benchmark.py           # International census benchmarks
│   ├── outreach.py                 # LLM outreach recommendations
│   ├── interpret.py                # Badges, confidence levels, executive summary
│   ├── report_export.py            # Markdown brief renderer
│   └── pipeline.py                 # Orchestrator -> RecruitmentReport
├── data/
│   └── benchmarks/
│       ├── us_census.json          # US Census 2020 national reference
│       ├── us_census_by_state.json # Per-state race/ethnicity
│       ├── disease_priors.json     # Disease-specific epidemiology priors
│       └── intl/                   # International benchmarks (Canada, UK, Netherlands)
└── scripts/
    └── generate_synthea_patients.py  # Synthea FHIR R4 generator
```

---

## Related tools

| Tool | Purpose |
|------|---------|
| [OHDSI/WebAPI](https://github.com/OHDSI/WebAPI) | OMOP CDM / RWD (Phase 4 swap-in) |
| [OHDSI/Atlas](https://github.com/OHDSI/Atlas) | Patient cohort definition |
| [synthetichealth/synthea](https://github.com/synthetichealth/synthea) | Full synthetic patient generator |
| [RyanWangZf/PyTrial](https://github.com/RyanWangZf/PyTrial) | Clinical trial ML benchmarks |
| [clinicalml/clinical_trial_parser](https://github.com/clinicalml/clinical_trial_parser) | Inclusion/exclusion criteria parsing |
| [microsoft/fhir-server](https://github.com/microsoft/fhir-server) | FHIR R4 server |
