"""Generate Synthea-compatible FHIR R4 patient bundles with US Core race/ethnicity.

Produces one JSON file per patient in UC7/data/synthea/.
Intentionally uses a skewed demographic distribution so diversity gaps are
visible in the UC7 demo without real patient data.

Run from the UC7/ directory:
    python scripts/generate_synthea_patients.py
"""

import json
import random
import uuid
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "synthea"
N_PATIENTS = 300
SEED = 42

# --- demographic distributions (intentionally skewed to show gaps) ---
RACE_DIST = {
    "White": 0.72,
    "Black or African American": 0.08,
    "Asian": 0.10,
    "American Indian or Alaska Native": 0.02,
    "Native Hawaiian or Pacific Islander": 0.01,
    "Two or More Races": 0.04,
    "Other": 0.03,
}
ETHNICITY_DIST = {
    "Hispanic or Latino": 0.07,     # underpowered vs ~18.5% benchmark
    "Not Hispanic or Latino": 0.93,
}
GENDER_DIST = {"male": 0.62, "female": 0.38}  # female under-represented

CONDITION_CODES = [
    ("44054006", "Diabetes mellitus type 2"),
    ("38341003", "Hypertensive disorder"),
    ("195967001", "Asthma"),
    ("13645005", "Chronic obstructive lung disease"),
    ("84114007", "Heart failure"),
    ("53741008", "Coronary arteriosclerosis"),
    ("35489007", "Depressive disorder"),
    ("271737000", "Anemia"),
]

_RACE_URL = "http://hl7.org/fhir/us/core/StructureDefinition/us-core-race"
_ETHNICITY_URL = "http://hl7.org/fhir/us/core/StructureDefinition/us-core-ethnicity"
_RACE_SYSTEM = "urn:oid:2.16.840.1.113883.6.238"
_ETHNICITY_SYSTEM = "urn:oid:2.16.840.1.113883.6.238"

_RACE_CODES = {
    "White": "2106-3",
    "Black or African American": "2054-5",
    "Asian": "2028-9",
    "American Indian or Alaska Native": "1002-5",
    "Native Hawaiian or Pacific Islander": "2076-8",
    "Two or More Races": "2131-1",
    "Other": "2131-1",
}
_ETHNICITY_CODES = {
    "Hispanic or Latino": "2135-2",
    "Not Hispanic or Latino": "2186-5",
}


def _weighted_choice(rng: random.Random, dist: dict) -> str:
    keys = list(dist.keys())
    weights = [dist[k] for k in keys]
    return rng.choices(keys, weights=weights, k=1)[0]


def _race_extension(race: str) -> dict:
    code = _RACE_CODES.get(race, "2131-1")
    return {
        "url": _RACE_URL,
        "extension": [
            {
                "url": "ombCategory",
                "valueCoding": {
                    "system": _RACE_SYSTEM,
                    "code": code,
                    "display": race,
                },
            },
            {"url": "text", "valueString": race},
        ],
    }


def _ethnicity_extension(ethnicity: str) -> dict:
    code = _ETHNICITY_CODES.get(ethnicity, "2186-5")
    return {
        "url": _ETHNICITY_URL,
        "extension": [
            {
                "url": "ombCategory",
                "valueCoding": {
                    "system": _ETHNICITY_SYSTEM,
                    "code": code,
                    "display": ethnicity,
                },
            },
            {"url": "text", "valueString": ethnicity},
        ],
    }


def _build_bundle(
    pid: str,
    gender: str,
    birth_date: str,
    race: str,
    ethnicity: str,
    conditions: list[dict],
) -> dict:
    patient_resource = {
        "resourceType": "Patient",
        "id": pid,
        "meta": {
            "profile": [
                "http://hl7.org/fhir/us/core/StructureDefinition/us-core-patient"
            ]
        },
        "extension": [_race_extension(race), _ethnicity_extension(ethnicity)],
        "gender": gender,
        "birthDate": birth_date,
    }

    entries = [{"fullUrl": f"urn:uuid:{pid}", "resource": patient_resource}]

    for cond in conditions:
        cid = str(uuid.uuid4())
        entries.append({
            "fullUrl": f"urn:uuid:{cid}",
            "resource": {
                "resourceType": "Condition",
                "id": cid,
                "subject": {"reference": f"urn:uuid:{pid}"},
                "code": {
                    "coding": [{
                        "system": "http://snomed.info/sct",
                        "code": cond["code"],
                        "display": cond["display"],
                    }],
                    "text": cond["display"],
                },
                "clinicalStatus": {
                    "coding": [{
                        "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                        "code": "active",
                    }]
                },
            },
        })

    return {"resourceType": "Bundle", "type": "transaction", "entry": entries}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    for i in range(N_PATIENTS):
        pid = str(uuid.UUID(int=rng.getrandbits(128)))
        gender = _weighted_choice(rng, GENDER_DIST)
        race = _weighted_choice(rng, RACE_DIST)
        ethnicity = _weighted_choice(rng, ETHNICITY_DIST)

        year = rng.randint(1944, 2006)   # ages ~18-80 as of 2024
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        birth_date = f"{year}-{month:02d}-{day:02d}"

        n_cond = rng.randint(0, 3)
        cond_sample = rng.sample(CONDITION_CODES, min(n_cond, len(CONDITION_CODES)))
        conditions = [{"code": c[0], "display": c[1]} for c in cond_sample]

        bundle = _build_bundle(pid, gender, birth_date, race, ethnicity, conditions)
        fname = f"patient_{i:04d}_{pid[:8]}.json"
        (OUTPUT_DIR / fname).write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    total = len(list(OUTPUT_DIR.glob("*.json")))
    print(f"Generated {N_PATIENTS} patient bundles -> {OUTPUT_DIR}")
    print(f"Total files in data/synthea/: {total}")


if __name__ == "__main__":
    main()
