"""Synthetic transaction tuples for the paycheck / rent tagging lab.

The tuple schema mirrors the real workflow: a student never sees raw
transactions, it sees a normalised descriptor plus code, direction, amount
bucket and history bucket. Latent truth is assigned by template family, so a
tuple's label is knowable to a careful human annotator and no descriptor string
is inherently ambiguous.

Writes data/{train,silver_test,gold_holdout}.jsonl. Audit slices are built by
build_audit.py from the training pool.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PAYCHECK, RENT, OTHER = "paycheck", "rent", "other"

# family -> (latent label, direction, codes, amount buckets, history buckets,
#            archetype weights, template list, sampling weight)
FAMILIES = {
    "employer_named": (
        PAYCHECK, "credit", ["PPD", "ACH"], ["medium", "high"], ["recurring", "recurring", "first_time"],
        {"bank": 1.0},
        ["{EMP} CORP PAYROLL", "{EMP} INC DIRECT DEP", "{EMP} LLC SALARY", "{EMP} HOLDINGS PAYROLL PPD"],
        0.16,
    ),
    "employer_opaque": (
        PAYCHECK, "credit", ["ACH", "PPD"], ["medium", "high"], ["recurring"],
        {"lender": 0.7, "bank": 0.3},
        ["WORKDAY PAY 4471", "CERIDIAN 8821", "DAYFORCE 4471", "PAYCOM 2201", "UKG 9931", "PAYLOCITY 4471"],
        0.06,
    ),
    "payroll_advance": (
        OTHER, "debit", ["POS", "WEB"], ["low", "medium"], ["recurring", "first_time", "first_time"],
        {"marketplace": 1.0},
        ["SQ *PAYROLL ADVANCE", "EARNIN PAYROLL ADV", "DAILYPAY PAYROLL CASHOUT",
         "PAYPAL *PAYROLL SVC", "BRIGIT PAYROLL ADV"],
        0.04,
    ),
    "landlord_named": (
        RENT, "debit", ["WEB", "ACH"], ["high", "very_high"], ["recurring"],
        {"bank": 0.6, "lender": 0.4},
        ["OAKRIDGE APARTMENTS RENT", "GREYSTONE PROPERTY MGMT RENT", "MAPLE COURT APARTMENTS",
         "RIVERBEND REALTY RENT"],
        0.16,
    ),
    "landlord_opaque": (
        RENT, "debit", ["ACH", "WEB"], ["high", "very_high"], ["recurring"],
        {"lender": 1.0},
        ["WESTDALE MGMT 8821", "TRICON RESIDENTIAL MGMT", "BLDG 4 MGMT", "HARBOR MGMT 4471"],
        0.03,
    ),
    "rent_like": (
        OTHER, "debit", ["WEB", "POS"], ["low", "medium", "high"], ["recurring", "first_time"],
        {"marketplace": 0.7, "lender": 0.3},
        ["STORAGE UNIT MONTHLY", "PARKING MGMT FEE", "HOA DUES 2201", "EQUIPMENT LEASE 4471",
         "COUNTY PROPERTY TAX", "PROPERTY INSURANCE PREM"],
        0.04,
    ),
    "transfer_in": (
        OTHER, "credit", ["XFER", "ACH"], ["low", "medium", "high"], ["first_time", "first_time", "recurring"],
        {"bank": 0.5, "marketplace": 0.5},
        ["ZELLE FROM M CORP", "WIRE IN 88213", "VENMO CASHOUT", "REFUND ACME CORP",
         "INTEREST PAYMENT", "DIVIDEND PAYOUT"],
        0.15,
    ),
    "merchant": (
        OTHER, "debit", ["POS", "WEB"], ["low", "medium"], ["first_time", "recurring"],
        {"marketplace": 1.0},
        ["TRADER JOES 4471", "SHELL OIL 88213", "NETFLIX SUBSCRIPTION", "UBER TRIP 2201",
         "AMAZON MKTPLACE", "CVS PHARMACY 9931", "STARBUCKS 4471", "DELTA AIR 8821"],
        0.36,
    ),
}

EMPLOYERS = ["ACME", "NORTHWIND", "BLUE HARBOR", "PINECREST", "SUMMIT", "REDWOOD", "ATLAS", "MERIDIAN"]
PREFIXES = ["", "", "", "POS ", "SQ *", "ACH DEBIT ", "XX4471 ", "PURCHASE "]
SUFFIXES = [" 4471", " 88213", " 2201", " 9931", "", " 4471 PP"]

AMOUNTS = {
    "low": (12, 220),
    "medium": (900, 4200),
    "high": (4200, 9800),
    "very_high": (9800, 34000),
}


def descriptor(rng: random.Random, template: str) -> str:
    text = template.replace("{EMP}", rng.choice(EMPLOYERS))
    text = rng.choice(PREFIXES) + text + rng.choice(SUFFIXES)
    if rng.random() < 0.25:
        text = text.lower()
    return text.strip()


def counterparty(desc: str) -> str:
    # stable key per merchant, as in the real tuple design
    stem = "".join(ch for ch in desc.lower() if ch.isalpha())[:12]
    return "cp_" + hashlib.sha1(stem.encode()).hexdigest()[:8]


def make_tuple(rng: random.Random, family: str) -> dict:
    label, direction, codes, amounts, histories, arch, templates, _ = FAMILIES[family]
    desc = descriptor(rng, rng.choice(templates))
    amount_bucket = rng.choice(amounts)
    lo, hi = AMOUNTS[amount_bucket]
    amount = round(rng.uniform(lo, hi), 2)
    arche = rng.choices(list(arch), weights=list(arch.values()))[0]
    return {
        "descriptor": desc,
        "direction": direction,
        "code": rng.choice(codes),
        "counterparty": counterparty(desc),
        "amount": amount,
        "amount_bucket": amount_bucket,
        "history_bucket": rng.choice(histories),
        "archetype": arche,
        "family": family,
        "label": label,
    }


def student_text(t: dict) -> str:
    return " | ".join([
        t["direction"], t["code"], t["descriptor"], t["amount_bucket"], t["history_bucket"],
    ])


def sample(rng: random.Random, n: int) -> list[dict]:
    families = list(FAMILIES)
    weights = [FAMILIES[f][7] for f in families]
    rows = []
    for _ in range(n):
        rows.append(make_tuple(rng, rng.choices(families, weights=weights)[0]))
    return rows


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


if __name__ == "__main__":
    rng = random.Random(20261207)
    write(ROOT / "train.jsonl", sample(rng, 24_000))
    write(ROOT / "silver_test.jsonl", sample(rng, 3_000))
    write(ROOT / "gold_holdout.jsonl", sample(rng, 3_000))
    print("train 24000  silver_test 3000  gold_holdout 3000")
