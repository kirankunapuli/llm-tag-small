"""Synthetic transaction tuples for the paycheck / rent tagging lab.

A tuple is what a routing layer sees after normalisation: direction, transaction
code, normalised descriptor, amount bucket and history bucket. Latent truth is
assigned by template family, so every tuple is knowable to a careful human
annotator, and no descriptor is inherently ambiguous.

Twenty-five families in three groups: families whose wording carries the answer,
families that pay properly but never say a keyword the teacher looks for, and
families that say the keyword but mean something else. The last two groups are
where silver labels go wrong.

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
#            archetype weights, template list, relative sampling weight)
FAMILIES = {
    # ---- labelled, keyword present -------------------------------------
    "employer_named": (
        PAYCHECK, "credit", ["PPD", "ACH"], ["medium", "high"], ["recurring", "recurring", "first_time"],
        {"bank": 1.0},
        ["{EMP} CORP PAYROLL", "{EMP} INC DIRECT DEP", "{EMP} LLC SALARY", "{EMP} HOLDINGS PAYROLL PPD",
         "{EMP} GROUP PAYROLL", "{EMP} SYSTEMS DIRECT DEP"],
        0.14,
    ),
    "payroll_brand": (
        PAYCHECK, "credit", ["PPD", "ACH"], ["medium", "high"], ["recurring"],
        {"bank": 0.7, "lender": 0.3},
        ["GUSTO PAYROLL", "ADP PAYROLL DIRECT DEP", "PAYCHEX DIRECT DEP", "DEEL SALARY PAYMENT",
         "RIPPLING PAYROLL", "JUSTWORKS DIRECT DEP"],
        0.05,
    ),
    "landlord_named": (
        RENT, "debit", ["WEB", "ACH"], ["high", "very_high"], ["recurring"],
        {"bank": 0.6, "lender": 0.4},
        ["OAKRIDGE APARTMENTS RENT", "GREYSTONE PROPERTY MGMT RENT", "MAPLE COURT APARTMENTS",
         "RIVERBEND REALTY RENT", "SUNSET TERRACE APARTMENTS", "ELM STREET RENT"],
        0.12,
    ),
    "rent_brand": (
        RENT, "debit", ["ACH", "WEB"], ["high", "very_high"], ["recurring"],
        {"lender": 0.6, "bank": 0.4},
        ["AVALON RENT PAYMENT", "EQUITY RESIDENTIAL RENT", "CAMDEN RENT ONLINE",
         "INVITATION HOMES RENT", "PROGRESS RESIDENTIAL RENT"],
        0.04,
    ),
    # ---- labelled, keyword absent --------------------------------------
    "employer_opaque": (
        PAYCHECK, "credit", ["ACH", "PPD"], ["medium", "high"], ["recurring"],
        {"lender": 0.7, "bank": 0.3},
        ["WORKDAY PAY 4471", "CERIDIAN 8821", "DAYFORCE 4471", "PAYCOM 2201", "UKG 9931", "PAYLOCITY 4471"],
        0.05,
    ),
    "gig_payout": (
        PAYCHECK, "credit", ["ACH", "XFER"], ["medium", "high"], ["recurring", "first_time"],
        {"marketplace": 1.0},
        ["STRIPE TRANSFER PAYOUT", "UPWORK PAYOUT 4471", "ETSY PAYOUT 88213", "SHOPIFY PAYOUT 2201",
         "FIVERR EARNINGS 9931", "DOORDASH PAYOUT"],
        0.03,
    ),
    "payroll_spelled": (
        PAYCHECK, "credit", ["ACH", "PPD"], ["medium", "high"], ["recurring"],
        {"bank": 0.5, "lender": 0.5},
        ["PAY ROLL DEP 4471", "PAYRLL CREDIT 8821", "SALRY DEP ACME", "WAGE CREDIT 2201",
         "COMPENSATION 9931"],
        0.02,
    ),
    "employer_llc": (
        PAYCHECK, "credit", ["ACH"], ["medium", "high"], ["recurring"],
        {"lender": 0.8, "bank": 0.2},
        ["NORTHWIND HOLDCO LLC 8821", "SUMMIT OPS LLC 4471", "MERIDIAN VENTURES 2201",
         "ATLAS PARTNERS 9931"],
        0.02,
    ),
    "landlord_opaque": (
        RENT, "debit", ["ACH", "WEB"], ["high", "very_high"], ["recurring"],
        {"lender": 1.0},
        ["WESTDALE MGMT 8821", "TRICON RESIDENTIAL MGMT", "BLDG 4 MGMT", "HARBOR MGMT 4471",
         "L PARK MGMT 2201"],
        0.04,
    ),
    "landlord_portal": (
        RENT, "debit", ["WEB", "ACH"], ["high", "very_high"], ["recurring"],
        {"lender": 1.0},
        ["APTS 8821 PMT", "RESIDENCE 4471 PMT", "TENANT CLOUD 2201", "UNIT 12B PAYMENT",
         "HOUSING CO 9931"],
        0.02,
    ),
    "rent_lease": (
        RENT, "debit", ["ACH"], ["high", "very_high"], ["recurring"],
        {"lender": 0.7, "bank": 0.3},
        ["MONTHLY HOUSING PMT", "LEASE PMT 8821", "DWELLING PMT 4471", "TENANCY 2201"],
        0.02,
    ),
    # ---- other, keyword conflict ---------------------------------------
    "payroll_advance": (
        OTHER, "debit", ["POS", "WEB"], ["low", "medium"], ["recurring", "first_time", "first_time"],
        {"marketplace": 1.0},
        ["SQ *PAYROLL ADVANCE", "EARNIN PAYROLL ADV", "DAILYPAY PAYROLL CASHOUT",
         "PAYPAL *PAYROLL SVC", "BRIGIT PAYROLL ADV"],
        0.04,
    ),
    "rent_like": (
        OTHER, "debit", ["WEB", "POS"], ["low", "medium", "high"], ["recurring", "first_time"],
        {"marketplace": 0.7, "lender": 0.3},
        ["STORAGE UNIT MONTHLY", "PARKING MGMT FEE", "HOA DUES 2201", "EQUIPMENT LEASE 4471",
         "COUNTY PROPERTY TAX", "PROPERTY INSURANCE PREM", "EXTRA SPACE STORAGE RENT"],
        0.04,
    ),
    "payroll_reversal": (
        OTHER, "debit", ["ACH", "PPD"], ["medium", "high"], ["first_time"],
        {"bank": 0.6, "lender": 0.4},
        ["PAYROLL REVERSAL ACME", "PAYROLL CORRECTION 4471", "SALARY REVERSAL 8821",
         "DIRECT DEP RETURN"],
        0.02,
    ),
    "rent_reversal": (
        OTHER, "credit", ["ACH", "WEB"], ["high"], ["first_time"],
        {"lender": 1.0},
        ["RENT REFUND CREDIT", "APARTMENT DEPOSIT REFUND", "LEASE REFUND 4471"],
        0.02,
    ),
    # ---- other, no conflict --------------------------------------------
    "merchant": (
        OTHER, "debit", ["POS", "WEB"], ["low", "medium"], ["first_time", "recurring"],
        {"marketplace": 1.0},
        ["TRADER JOES 4471", "SHELL OIL 88213", "NETFLIX SUBSCRIPTION", "UBER TRIP 2201",
         "AMAZON MKTPLACE", "CVS PHARMACY 9931", "STARBUCKS 4471", "DELTA AIR 8821",
         "WHOLE FOODS 2201", "HOME DEPOT 4471", "TARGET STORE 8821", "COSTCO WHSE 9931"],
        0.10,
    ),
    "utility_bill": (
        OTHER, "debit", ["WEB", "ACH"], ["low", "medium"], ["recurring"],
        {"marketplace": 1.0},
        ["CITY WATER UTILITY PMT", "PG&E ENERGY 4471", "COMCAST INTERNET", "VERIZON WIRELESS",
         "DUKE ENERGY 8821"],
        0.04,
    ),
    "insurance": (
        OTHER, "debit", ["ACH", "WEB"], ["low", "medium"], ["recurring"],
        {"lender": 0.5, "marketplace": 0.5},
        ["STATE FARM INSURANCE PREM", "GEICO AUTO PREM", "ALLSTATE POLICY PMT", "LEMONADE RENTERS INS"],
        0.03,
    ),
    "transfer_in": (
        OTHER, "credit", ["XFER", "ACH"], ["low", "medium", "high"], ["first_time", "first_time", "recurring"],
        {"bank": 0.5, "marketplace": 0.5},
        ["ZELLE FROM M CORP", "WIRE IN 88213", "VENMO CASHOUT", "REFUND ACME CORP",
         "INTEREST PAYMENT", "DIVIDEND PAYOUT", "TAX REFUND IRS"],
        0.10,
    ),
    "refund": (
        OTHER, "credit", ["POS", "WEB"], ["low", "medium"], ["first_time"],
        {"marketplace": 1.0},
        ["AMAZON REFUND 4471", "TARGET RETURN 8821", "AIRLINE REFUND 2201", "HOTEL CREDIT 9931"],
        0.03,
    ),
    "cash": (
        OTHER, "credit", ["ATM", "XFER"], ["low", "medium"], ["first_time", "recurring"],
        {"bank": 1.0},
        ["ATM CASH DEPOSIT", "BRANCH DEPOSIT 4471", "CASH DEP 8821", "TELLER DEPOSIT"],
        0.03,
    ),
    "subscription": (
        OTHER, "debit", ["WEB", "POS"], ["low"], ["recurring"],
        {"marketplace": 1.0},
        ["SPOTIFY USA", "ICLOUD STORAGE", "NYT DIGITAL SUB", "ADOBE CREATIVE CLOUD", "HULU SUBSCRIPTION"],
        0.03,
    ),
    "mortgage": (
        OTHER, "debit", ["ACH", "WEB"], ["high", "very_high"], ["recurring"],
        {"bank": 0.6, "lender": 0.4},
        ["WELLS FARGO MORTGAGE PMT", "CHASE HOME LOAN 4471", "ROCKET MORTGAGE 8821",
         "LOAN SERVICING PMT"],
        0.03,
    ),
    "tuition": (
        OTHER, "debit", ["WEB", "ACH"], ["high", "very_high"], ["recurring", "first_time"],
        {"bank": 1.0},
        ["UNIVERSITY TUITION PMT", "SCHOOL FEE 4471", "COLLEGE BURSAR 8821", "DAYCARE MONTHLY"],
        0.02,
    ),
    "charity": (
        OTHER, "debit", ["WEB", "ACH"], ["low", "medium"], ["recurring", "first_time"],
        {"bank": 1.0},
        ["RED CROSS DONATION", "GOFUNDME CONTRIB", "UNICEF DONATION", "CHURCH TITHE 4471"],
        0.02,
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
    print(f"train 24000  silver_test 3000  gold_holdout 3000  families {len(FAMILIES)}")
