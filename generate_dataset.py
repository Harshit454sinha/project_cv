"""
Dataset Generator for Medicine Recommendation System
Generates a realistic synthetic dataset of medicines with compositions,
companies, prices, and substitute information.
"""

import pandas as pd
import numpy as np
import random
import json
import os

random.seed(42)
np.random.seed(42)

# ─── Salt / Composition Building Blocks ───────────────────────────────────────
SALTS = {
    "Paracetamol 500mg": {
        "category": "Analgesic/Antipyretic",
        "use": "Fever, mild to moderate pain",
        "base_price_range": (12, 40),
    },
    "Amoxicillin 500mg": {
        "category": "Antibiotic",
        "use": "Bacterial infections",
        "base_price_range": (45, 120),
    },
    "Ibuprofen 400mg": {
        "category": "NSAID",
        "use": "Pain, inflammation, fever",
        "base_price_range": (20, 65),
    },
    "Metformin 500mg": {
        "category": "Antidiabetic",
        "use": "Type 2 diabetes",
        "base_price_range": (30, 85),
    },
    "Atorvastatin 10mg": {
        "category": "Statin",
        "use": "High cholesterol",
        "base_price_range": (55, 160),
    },
    "Omeprazole 20mg": {
        "category": "Proton Pump Inhibitor",
        "use": "Acid reflux, ulcers",
        "base_price_range": (40, 130),
    },
    "Amlodipine 5mg": {
        "category": "Calcium Channel Blocker",
        "use": "Hypertension, angina",
        "base_price_range": (35, 110),
    },
    "Cetirizine 10mg": {
        "category": "Antihistamine",
        "use": "Allergies, hay fever",
        "base_price_range": (15, 55),
    },
    "Azithromycin 500mg": {
        "category": "Antibiotic",
        "use": "Respiratory infections",
        "base_price_range": (80, 220),
    },
    "Pantoprazole 40mg": {
        "category": "Proton Pump Inhibitor",
        "use": "GERD, peptic ulcer",
        "base_price_range": (50, 145),
    },
    "Losartan 50mg": {
        "category": "ARB",
        "use": "Hypertension, kidney protection",
        "base_price_range": (40, 120),
    },
    "Metoprolol 50mg": {
        "category": "Beta Blocker",
        "use": "Hypertension, heart failure",
        "base_price_range": (25, 90),
    },
    "Ciprofloxacin 500mg": {
        "category": "Antibiotic",
        "use": "UTI, respiratory infections",
        "base_price_range": (55, 150),
    },
    "Montelukast 10mg": {
        "category": "Leukotriene Antagonist",
        "use": "Asthma, allergic rhinitis",
        "base_price_range": (90, 260),
    },
    "Vitamin D3 60000IU": {
        "category": "Vitamin",
        "use": "Vitamin D deficiency",
        "base_price_range": (60, 180),
    },
    "Clopidogrel 75mg": {
        "category": "Antiplatelet",
        "use": "Heart attack prevention",
        "base_price_range": (70, 200),
    },
    "Glimepiride 2mg": {
        "category": "Antidiabetic",
        "use": "Type 2 diabetes",
        "base_price_range": (45, 130),
    },
    "Levothyroxine 50mcg": {
        "category": "Thyroid Hormone",
        "use": "Hypothyroidism",
        "base_price_range": (35, 100),
    },
    "Doxycycline 100mg": {
        "category": "Antibiotic",
        "use": "Acne, infections",
        "base_price_range": (40, 115),
    },
    "Sertraline 50mg": {
        "category": "SSRI Antidepressant",
        "use": "Depression, anxiety",
        "base_price_range": (80, 240),
    },
    "Diclofenac 50mg": {
        "category": "NSAID",
        "use": "Pain, arthritis",
        "base_price_range": (18, 60),
    },
    "Ranitidine 150mg": {
        "category": "H2 Blocker",
        "use": "Acid reflux, ulcers",
        "base_price_range": (20, 70),
    },
    "Metronidazole 400mg": {
        "category": "Antibiotic/Antiprotozoal",
        "use": "Bacterial/protozoal infections",
        "base_price_range": (25, 80),
    },
    "Aspirin 75mg": {
        "category": "Antiplatelet/NSAID",
        "use": "Heart attack prevention, pain",
        "base_price_range": (10, 45),
    },
    "Folic Acid 5mg": {
        "category": "Vitamin B",
        "use": "Pregnancy, anemia",
        "base_price_range": (8, 35),
    },
    "Pregabalin 75mg": {
        "category": "Anticonvulsant",
        "use": "Nerve pain, epilepsy",
        "base_price_range": (120, 350),
    },
    "Gabapentin 300mg": {
        "category": "Anticonvulsant",
        "use": "Nerve pain, seizures",
        "base_price_range": (95, 280),
    },
    "Tamsulosin 0.4mg": {
        "category": "Alpha Blocker",
        "use": "BPH, kidney stones",
        "base_price_range": (85, 230),
    },
    "Rabeprazole 20mg": {
        "category": "Proton Pump Inhibitor",
        "use": "GERD, H. pylori",
        "base_price_range": (55, 160),
    },
    "Rosuvastatin 10mg": {
        "category": "Statin",
        "use": "High cholesterol",
        "base_price_range": (75, 210),
    },
    "Paracetamol 650mg": {
        "category": "Analgesic/Antipyretic",
        "use": "Fever, moderate pain",
        "base_price_range": (18, 55),
    },
    "Amoxicillin 250mg + Clavulanate 125mg": {
        "category": "Antibiotic",
        "use": "Resistant bacterial infections",
        "base_price_range": (110, 320),
    },
    "Metformin 1000mg": {
        "category": "Antidiabetic",
        "use": "Type 2 diabetes",
        "base_price_range": (50, 140),
    },
    "Atorvastatin 20mg": {
        "category": "Statin",
        "use": "High cholesterol",
        "base_price_range": (70, 195),
    },
    "Amlodipine 10mg": {
        "category": "Calcium Channel Blocker",
        "use": "Hypertension",
        "base_price_range": (50, 145),
    },
}

# ─── Pharmaceutical Companies ─────────────────────────────────────────────────
COMPANIES = [
    {"name": "Sun Pharma", "tier": "premium", "price_multiplier": 1.4},
    {"name": "Cipla", "tier": "premium", "price_multiplier": 1.35},
    {"name": "Dr. Reddy's", "tier": "premium", "price_multiplier": 1.3},
    {"name": "Lupin", "tier": "premium", "price_multiplier": 1.3},
    {"name": "Zydus Cadila", "tier": "mid", "price_multiplier": 1.15},
    {"name": "Torrent Pharma", "tier": "mid", "price_multiplier": 1.2},
    {"name": "Alkem Labs", "tier": "mid", "price_multiplier": 1.1},
    {"name": "Abbott India", "tier": "premium", "price_multiplier": 1.5},
    {"name": "Pfizer India", "tier": "premium", "price_multiplier": 1.6},
    {"name": "GlaxoSmithKline", "tier": "premium", "price_multiplier": 1.55},
    {"name": "Mankind Pharma", "tier": "budget", "price_multiplier": 0.85},
    {"name": "Intas Pharma", "tier": "mid", "price_multiplier": 1.05},
    {"name": "Glenmark", "tier": "mid", "price_multiplier": 1.1},
    {"name": "Wockhardt", "tier": "mid", "price_multiplier": 1.15},
    {"name": "Aurobindo Pharma", "tier": "budget", "price_multiplier": 0.9},
    {"name": "IPCA Labs", "tier": "budget", "price_multiplier": 0.88},
    {"name": "Micro Labs", "tier": "budget", "price_multiplier": 0.82},
    {"name": "Emcure Pharma", "tier": "mid", "price_multiplier": 1.08},
    {"name": "Cadila Healthcare", "tier": "mid", "price_multiplier": 1.12},
    {"name": "Hetero Drugs", "tier": "budget", "price_multiplier": 0.80},
    {"name": "Strides Pharma", "tier": "mid", "price_multiplier": 1.0},
    {"name": "FDC Limited", "tier": "budget", "price_multiplier": 0.87},
    {"name": "Elder Pharma", "tier": "budget", "price_multiplier": 0.85},
    {"name": "Aristo Pharma", "tier": "budget", "price_multiplier": 0.78},
    {"name": "Medley Pharma", "tier": "budget", "price_multiplier": 0.82},
]

# ─── Brand Name Prefixes / Suffixes by Company ────────────────────────────────
BRAND_PATTERNS = {
    "Sun Pharma": ["Sun", "Sol", "Pan", "Cef"],
    "Cipla": ["Cip", "Cip-", "Cipla"],
    "Dr. Reddy's": ["Redt", "Reddy", "Red"],
    "Lupin": ["Lup", "Lupic"],
    "Zydus Cadila": ["Zyd", "Cad", "Zyc"],
    "Torrent Pharma": ["Tor", "Torr"],
    "Alkem Labs": ["Alk", "Alchem"],
    "Abbott India": ["Abb", "Abt"],
    "Pfizer India": ["Pfiz", "Pfi"],
    "GlaxoSmithKline": ["GSK", "Glax"],
    "Mankind Pharma": ["Man", "Kind"],
    "Intas Pharma": ["Int", "Inta"],
    "Glenmark": ["Glen", "Gln"],
    "Wockhardt": ["Wock", "Wkh"],
    "Aurobindo Pharma": ["Auro", "Aur"],
    "IPCA Labs": ["IPC", "Ipca"],
    "Micro Labs": ["Micro", "Mic"],
    "Emcure Pharma": ["Emc", "Em"],
    "Cadila Healthcare": ["Cadi", "Cal"],
    "Hetero Drugs": ["Het", "Htd"],
    "Strides Pharma": ["Str", "Strd"],
    "FDC Limited": ["FDC"],
    "Elder Pharma": ["Eld", "Eldr"],
    "Aristo Pharma": ["Aris", "Ari"],
    "Medley Pharma": ["Med", "Mdl"],
}

SALT_SHORT = {
    "Paracetamol 500mg": "mol",
    "Amoxicillin 500mg": "mox",
    "Ibuprofen 400mg": "bru",
    "Metformin 500mg": "form",
    "Atorvastatin 10mg": "vas",
    "Omeprazole 20mg": "prz",
    "Amlodipine 5mg": "lod",
    "Cetirizine 10mg": "riz",
    "Azithromycin 500mg": "azit",
    "Pantoprazole 40mg": "pan",
    "Losartan 50mg": "sar",
    "Metoprolol 50mg": "tol",
    "Ciprofloxacin 500mg": "cip",
    "Montelukast 10mg": "mont",
    "Vitamin D3 60000IU": "vit",
    "Clopidogrel 75mg": "clop",
    "Glimepiride 2mg": "gli",
    "Levothyroxine 50mcg": "lev",
    "Doxycycline 100mg": "dox",
    "Sertraline 50mg": "sert",
    "Diclofenac 50mg": "dic",
    "Ranitidine 150mg": "ran",
    "Metronidazole 400mg": "metz",
    "Aspirin 75mg": "asp",
    "Folic Acid 5mg": "fol",
    "Pregabalin 75mg": "gab",
    "Gabapentin 300mg": "gaba",
    "Tamsulosin 0.4mg": "tam",
    "Rabeprazole 20mg": "rabe",
    "Rosuvastatin 10mg": "rosu",
    "Paracetamol 650mg": "mol6",
    "Amoxicillin 250mg + Clavulanate 125mg": "clav",
    "Metformin 1000mg": "form1",
    "Atorvastatin 20mg": "vas2",
    "Amlodipine 10mg": "lod1",
}

DOSAGE_FORMS = ["Tablet", "Capsule", "Syrup", "Injection", "Cream", "Gel", "Drops"]
PACK_SIZES = [10, 15, 20, 30, 60]


def generate_brand_name(company_name, salt_key):
    prefix_list = BRAND_PATTERNS.get(company_name, ["Gen"])
    prefix = random.choice(prefix_list)
    suffix = SALT_SHORT.get(salt_key, "med")
    # Occasionally capitalize middle
    variants = [
        f"{prefix}{suffix}".capitalize(),
        f"{prefix}-{suffix}".capitalize(),
        f"{prefix}{suffix.upper()}",
        f"{prefix.upper()}{suffix}".capitalize(),
    ]
    return random.choice(variants)


def generate_dataset():
    records = []
    medicine_id = 1

    for salt_key, salt_info in SALTS.items():
        # Pick 5–8 companies for each salt
        n_companies = random.randint(5, min(8, len(COMPANIES)))
        selected = random.sample(COMPANIES, n_companies)

        base_low, base_high = salt_info["base_price_range"]
        base_price = random.uniform(base_low, base_high)

        brand_names = []
        for company in selected:
            brand = generate_brand_name(company["name"], salt_key)
            brand_names.append(brand)

        for idx, company in enumerate(selected):
            pack_size = random.choice(PACK_SIZES)
            price = round(base_price * company["price_multiplier"] * random.uniform(0.92, 1.08), 2)
            price_per_unit = round(price / pack_size, 2)

            # Substitutes = other brands with same salt
            other_brands = [b for j, b in enumerate(brand_names) if j != idx]
            substitutes = "|".join(other_brands[:4])

            records.append({
                "medicine_id": medicine_id,
                "medicine_name": brand_names[idx],
                "composition": salt_key,
                "company": company["name"],
                "company_tier": company["tier"],
                "price": price,
                "pack_size": pack_size,
                "price_per_unit": price_per_unit,
                "dosage_form": random.choice(["Tablet", "Capsule"]),
                "category": salt_info["category"],
                "use_case": salt_info["use"],
                "is_prescription_required": random.choice([True, False]),
                "availability": random.choice(["High", "Medium", "High", "High"]),
                "substitute_medicines": substitutes,
            })
            medicine_id += 1

    df = pd.DataFrame(records)
    df.to_csv("/home/claude/medicine-recommendation-system/data/medicines.csv", index=False)
    print(f"✅  Dataset generated: {len(df)} medicines across {len(SALTS)} compositions")
    print(f"    Columns: {list(df.columns)}")
    print(df.head(3).to_string())
    return df


if __name__ == "__main__":
    generate_dataset()
