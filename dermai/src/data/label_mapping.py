"""
DermAI — Disease Label Mapping & Taxonomy System
Maps all label variants across 5 datasets to 24 canonical disease classes
with medical metadata including risk levels, malignancy flags, and urgency.

Usage:
    from src.data.label_mapping import LabelMapper

    mapper = LabelMapper()
    canonical = mapper.map_label("MEL", dataset_source="isic_2019")
    # Returns: "Melanoma"

    risk = mapper.get_risk_level("Melanoma")
    # Returns: "URGENT"

    weights = mapper.get_class_weights()
    # Returns: torch.Tensor of inverse frequency weights
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Optional

import numpy as np

logger = logging.getLogger("dermai.label_mapping")

# ============================================================
# MASTER CLASS MAP
# Maps ALL known label variants → 24 canonical class names
# ============================================================
MASTER_CLASS_MAP: dict[str, str] = {
    # -------------------------------------------------------
    # Tier 1: Life-threatening / Common (10 classes)
    # -------------------------------------------------------

    # --- Melanoma ---
    "melanoma": "Melanoma",
    "mel": "Melanoma",
    "MEL": "Melanoma",
    "MELANOMA": "Melanoma",
    "Melanoma": "Melanoma",
    "malignant melanoma": "Melanoma",
    "superficial spreading melanoma": "Melanoma",
    "nodular melanoma": "Melanoma",
    "lentigo maligna melanoma": "Melanoma",
    "acral melanoma": "Melanoma",
    "amelanotic melanoma": "Melanoma",
    "melanoma in situ": "Melanoma",
    "melanoma (in situ)": "Melanoma",
    "melanoma (invasive)": "Melanoma",
    "melanoma metastasis": "Melanoma",
    "cutaneous melanoma": "Melanoma",

    # --- Basal Cell Carcinoma ---
    "basal cell carcinoma": "Basal Cell Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "BCC": "Basal Cell Carcinoma",
    "Basal Cell Carcinoma": "Basal Cell Carcinoma",
    "basal cell": "Basal Cell Carcinoma",
    "basal-cell carcinoma": "Basal Cell Carcinoma",
    "nodular bcc": "Basal Cell Carcinoma",
    "superficial bcc": "Basal Cell Carcinoma",
    "morphoeic bcc": "Basal Cell Carcinoma",
    "pigmented bcc": "Basal Cell Carcinoma",
    "basaloid carcinoma": "Basal Cell Carcinoma",

    # --- Squamous Cell Carcinoma ---
    "squamous cell carcinoma": "Squamous Cell Carcinoma",
    "scc": "Squamous Cell Carcinoma",
    "SCC": "Squamous Cell Carcinoma",
    "Squamous Cell Carcinoma": "Squamous Cell Carcinoma",
    "squamous cell": "Squamous Cell Carcinoma",
    "squamous-cell carcinoma": "Squamous Cell Carcinoma",
    "cutaneous scc": "Squamous Cell Carcinoma",
    "keratoacanthoma": "Squamous Cell Carcinoma",
    "bowen's disease": "Squamous Cell Carcinoma",
    "bowens disease": "Squamous Cell Carcinoma",
    "bowen disease": "Squamous Cell Carcinoma",
    "squamous cell carcinoma in situ": "Squamous Cell Carcinoma",

    # --- Actinic Keratosis ---
    "actinic keratosis": "Actinic Keratosis",
    "ak": "Actinic Keratosis",
    "AK": "Actinic Keratosis",
    "AKIEC": "Actinic Keratosis",
    "akiec": "Actinic Keratosis",
    "Actinic Keratosis": "Actinic Keratosis",
    "actinic keratoses": "Actinic Keratosis",
    "solar keratosis": "Actinic Keratosis",
    "actinic cheilitis": "Actinic Keratosis",
    "intraepithelial carcinoma": "Actinic Keratosis",

    # --- Melanocytic Nevi ---
    "melanocytic nevi": "Melanocytic Nevi",
    "nevi": "Melanocytic Nevi",
    "nevus": "Melanocytic Nevi",
    "nv": "Melanocytic Nevi",
    "NV": "Melanocytic Nevi",
    "Melanocytic Nevi": "Melanocytic Nevi",
    "melanocytic nevus": "Melanocytic Nevi",
    "mole": "Melanocytic Nevi",
    "compound nevus": "Melanocytic Nevi",
    "junctional nevus": "Melanocytic Nevi",
    "intradermal nevus": "Melanocytic Nevi",
    "blue nevus": "Melanocytic Nevi",
    "spitz nevus": "Melanocytic Nevi",
    "dysplastic nevus": "Melanocytic Nevi",
    "atypical nevus": "Melanocytic Nevi",
    "clark nevus": "Melanocytic Nevi",
    "congenital nevus": "Melanocytic Nevi",
    "halo nevus": "Melanocytic Nevi",
    "reed nevus": "Melanocytic Nevi",

    # --- Psoriasis ---
    "psoriasis": "Psoriasis",
    "Psoriasis": "Psoriasis",
    "plaque psoriasis": "Psoriasis",
    "guttate psoriasis": "Psoriasis",
    "pustular psoriasis": "Psoriasis",
    "inverse psoriasis": "Psoriasis",
    "erythrodermic psoriasis": "Psoriasis",
    "nail psoriasis": "Psoriasis",
    "scalp psoriasis": "Psoriasis",
    "palmoplantar psoriasis": "Psoriasis",
    "psoriatic": "Psoriasis",

    # --- Eczema / Atopic Dermatitis ---
    "eczema": "Eczema/Atopic Dermatitis",
    "Eczema": "Eczema/Atopic Dermatitis",
    "atopic dermatitis": "Eczema/Atopic Dermatitis",
    "Atopic Dermatitis": "Eczema/Atopic Dermatitis",
    "eczema/atopic dermatitis": "Eczema/Atopic Dermatitis",
    "dermatitis": "Eczema/Atopic Dermatitis",
    "nummular eczema": "Eczema/Atopic Dermatitis",
    "dyshidrotic eczema": "Eczema/Atopic Dermatitis",
    "stasis dermatitis": "Eczema/Atopic Dermatitis",
    "neurodermatitis": "Eczema/Atopic Dermatitis",
    "asteatotic eczema": "Eczema/Atopic Dermatitis",

    # --- Dermatofibroma ---
    "dermatofibroma": "Dermatofibroma",
    "df": "Dermatofibroma",
    "DF": "Dermatofibroma",
    "Dermatofibroma": "Dermatofibroma",
    "fibrous histiocytoma": "Dermatofibroma",
    "histiocytoma": "Dermatofibroma",

    # --- Vascular Lesion ---
    "vascular lesion": "Vascular Lesion",
    "vasc": "Vascular Lesion",
    "VASC": "Vascular Lesion",
    "Vascular Lesion": "Vascular Lesion",
    "angioma": "Vascular Lesion",
    "hemangioma": "Vascular Lesion",
    "cherry angioma": "Vascular Lesion",
    "pyogenic granuloma": "Vascular Lesion",
    "angiokeratoma": "Vascular Lesion",
    "spider angioma": "Vascular Lesion",
    "port wine stain": "Vascular Lesion",
    "telangiectasia": "Vascular Lesion",
    "venous lake": "Vascular Lesion",
    "vascular": "Vascular Lesion",

    # --- Benign Keratosis ---
    "benign keratosis": "Benign Keratosis",
    "bkl": "Benign Keratosis",
    "BKL": "Benign Keratosis",
    "Benign Keratosis": "Benign Keratosis",
    "seborrheic keratosis": "Benign Keratosis",
    "solar lentigo": "Benign Keratosis",
    "lentigo": "Benign Keratosis",
    "lichen planus-like keratosis": "Benign Keratosis",
    "lichenoid keratosis": "Benign Keratosis",
    "seborrheic keratoses": "Benign Keratosis",
    "seborrhoeic keratosis": "Benign Keratosis",
    "age spot": "Benign Keratosis",
    "liver spot": "Benign Keratosis",
    "stucco keratosis": "Benign Keratosis",

    # -------------------------------------------------------
    # Tier 2: Extended (14 classes)
    # -------------------------------------------------------

    # --- Acne ---
    "acne": "Acne",
    "Acne": "Acne",
    "acne vulgaris": "Acne",
    "cystic acne": "Acne",
    "comedonal acne": "Acne",
    "nodulocystic acne": "Acne",
    "acne keloidalis": "Acne",
    "acne rosacea": "Acne",

    # --- Rosacea ---
    "rosacea": "Rosacea",
    "Rosacea": "Rosacea",
    "erythematotelangiectatic rosacea": "Rosacea",
    "papulopustular rosacea": "Rosacea",
    "phymatous rosacea": "Rosacea",
    "ocular rosacea": "Rosacea",
    "rhinophyma": "Rosacea",

    # --- Vitiligo ---
    "vitiligo": "Vitiligo",
    "Vitiligo": "Vitiligo",
    "segmental vitiligo": "Vitiligo",
    "non-segmental vitiligo": "Vitiligo",
    "generalized vitiligo": "Vitiligo",
    "universal vitiligo": "Vitiligo",

    # --- Fungal Infection ---
    "fungal infection": "Fungal Infection",
    "Fungal Infection": "Fungal Infection",
    "tinea": "Fungal Infection",
    "tinea corporis": "Fungal Infection",
    "tinea pedis": "Fungal Infection",
    "tinea cruris": "Fungal Infection",
    "tinea capitis": "Fungal Infection",
    "tinea versicolor": "Fungal Infection",
    "pityriasis versicolor": "Fungal Infection",
    "ringworm": "Fungal Infection",
    "candidiasis": "Fungal Infection",
    "onychomycosis": "Fungal Infection",
    "athletes foot": "Fungal Infection",
    "athlete's foot": "Fungal Infection",
    "dermatophytosis": "Fungal Infection",
    "cutaneous candidiasis": "Fungal Infection",

    # --- Bacterial Infection ---
    "bacterial infection": "Bacterial Infection",
    "Bacterial Infection": "Bacterial Infection",
    "cellulitis": "Bacterial Infection",
    "impetigo": "Bacterial Infection",
    "folliculitis": "Bacterial Infection",
    "abscess": "Bacterial Infection",
    "furuncle": "Bacterial Infection",
    "carbuncle": "Bacterial Infection",
    "erysipelas": "Bacterial Infection",
    "paronychia": "Bacterial Infection",
    "staphylococcal scalded skin": "Bacterial Infection",

    # --- Viral Infection ---
    "viral infection": "Viral Infection",
    "Viral Infection": "Viral Infection",
    "wart": "Viral Infection",
    "warts": "Viral Infection",
    "verruca": "Viral Infection",
    "verruca vulgaris": "Viral Infection",
    "molluscum contagiosum": "Viral Infection",
    "herpes simplex": "Viral Infection",
    "herpes zoster": "Viral Infection",
    "shingles": "Viral Infection",
    "cold sore": "Viral Infection",
    "plantar wart": "Viral Infection",
    "flat wart": "Viral Infection",
    "genital wart": "Viral Infection",
    "condyloma": "Viral Infection",
    "hand foot and mouth": "Viral Infection",
    "chickenpox": "Viral Infection",
    "varicella": "Viral Infection",

    # --- Urticaria ---
    "urticaria": "Urticaria",
    "Urticaria": "Urticaria",
    "hives": "Urticaria",
    "chronic urticaria": "Urticaria",
    "acute urticaria": "Urticaria",
    "angioedema": "Urticaria",
    "cholinergic urticaria": "Urticaria",
    "dermographism": "Urticaria",
    "pressure urticaria": "Urticaria",

    # --- Contact Dermatitis ---
    "contact dermatitis": "Contact Dermatitis",
    "Contact Dermatitis": "Contact Dermatitis",
    "allergic contact dermatitis": "Contact Dermatitis",
    "irritant contact dermatitis": "Contact Dermatitis",
    "photocontact dermatitis": "Contact Dermatitis",
    "occupational dermatitis": "Contact Dermatitis",

    # --- Alopecia Areata ---
    "alopecia areata": "Alopecia Areata",
    "Alopecia Areata": "Alopecia Areata",
    "alopecia totalis": "Alopecia Areata",
    "alopecia universalis": "Alopecia Areata",
    "alopecia": "Alopecia Areata",
    "patchy alopecia": "Alopecia Areata",

    # --- Lupus Cutaneous ---
    "lupus": "Lupus Cutaneous",
    "Lupus Cutaneous": "Lupus Cutaneous",
    "cutaneous lupus": "Lupus Cutaneous",
    "discoid lupus": "Lupus Cutaneous",
    "subacute cutaneous lupus": "Lupus Cutaneous",
    "lupus erythematosus": "Lupus Cutaneous",
    "discoid lupus erythematosus": "Lupus Cutaneous",
    "systemic lupus erythematosus": "Lupus Cutaneous",
    "dle": "Lupus Cutaneous",
    "sle": "Lupus Cutaneous",

    # --- Lichen Planus ---
    "lichen planus": "Lichen Planus",
    "Lichen Planus": "Lichen Planus",
    "oral lichen planus": "Lichen Planus",
    "cutaneous lichen planus": "Lichen Planus",
    "hypertrophic lichen planus": "Lichen Planus",
    "lichen planopilaris": "Lichen Planus",
    "lichen striatus": "Lichen Planus",

    # --- Scabies ---
    "scabies": "Scabies",
    "Scabies": "Scabies",
    "sarcoptes scabiei": "Scabies",
    "crusted scabies": "Scabies",
    "norwegian scabies": "Scabies",

    # --- Seborrheic Dermatitis ---
    "seborrheic dermatitis": "Seborrheic Dermatitis",
    "Seborrheic Dermatitis": "Seborrheic Dermatitis",
    "seborrhoea": "Seborrheic Dermatitis",
    "seborrhea": "Seborrheic Dermatitis",
    "dandruff": "Seborrheic Dermatitis",
    "cradle cap": "Seborrheic Dermatitis",
    "seborrhoeic dermatitis": "Seborrheic Dermatitis",

    # --- Normal / Healthy ---
    "normal": "Normal/Healthy",
    "Normal": "Normal/Healthy",
    "healthy": "Normal/Healthy",
    "Healthy": "Normal/Healthy",
    "Normal/Healthy": "Normal/Healthy",
    "no lesion": "Normal/Healthy",
    "benign": "Normal/Healthy",
    "none": "Normal/Healthy",
    "negative": "Normal/Healthy",

    # -------------------------------------------------------
    # ISIC-specific short codes (catch-all)
    # -------------------------------------------------------
    "UNK": "Normal/Healthy",  # ISIC unknown class
}

# ============================================================
# CLASS METADATA
# Medical metadata for each of the 24 canonical classes
# ============================================================
CLASS_METADATA: dict[str, dict] = {
    "Melanoma": {
        "display_name": "Melanoma",
        "tier": 1,
        "risk_level": "URGENT",
        "is_malignant": True,
        "typical_appearance_description": (
            "Asymmetric lesion with irregular borders, multiple colors (brown, black, red, white, blue), "
            "diameter >6mm, evolving over time. Can appear as a new or changing mole."
        ),
        "abcde_relevance": "A (Asymmetry), B (Border), C (Color), D (Diameter), E (Evolution) — all applicable",
        "urgency_days": 7,
    },
    "Basal Cell Carcinoma": {
        "display_name": "Basal Cell Carcinoma",
        "tier": 1,
        "risk_level": "HIGH",
        "is_malignant": True,
        "typical_appearance_description": (
            "Pearly, flesh-colored or pinkish bump with visible blood vessels. May have a central "
            "depression or ulceration. Slow-growing, commonly on sun-exposed areas."
        ),
        "abcde_relevance": "B (Border irregularity) — most relevant",
        "urgency_days": 30,
    },
    "Squamous Cell Carcinoma": {
        "display_name": "Squamous Cell Carcinoma",
        "tier": 1,
        "risk_level": "HIGH",
        "is_malignant": True,
        "typical_appearance_description": (
            "Firm, red nodule or flat lesion with a scaly, crusted surface. May ulcerate. "
            "Commonly on sun-exposed areas: face, ears, hands."
        ),
        "abcde_relevance": "E (Evolution) — watch for growth and change",
        "urgency_days": 21,
    },
    "Actinic Keratosis": {
        "display_name": "Actinic Keratosis",
        "tier": 1,
        "risk_level": "MEDIUM",
        "is_malignant": False,
        "typical_appearance_description": (
            "Rough, scaly patch on sun-damaged skin. Pink, red, or brown. "
            "Sandpaper-like texture. Pre-cancerous — can progress to SCC."
        ),
        "abcde_relevance": "E (Evolution) — monitor for progression to SCC",
        "urgency_days": 60,
    },
    "Melanocytic Nevi": {
        "display_name": "Melanocytic Nevi (Moles)",
        "tier": 1,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Uniform brown/tan spots, round or oval, well-defined borders. "
            "Symmetric, single color. Common benign skin growths."
        ),
        "abcde_relevance": "All ABCDE criteria should be normal (symmetric, regular, uniform)",
        "urgency_days": 365,
    },
    "Psoriasis": {
        "display_name": "Psoriasis",
        "tier": 1,
        "risk_level": "MEDIUM",
        "is_malignant": False,
        "typical_appearance_description": (
            "Red, raised patches covered with silvery-white scales. "
            "Commonly on elbows, knees, scalp. Well-demarcated plaques."
        ),
        "abcde_relevance": "Not applicable (inflammatory, not melanocytic)",
        "urgency_days": 30,
    },
    "Eczema/Atopic Dermatitis": {
        "display_name": "Eczema / Atopic Dermatitis",
        "tier": 1,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Red, itchy, dry, cracked skin. May weep or crust. "
            "Commonly in skin folds: elbows, knees, wrists. Chronic/relapsing."
        ),
        "abcde_relevance": "Not applicable (inflammatory condition)",
        "urgency_days": 60,
    },
    "Dermatofibroma": {
        "display_name": "Dermatofibroma",
        "tier": 1,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Small, firm, raised bump, often brownish. Dimples inward when pinched. "
            "Usually on lower legs. Benign fibrous growth."
        ),
        "abcde_relevance": "A (Asymmetry) — usually symmetric, distinguishing from melanoma",
        "urgency_days": 365,
    },
    "Vascular Lesion": {
        "display_name": "Vascular Lesion",
        "tier": 1,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Red, purple, or blue skin marks from abnormal blood vessels. "
            "Includes cherry angiomas, hemangiomas, spider veins. Blanch with pressure."
        ),
        "abcde_relevance": "C (Color) — typically red/purple, distinguishing from melanocytic lesions",
        "urgency_days": 365,
    },
    "Benign Keratosis": {
        "display_name": "Benign Keratosis",
        "tier": 1,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Waxy, stuck-on appearance. Brown, tan, or black. "
            "Well-defined borders. Includes seborrheic keratosis and solar lentigo."
        ),
        "abcde_relevance": "B (Border) — typically well-defined; C (Color) — can be dark but uniform",
        "urgency_days": 365,
    },
    "Acne": {
        "display_name": "Acne Vulgaris",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Comedones (blackheads/whiteheads), papules, pustules, nodules, or cysts. "
            "Face, chest, back. Inflammatory or non-inflammatory."
        ),
        "abcde_relevance": "Not applicable",
        "urgency_days": 90,
    },
    "Rosacea": {
        "display_name": "Rosacea",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Facial redness, visible blood vessels, small red bumps. "
            "Central face: cheeks, nose, forehead. Flushing episodes."
        ),
        "abcde_relevance": "Not applicable",
        "urgency_days": 60,
    },
    "Vitiligo": {
        "display_name": "Vitiligo",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Well-defined patches of depigmented (white) skin. "
            "Can occur anywhere. Autoimmune destruction of melanocytes."
        ),
        "abcde_relevance": "C (Color) — loss of color is the defining feature",
        "urgency_days": 90,
    },
    "Fungal Infection": {
        "display_name": "Fungal Infection",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Ring-shaped red rash with clear center (ringworm), "
            "scaly patches, itchy skin. Warm, moist areas."
        ),
        "abcde_relevance": "Not applicable",
        "urgency_days": 30,
    },
    "Bacterial Infection": {
        "display_name": "Bacterial Infection",
        "tier": 2,
        "risk_level": "MEDIUM",
        "is_malignant": False,
        "typical_appearance_description": (
            "Red, swollen, warm, painful skin. May have pus, crusting, "
            "or honey-colored discharge. Spreading redness. Fever possible."
        ),
        "abcde_relevance": "Not applicable",
        "urgency_days": 7,
    },
    "Viral Infection": {
        "display_name": "Viral Skin Infection",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Warts (rough, raised bumps), vesicles (fluid-filled blisters), "
            "molluscum (dome-shaped, pearly papules). Various presentations."
        ),
        "abcde_relevance": "Not applicable",
        "urgency_days": 60,
    },
    "Urticaria": {
        "display_name": "Urticaria (Hives)",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Raised, red, itchy welts (wheals). Variable sizes. "
            "Come and go within hours. Can appear anywhere."
        ),
        "abcde_relevance": "Not applicable",
        "urgency_days": 14,
    },
    "Contact Dermatitis": {
        "display_name": "Contact Dermatitis",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Red, itchy rash in area of contact with allergen/irritant. "
            "Can blister, weep, or crust. Clear boundary matching contact area."
        ),
        "abcde_relevance": "Not applicable",
        "urgency_days": 30,
    },
    "Alopecia Areata": {
        "display_name": "Alopecia Areata",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Smooth, round patches of hair loss. No scarring. "
            "'Exclamation point' hairs at edges. Autoimmune condition."
        ),
        "abcde_relevance": "Not applicable (hair loss condition)",
        "urgency_days": 60,
    },
    "Lupus Cutaneous": {
        "display_name": "Cutaneous Lupus Erythematosus",
        "tier": 2,
        "risk_level": "MEDIUM",
        "is_malignant": False,
        "typical_appearance_description": (
            "Butterfly-shaped facial rash (SLE), discoid scarring plaques (DLE), "
            "photosensitive rashes. May indicate systemic disease."
        ),
        "abcde_relevance": "Not applicable (autoimmune condition)",
        "urgency_days": 14,
    },
    "Lichen Planus": {
        "display_name": "Lichen Planus",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Purple, polygonal, flat-topped papules with fine white lines (Wickham striae). "
            "Itchy. Wrists, ankles, mucous membranes."
        ),
        "abcde_relevance": "C (Color) — characteristic purple color",
        "urgency_days": 60,
    },
    "Scabies": {
        "display_name": "Scabies",
        "tier": 2,
        "risk_level": "MEDIUM",
        "is_malignant": False,
        "typical_appearance_description": (
            "Intensely itchy (worse at night), small burrows/tracks, "
            "papules/vesicles in web spaces, wrists, waistline. Contagious."
        ),
        "abcde_relevance": "Not applicable (parasitic infection)",
        "urgency_days": 7,
    },
    "Seborrheic Dermatitis": {
        "display_name": "Seborrheic Dermatitis",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Red, greasy, scaly patches. Scalp (dandruff), face (nasolabial folds, eyebrows), "
            "chest. Chronic, relapsing."
        ),
        "abcde_relevance": "Not applicable",
        "urgency_days": 90,
    },
    "Normal/Healthy": {
        "display_name": "Normal / Healthy Skin",
        "tier": 2,
        "risk_level": "LOW",
        "is_malignant": False,
        "typical_appearance_description": (
            "Normal skin without visible pathology. Even tone, "
            "smooth texture, no lesions or rashes."
        ),
        "abcde_relevance": "Not applicable",
        "urgency_days": 0,
    },
}

# Canonical class names in fixed order (for indexing)
CANONICAL_CLASSES: list[str] = sorted(CLASS_METADATA.keys())


# ============================================================
# LABEL MAPPER CLASS
# ============================================================
class LabelMapper:
    """Maps raw dataset labels to canonical disease class names."""

    def __init__(self) -> None:
        self.class_map = MASTER_CLASS_MAP
        self.metadata = CLASS_METADATA
        self.classes = CANONICAL_CLASSES
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        self._label_counts: Counter = Counter()

    @property
    def num_classes(self) -> int:
        """Return number of canonical classes."""
        return len(self.classes)

    def map_label(
        self,
        raw_label: str,
        dataset_source: str = "",
    ) -> Optional[str]:
        """Map a raw label to its canonical class name.

        Args:
            raw_label: The raw label string from the dataset.
            dataset_source: The source dataset name (for context).

        Returns:
            Canonical class name, or None if unmapped.
        """
        if not isinstance(raw_label, str):
            return None

        # Clean the label
        label = raw_label.strip()

        # Direct lookup
        if label in self.class_map:
            canonical = self.class_map[label]
            self._label_counts[canonical] += 1
            return canonical

        # Case-insensitive lookup
        label_lower = label.lower()
        for key, value in self.class_map.items():
            if key.lower() == label_lower:
                self._label_counts[value] += 1
                return value

        # Partial match (contains)
        for key, value in self.class_map.items():
            if key.lower() in label_lower or label_lower in key.lower():
                self._label_counts[value] += 1
                return value

        logger.warning(f"Unmapped label: '{raw_label}' (source: {dataset_source})")
        return None

    def get_class_index(self, class_name: str) -> int:
        """Get integer index for a canonical class name.

        Args:
            class_name: Canonical class name.

        Returns:
            Integer index.

        Raises:
            KeyError: If class_name is not in the taxonomy.
        """
        if class_name not in self.class_to_idx:
            raise KeyError(
                f"Unknown class: '{class_name}'. "
                f"Valid classes: {self.classes}"
            )
        return self.class_to_idx[class_name]

    def get_class_name(self, index: int) -> str:
        """Get canonical class name from integer index.

        Args:
            index: Integer class index.

        Returns:
            Canonical class name.
        """
        if index not in self.idx_to_class:
            raise KeyError(f"Invalid index: {index}. Valid range: 0-{self.num_classes - 1}")
        return self.idx_to_class[index]

    def get_class_weights(
        self,
        label_counts: Optional[dict[str, int]] = None,
        method: str = "inverse_frequency",
    ) -> "np.ndarray":
        """Compute class weights for handling imbalance.

        Args:
            label_counts: Dict mapping canonical class names to counts.
                         If None, uses accumulated counts from map_label calls.
            method: Weighting method: 'inverse_frequency' | 'effective_number' | 'sqrt_inverse'

        Returns:
            numpy array of weights indexed by class index.
        """
        counts = label_counts or dict(self._label_counts)

        if not counts:
            logger.warning("No label counts available. Returning uniform weights.")
            return np.ones(self.num_classes, dtype=np.float32)

        # Build count array in class index order
        count_array = np.array(
            [counts.get(cls, 1) for cls in self.classes],
            dtype=np.float64,
        )

        # Avoid division by zero
        count_array = np.maximum(count_array, 1)

        if method == "inverse_frequency":
            weights = 1.0 / count_array
            weights = weights / weights.sum() * self.num_classes

        elif method == "effective_number":
            beta = 0.999
            effective_num = 1.0 - np.power(beta, count_array)
            weights = (1.0 - beta) / effective_num
            weights = weights / weights.sum() * self.num_classes

        elif method == "sqrt_inverse":
            weights = 1.0 / np.sqrt(count_array)
            weights = weights / weights.sum() * self.num_classes

        else:
            raise ValueError(f"Unknown method: {method}. Use 'inverse_frequency', 'effective_number', or 'sqrt_inverse'")

        return weights.astype(np.float32)

    def get_risk_level(self, class_name: str) -> str:
        """Get risk level for a disease class.

        Args:
            class_name: Canonical class name.

        Returns:
            Risk level string: LOW, MEDIUM, HIGH, or URGENT.
        """
        meta = self.metadata.get(class_name)
        if meta is None:
            logger.warning(f"No metadata for class: '{class_name}'")
            return "UNKNOWN"
        return meta["risk_level"]

    def get_metadata(self, class_name: str) -> Optional[dict]:
        """Get full metadata dict for a class.

        Args:
            class_name: Canonical class name.

        Returns:
            Metadata dict or None.
        """
        return self.metadata.get(class_name)

    def get_urgent_classes(self) -> list[str]:
        """Get list of classes with URGENT or HIGH risk level."""
        return [
            cls
            for cls, meta in self.metadata.items()
            if meta["risk_level"] in ("URGENT", "HIGH")
        ]

    def get_malignant_classes(self) -> list[str]:
        """Get list of malignant (cancerous) classes."""
        return [
            cls
            for cls, meta in self.metadata.items()
            if meta["is_malignant"]
        ]

    def get_tier(self, tier: int) -> list[str]:
        """Get all classes in a specific tier."""
        return [
            cls
            for cls, meta in self.metadata.items()
            if meta["tier"] == tier
        ]


# ============================================================
# VERIFICATION
# ============================================================
def verify_mappings() -> bool:
    """Test all mappings and report coverage.

    Returns:
        True if all checks pass.
    """
    mapper = LabelMapper()
    issues: list[str] = []

    print("=" * 60)
    print("DermAI Label Mapping Verification")
    print("=" * 60)

    # Check 1: All mapped values are valid canonical classes
    print("\n[1] Checking all mapped values are valid canonical classes...")
    invalid_targets = set()
    for raw, canonical in MASTER_CLASS_MAP.items():
        if canonical not in CLASS_METADATA:
            invalid_targets.add(canonical)
            issues.append(f"Invalid target: '{canonical}' (from '{raw}')")

    if invalid_targets:
        print(f"   ❌ {len(invalid_targets)} invalid targets: {invalid_targets}")
    else:
        print("   ✅ All mapped values are valid canonical classes")

    # Check 2: All canonical classes have metadata
    print("\n[2] Checking all canonical classes have metadata...")
    missing_meta = [cls for cls in CANONICAL_CLASSES if cls not in CLASS_METADATA]
    if missing_meta:
        print(f"   ❌ Missing metadata for: {missing_meta}")
        issues.append(f"Missing metadata: {missing_meta}")
    else:
        print(f"   ✅ All {len(CANONICAL_CLASSES)} classes have complete metadata")

    # Check 3: All canonical classes have at least one mapping
    print("\n[3] Checking mapping coverage...")
    mapped_targets = set(MASTER_CLASS_MAP.values())
    unmapped_classes = [cls for cls in CANONICAL_CLASSES if cls not in mapped_targets]
    if unmapped_classes:
        print(f"   ❌ Classes with no raw label mappings: {unmapped_classes}")
        issues.append(f"No mappings to: {unmapped_classes}")
    else:
        print("   ✅ All canonical classes have at least one mapping")

    # Check 4: Test specific known labels
    print("\n[4] Testing specific known labels...")
    test_cases = [
        ("MEL", "isic", "Melanoma"),
        ("mel", "isic", "Melanoma"),
        ("melanoma", "generic", "Melanoma"),
        ("NV", "isic", "Melanocytic Nevi"),
        ("BCC", "isic", "Basal Cell Carcinoma"),
        ("BKL", "isic", "Benign Keratosis"),
        ("VASC", "isic", "Vascular Lesion"),
        ("DF", "isic", "Dermatofibroma"),
        ("AKIEC", "isic", "Actinic Keratosis"),
        ("SCC", "isic", "Squamous Cell Carcinoma"),
        ("psoriasis", "dermnet", "Psoriasis"),
        ("eczema", "dermnet", "Eczema/Atopic Dermatitis"),
        ("tinea corporis", "dermnet", "Fungal Infection"),
        ("wart", "dermnet", "Viral Infection"),
        ("acne vulgaris", "dermnet", "Acne"),
    ]

    passed = 0
    for raw, source, expected in test_cases:
        result = mapper.map_label(raw, source)
        if result == expected:
            passed += 1
        else:
            issues.append(f"map_label('{raw}', '{source}') = '{result}', expected '{expected}'")
            print(f"   ❌ '{raw}' → '{result}' (expected '{expected}')")

    print(f"   {'✅' if passed == len(test_cases) else '⚠️ '} {passed}/{len(test_cases)} test cases passed")

    # Check 5: Class indices
    print("\n[5] Checking class indices...")
    for idx in range(mapper.num_classes):
        cls = mapper.get_class_name(idx)
        reverse_idx = mapper.get_class_index(cls)
        if idx != reverse_idx:
            issues.append(f"Index mismatch: {idx} → '{cls}' → {reverse_idx}")

    print(f"   ✅ {mapper.num_classes} class indices validated (bidirectional)")

    # Check 6: Risk levels
    print("\n[6] Risk level distribution:")
    risk_counts: dict[str, int] = {}
    for cls, meta in CLASS_METADATA.items():
        risk = meta["risk_level"]
        risk_counts[risk] = risk_counts.get(risk, 0) + 1
    for risk, count in sorted(risk_counts.items()):
        print(f"   {risk}: {count} classes")

    # Check 7: Malignant classes
    malignant = mapper.get_malignant_classes()
    print(f"\n[7] Malignant classes ({len(malignant)}): {malignant}")

    # Summary
    print("\n" + "=" * 60)
    if issues:
        print(f"❌ VERIFICATION FAILED — {len(issues)} issues found:")
        for issue in issues:
            print(f"   • {issue}")
        return False
    else:
        print(f"✅ ALL CHECKS PASSED")
        print(f"   • {len(MASTER_CLASS_MAP)} raw label mappings")
        print(f"   • {len(CANONICAL_CLASSES)} canonical classes")
        print(f"   • {len(CLASS_METADATA)} metadata entries")
        return True


if __name__ == "__main__":
    verify_mappings()
