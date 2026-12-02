
from pathlib import Path
import pandas as pd


# ============================================================
# PATHS
# ============================================================

INPUT_CSV = Path(
    "results/leakage_free_test/misclassified_test_images.csv"
)

OUTPUT_CSV = Path(
    "results/leakage_free_test/error_analysis_report.csv"
)


# ============================================================
# VISUAL ERROR ANALYSIS
# Based on manual inspection of the 26 misclassified images
# ============================================================

analysis = {

    # --------------------------------------------------------
    # Healthy images that appear genuinely healthy
    # --------------------------------------------------------

    "Healthy_Trunk_original_618.jpg_787df083-7f07-441e-823a-95b92662b4a4.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Genuine False Positive",
        "notes": "Healthy young internode and nodal scar with natural fine vertical striations.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_618.jpg_a367ce28-6b46-4b26-a430-b58a53fc0d8e.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Genuine False Positive",
        "notes": "Duplicate crop/augmentation of a healthy trunk image; clear healthy tissue.",
        "recommended_action": "Retain and document duplicate/alternate view"
    },

    "Healthy_Trunk_original_619.jpg_88828bfa-fc93-4b52-9bbf-19668ac6e6da.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Genuine False Positive",
        "notes": "Angled crop of weathered mature stem; surface peeling appears to be natural bark exfoliation, not pathological cracking.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_619.jpg_8b541acc-e234-4241-bbc8-84db74efadaf.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Genuine False Positive",
        "notes": "Weathered mature stem with lichens and dried sheath remnants; no deep cracks or exudate.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_626.jpg_45f3a9a0-1331-4ae0-b8e3-86f13e104943.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Genuine False Positive",
        "notes": "Close-up of a healthy nodal ring and green internode with intact tissue.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_647.jpg_475bc1a0-f95a-4f8c-83ec-ccaca5a59e41.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Lighting / Shadow",
        "notes": "Strong diagonal shadows across otherwise healthy ringed internodes.",
        "recommended_action": "Retain; consider lighting augmentation"
    },

    "Healthy_Trunk_original_654.jpg_fcdf5c7c-89e2-4c27-81ef-8a98688f1c97.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Natural Texture / Non-Standard Framing",
        "notes": "Wide view showing crownshaft, inflorescence and upper trunk; stem surface appears healthy.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_660.jpg_affab9e1-c0d7-42f5-bd2d-e59c4ca08a15.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Natural Texture / Watermark",
        "notes": "Clean internode and nodal scar with dry sheath base.",
        "recommended_action": "Retain; document watermark if present"
    },

    "Healthy_Trunk_original_674.jpg_979821f4-4a3b-46ae-9be1-7958907e5655.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Natural Texture / Non-Standard Crop",
        "notes": "Smooth green internode with clean nodal ring scar; diagonal crop orientation.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_681.jpg_494c2cd0-cd25-4eec-a824-b426f1c3d0c1.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Natural Trunk Texture",
        "notes": "Normal mature grayish-brown trunk with circular leaf scars and superficial lichen specks.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_IMG_20230820_105428.jpg_ee6699ee-b2d7-4e63-9154-d40cfa5cf8fa.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Natural Epiphytes / Lighting",
        "notes": "Orange/green crustose lichen and moss growth; underlying bark shows no deep fissures or exudate.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_IMG_20230820_105803.jpg_3efe5415-3ebc-42eb-9854-49ee13f02d79.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Natural Epiphytes",
        "notes": "Healthy mature trunk with natural white/golden lichen patches and no structural cracking.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_IMG_20230820_105913.jpg_62821ea8-c708-4a78-9958-72a82c5eb07e.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Natural Texture / Wet Bark",
        "notes": "Wet or damp mature trunk with moss/bryophytes; underlying stem remains structurally intact.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_IMG_20230820_105930.jpg_6ed13276-721d-4449-b339-2332258772d9.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Natural Texture / Epiphytes",
        "notes": "Mature trunk with moss and rough outer cork layer; no vascular splitting or exudate observed.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_6100.jpg_f00c9812-65de-4e16-bfa8-572eff192a5d.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Genuine False Positive / Duplicate View",
        "notes": "Intact internode with natural vertical growth striations; visually consistent with a healthy trunk.",
        "recommended_action": "Retain and document duplicate/alternate view"
    },

    "Healthy_Trunk_original_6105.jpg_5d83db40-4ca6-46b7-9f1b-67e0d67801f1.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Genuine False Positive / Non-Standard Framing",
        "notes": "Wide view showing crown, green trunk and inflorescence branches; stem is intact with no obvious fissures or oozing.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_6122.jpg_25574e3d-3a85-4e72-ab86-f2a52a399804.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Genuine False Positive",
        "notes": "Healthy intact mature trunk with uniform internodes and typical ring scars.",
        "recommended_action": "Retain"
    },

    "Healthy_Trunk_original_6128.jpg_ff40df88-11ba-4d55-9f91-0955e86347e4.jpg": {
        "visual_diagnosis": "Healthy",
        "error_category": "Genuine False Positive",
        "notes": "Young vivid green trunk with clean white nodal rings and firm undamaged tissue.",
        "recommended_action": "Retain"
    },


    # --------------------------------------------------------
    # Images whose Healthy label appears questionable
    # --------------------------------------------------------

    "Healthy_Trunk_original_651.jpg_c6149507-d3e9-429f-afa0-d2c0ba6f301a.jpg": {
        "visual_diagnosis": "Stem Bleeding / Stem Cracking",
        "error_category": "Potential Annotation Error",
        "notes": "Dark brown-to-black longitudinal necrotic lesion with surrounding chlorosis and bark fissure. Visual appearance is inconsistent with a clean Healthy label.",
        "recommended_action": "Verify original label before retraining"
    },

    "Healthy_Trunk_original_662.jpg_bc104641-53f1-4444-bedc-e6b738295c88.jpg": {
        "visual_diagnosis": "Stem Bleeding / Stem Cracking",
        "error_category": "Potential Annotation Error",
        "notes": "Severe longitudinal splitting, open fissures, shredded basal fibers and dark necrotic tissue near the soil line.",
        "recommended_action": "Verify original label before retraining"
    },

    "Healthy_Trunk_original_687.jpg_934135f3-11bf-4311-8012-dedc39b25076.jpg": {
        "visual_diagnosis": "Stem Bleeding / Possible Sheath Rot",
        "error_category": "Potential Annotation Error / Ambiguous",
        "notes": "Brown-black necrotic patch and staining at the upper stem/sheath junction. Appearance is questionable for a Healthy baseline.",
        "recommended_action": "Verify original label before retraining"
    },

    "Healthy_Trunk_original_699.jpg_1092e615-0af9-411f-abe7-67b3073d23a6.jpg": {
        "visual_diagnosis": "Stem Bleeding / Stem Cracking",
        "error_category": "Potential Annotation Error",
        "notes": "Clear deep basal fissure, fibrous peeling and severe trunk degradation. Visually inconsistent with Healthy.",
        "recommended_action": "Verify original label before retraining"
    },

    "Healthy_Trunk_original_IMG_20230820_104659.jpg_08b5d641-0d95-4154-848e-6ede28e4c7fd.jpg": {
        "visual_diagnosis": "Stem Bleeding / Possible Sheath Rot",
        "error_category": "Potential Annotation Error",
        "notes": "Prominent dark brown necrotic water-soaked lesion along the sheath/stem junction with surrounding yellowing.",
        "recommended_action": "Verify original label before retraining"
    },

    "Healthy_Trunk_original_IMG_20230820_104703.jpg_ba311883-4033-4b8a-9a9b-4d43b8addce6.jpg": {
        "visual_diagnosis": "Stem Bleeding / Possible Sheath Rot",
        "error_category": "Potential Annotation Error",
        "notes": "Alternate angle/crop showing the same type of necrotic stem/sheath lesion.",
        "recommended_action": "Verify original label before retraining"
    },

    "Healthy_Trunk_original_6145.jpg_7bdba03d-600e-44b9-bcfb-3067c1327255.jpg": {
        "visual_diagnosis": "Potential Stem Bleeding / Stem Cracking",
        "error_category": "Potential Annotation Error",
        "notes": "Visual inspection indicates a lesion-like region; requires verification against the original source annotation.",
        "recommended_action": "Verify original label before retraining"
    },

    "Healthy_Trunk_original_6145.jpg_8c9ded32-9593-41e9-91aa-2c9efed98e21.jpg": {
        "visual_diagnosis": "Potential Stem Bleeding / Stem Cracking",
        "error_category": "Potential Annotation Error",
        "notes": "Alternate view of the same source identifier; lesion-like appearance requires verification.",
        "recommended_action": "Verify original label before retraining"
    },
}


# ============================================================
# LOAD EXISTING PREDICTION CSV
# ============================================================

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_CSV}"
    )

predictions = pd.read_csv(INPUT_CSV)

required_columns = {
    "image_name",
    "true_class",
    "predicted_class",
    "confidence",
    "correct"
}

missing = required_columns - set(predictions.columns)

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}"
    )


# ============================================================
# BUILD REPORT
# ============================================================

rows = []

for _, row in predictions.iterrows():

    image_name = row["image_name"]

    if image_name not in analysis:
        raise ValueError(
            f"No manual analysis found for image:\n{image_name}"
        )

    info = analysis[image_name]

    rows.append({
        "image_name": image_name,
        "true_class": row["true_class"],
        "predicted_class": row["predicted_class"],
        "confidence": row["confidence"],
        "correct": row["correct"],
        "visual_diagnosis": info["visual_diagnosis"],
        "error_category": info["error_category"],
        "notes": info["notes"],
        "recommended_action": info["recommended_action"]
    })


report = pd.DataFrame(rows)


# ============================================================
# SAVE REPORT
# ============================================================

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

report.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# SUMMARY
# ============================================================

print("=" * 70)
print("FORMAL ERROR ANALYSIS REPORT")
print("=" * 70)

print(f"\nInput predictions : {INPUT_CSV}")
print(f"Output report     : {OUTPUT_CSV}")

print(f"\nTotal errors      : {len(report)}")

print("\nError categories:")
print(
    report["error_category"]
    .value_counts()
    .to_string()
)

print("\nRecommended actions:")
print(
    report["recommended_action"]
    .value_counts()
    .to_string()
)

print("\nReport successfully created.")
print("=" * 70)

