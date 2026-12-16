from pathlib import Path
from collections import defaultdict, Counter
import json
import csv
import gc
import time

from PIL import Image
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

START = time.time()

PROJECT = (
    Path.home() / "Documents" /
    "KTU 3rd semester modules" /
    "Research project 3"
)

ROOT = (
    PROJECT /
    "03_Final_Evaluation_and_Domain_Shift" /
    "RP3_03_Complete_Final_Evaluation_Backup 2" /
    "rp3_final_evaluation"
)

OUTPUT = Path(__file__).resolve().parent / "final_results"

IMAGE_ROOTS = {
    "VisDrone": Path.home() / (
        "Downloads/archive/VisDrone2019-DET-val/"
        "VisDrone2019-DET-val/images"
    ),
    "COCO": Path.home() / (
        "Downloads/archive/val2017/val2017"
    )
}

GT_FILES = {
    "VisDrone": "visdrone_val_ground_truth.json",
    "COCO": "coco_val_harmonised_ground_truth.json"
}

SELECTED = {
    "VisDrone": {
        "S1": (454, [13, 16, 14]),
        "S2": (85, [26, 29, 34]),
        "S3": (41, [3, 4, 3]),
        "S4": (305, [6, 7, 7])
    },
    "COCO": {
        "S1": (545100, [0, 1, 1]),
        "S2": (88462, [6, 7, 9]),
        "S3": (33109, [1, 4, 3]),
        "S4": (513181, [0, 0, 0])
    }
}

SCENARIOS = {
    "S1": "Improvement over no augmentation",
    "S2": "SAA detects more small objects",
    "S3": "Conventional augmentation detects more",
    "S4": "Challenging detection scene"
}

EXPERIMENTS = ["E0", "E1", "E2"]

TITLES = {
    "E0": "E0 - No augmentation",
    "E1": "E1 - Conventional augmentation",
    "E2": "E2 - Proposed SAA"
}

CONF = 0.25
IOU = 0.50
SMALL = 1024

COLORS = {
    "GT": "#00BFFF",
    "TP": "#00E676",
    "FN": "#FFD600",
    "FP": "#FF3030",
    "CLASSIFICATION": "#D500F9",
    "LOCALISATION": "#FF9100",
    "DUPLICATE": "#FF4081",
    "IGNORED_CROWD": "#AAAAAA",
    "IGNORE_OVERLAP": "#AAAAAA"
}


def area(b):
    return b[2] * b[3]


def intersection(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[0]+a[2], b[0]+b[2])
    y2 = min(a[1]+a[3], b[1]+b[3])

    return max(0, x2-x1) * max(0, y2-y1)


def iou(a, b):
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0


def iod(a, b):
    return intersection(a, b) / area(a) if area(a) > 0 else 0


def match_image(ground, predictions, regions):

    individual = [
        g for g in ground
        if not g.get("iscrowd", 0)
    ]

    crowd = [
        g for g in ground
        if g.get("iscrowd", 0)
    ]

    matched = set()
    records = []
    unmatched_predictions = []

    for p in sorted(predictions, key=lambda p: -p["score"]):

        candidates = []

        for index, g in enumerate(individual):

            if index in matched:
                continue

            if p["category_id"] != g["category_id"]:
                continue

            overlap = iou(p["bbox"], g["bbox"])

            if overlap >= IOU:
                candidates.append((overlap, index))

        if candidates:

            overlap, index = max(
                candidates,
                key=lambda v: (v[0], -v[1])
            )

            matched.add(index)
            g = individual[index]

            records.append({
                "status": "TP",
                "prediction": p,
                "ground_truth": g,
                "iou": overlap,
                "small": area(g["bbox"]) < SMALL
            })

        elif any(
            p["category_id"] == g["category_id"]
            and iod(p["bbox"], g["bbox"]) >= 0.5
            for g in crowd
        ):

            records.append({
                "status": "IGNORED_CROWD",
                "prediction": p
            })

        else:
            unmatched_predictions.append(p)

    for p in unmatched_predictions:

        same = [
            iou(p["bbox"], g["bbox"])
            for g in individual
            if p["category_id"] == g["category_id"]
        ]

        wrong = [
            iou(p["bbox"], g["bbox"])
            for g in individual
            if p["category_id"] != g["category_id"]
        ]

        same_max = max(same, default=0)
        wrong_max = max(wrong, default=0)

        ignore_overlap = any(
            iod(p["bbox"], r["bbox"]) >= 0.5
            for r in regions
        )

        if same_max >= IOU:
            error = "DUPLICATE"
        elif wrong_max >= IOU:
            error = "CLASSIFICATION"
        elif same_max >= 0.10:
            error = "LOCALISATION"
        else:
            error = "FP"

        records.append({
            "status": "FP",
            "error_type": error,
            "prediction": p,
            "ignore_overlap": ignore_overlap,
            "best_same_class_iou": same_max,
            "best_wrong_class_iou": wrong_max
        })

    for index, g in enumerate(individual):

        if index not in matched:

            records.append({
                "status": "FN",
                "ground_truth": g,
                "small": area(g["bbox"]) < SMALL
            })

    return records


def draw_box(ax, bbox, color, dashed=False, width=1.3):

    x, y, w, h = bbox

    ax.add_patch(Rectangle(
        (x, y), w, h,
        linewidth=width,
        edgecolor=color,
        facecolor="none",
        linestyle="--" if dashed else "-"
    ))


def summary(records):

    counts = Counter(r["status"] for r in records)

    small_tp = sum(
        r["status"] == "TP" and r.get("small", False)
        for r in records
    )

    small_fn = sum(
        r["status"] == "FN" and r.get("small", False)
        for r in records
    )

    errors = Counter(
        r["error_type"]
        for r in records
        if r["status"] == "FP"
    )

    return {
        "TP": counts["TP"],
        "FP": counts["FP"],
        "FN": counts["FN"],
        "Small_GT": small_tp + small_fn,
        "Small_TP": small_tp,
        "Small_FN": small_fn,
        "Ignored_Crowd": counts["IGNORED_CROWD"],
        "Duplicate_FP": errors["DUPLICATE"],
        "Classification_FP": errors["CLASSIFICATION"],
        "Localisation_FP": errors["LOCALISATION"],
        "Other_FP": errors["FP"],
        "FP_Overlapping_Ignore_Region": sum(
            r.get("ignore_overlap", False)
            for r in records
        )
    }


print("=" * 65)
print("RP3 - FINAL QUALITATIVE DETECTION ANALYSIS")
print("=" * 65)

# Verify all selected images before creating results.

datasets = {}

for dataset, selected in SELECTED.items():

    with (ROOT / "ground_truth" / GT_FILES[dataset]).open() as f:
        gt = json.load(f)

    images = {i["id"]: i for i in gt["images"]}

    for scenario, (image_id, expected) in selected.items():

        record = images[image_id]
        path = IMAGE_ROOTS[dataset] / record["file_name"]

        with Image.open(path) as img:
            img.load()

            assert img.size == (
                record["width"], record["height"]
            ), f"Dimension mismatch: {path}"

            assert img.getexif().get(274, 1) == 1, (
                f"Unexpected EXIF orientation: {path}"
            )

        print(dataset, scenario, "Image verification: PASS")

    datasets[dataset] = gt

print("\nImage integrity: 8/8 PASS")

OUTPUT.mkdir(exist_ok=False)

FIGURES = OUTPUT / "comparison_figures"
DETAILS = OUTPUT / "detection_details"

FIGURES.mkdir()
DETAILS.mkdir()

with (
    ROOT / "ground_truth" /
    "visdrone_ignored_regions.json"
).open() as f:
    ignored = json.load(f)

ignore_by_image = defaultdict(list)

for r in ignored:
    ignore_by_image[r["image_id"]].append(r)

rows = []

for dataset, selected in SELECTED.items():

    gt = datasets[dataset]
    images = {i["id"]: i for i in gt["images"]}

    selected_ids = {
        value[0] for value in selected.values()
    }

    gt_by_image = defaultdict(list)

    for g in gt["annotations"]:
        if g["image_id"] in selected_ids:
            gt_by_image[g["image_id"]].append(g)

    predictions = {}

    for experiment in EXPERIMENTS:

        path = (
            ROOT / "predictions" /
            dataset / experiment / "predictions.json"
        )

        with path.open() as f:
            raw = json.load(f)

        grouped = defaultdict(list)

        for p in raw:

            if (
                p["image_id"] in selected_ids
                and p["score"] >= CONF
            ):
                grouped[p["image_id"]].append(p)

        predictions[experiment] = grouped

        del raw
        gc.collect()

    for scenario, (image_id, expected) in selected.items():

        filename = images[image_id]["file_name"]

        with Image.open(
            IMAGE_ROOTS[dataset] / filename
        ) as img:
            image = img.convert("RGB")

        ground = gt_by_image[image_id]

        regions = (
            ignore_by_image[image_id]
            if dataset == "VisDrone" else []
        )

        fig, axes = plt.subplots(
            2, 2, figsize=(16, 12)
        )

        axes = axes.ravel()

        for ax in axes:
            ax.imshow(image)
            ax.set_axis_off()

        small_gt = [
            g for g in ground
            if not g.get("iscrowd", 0)
            and area(g["bbox"]) < SMALL
        ]

        for g in small_gt:
            draw_box(
                axes[0], g["bbox"],
                COLORS["GT"]
            )

        axes[0].set_title(
            f"Ground truth | Small objects: {len(small_gt)}",
            fontsize=13, fontweight="bold"
        )

        for index, experiment in enumerate(EXPERIMENTS):

            records = match_image(
                ground,
                predictions[experiment][image_id],
                regions
            )

            stats = summary(records)

            assert stats["Small_TP"] == expected[index], (
                f"Small TP mismatch: {dataset} "
                f"{scenario} {experiment}"
            )

            assert stats["TP"] + stats["FN"] == sum(
                not g.get("iscrowd", 0) for g in ground
            )

            assert (
                stats["TP"] + stats["FP"]
                + stats["Ignored_Crowd"]
                == len(predictions[experiment][image_id])
            )

            ax = axes[index+1]

            for r in records:

                status = r["status"]

                if status == "TP" and r.get("small"):

                    draw_box(
                        ax, r["prediction"]["bbox"],
                        COLORS["TP"]
                    )

                elif status == "FN" and r.get("small"):

                    draw_box(
                        ax, r["ground_truth"]["bbox"],
                        COLORS["FN"], dashed=True
                    )

                elif status == "FP":

                    bbox = r["prediction"]["bbox"]

                    if area(bbox) < SMALL:

                        key = (
                            "IGNORE_OVERLAP"
                            if r.get("ignore_overlap")
                            else r["error_type"]
                        )

                        draw_box(
                            ax, bbox, COLORS[key],
                            dashed=True
                        )

            ax.set_title(
                f"{TITLES[experiment]}\n"
                f"Small TP: {stats['Small_TP']} | "
                f"Small FN: {stats['Small_FN']} | "
                f"All-size FP: {stats['FP']}",
                fontsize=12, fontweight="bold"
            )

            rows.append({
                "Dataset": dataset,
                "Scenario": scenario,
                "Image_ID": image_id,
                "Filename": filename,
                "Experiment": experiment,
                **stats
            })

            detail_path = DETAILS / (
                f"{dataset}_{scenario}_{experiment}.json"
            )

            with detail_path.open("w") as f:
                json.dump(records, f, indent=2)

        legend_items = [
            ("GT", "Small ground truth"),
            ("TP", "Correct small-object detection"),
            ("FN", "Missed small object"),
            ("FP", "Other small-box false positive"),
            ("CLASSIFICATION", "Classification error"),
            ("LOCALISATION", "Localisation error"),
            ("DUPLICATE", "Duplicate detection"),
            ("IGNORE_OVERLAP", "FP overlapping ignore region")
        ]

        handles = [
            Line2D(
                [0], [0],
                color=COLORS[key],
                lw=2.5,
                linestyle="-" if key in ["GT", "TP"] else "--",
                label=label
            )
            for key, label in legend_items
        ]

        fig.suptitle(
            f"{dataset} - {scenario}: {SCENARIOS[scenario]}\n"
            f"Image: {filename}",
            fontsize=17, fontweight="bold"
        )

        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.045),
            ncol=4, fontsize=9,
            frameon=False
        )

        fig.text(
            0.5, 0.015,
            "Confidence >= 0.25 | IoU >= 0.50 | "
            "Small GT area < 1024 px2 | "
            "Small-object-focused overlays; FP totals include all sizes.",
            ha="center", fontsize=10
        )

        fig.tight_layout(
            rect=[0.01, 0.10, 0.99, 0.91]
        )

        stem = FIGURES / (
            f"{dataset}_{scenario}_Image_{image_id}"
        )

        fig.savefig(
            str(stem) + ".png",
            dpi=300, bbox_inches="tight"
        )

        fig.savefig(
            str(stem) + ".pdf",
            bbox_inches="tight"
        )

        plt.close(fig)

        print(
            f"{dataset} {scenario}: "
            "Matching verified | PNG and PDF saved",
            flush=True
        )

with (OUTPUT / "selected_image_detection_summary.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

protocol = {
    "confidence_threshold": CONF,
    "iou_threshold": IOU,
    "small_area_upper_exclusive": SMALL,
    "selection_seed": 42,
    "additional_detection_cap": None,
    "visdrone_primary_ignore_filter": False,
    "coco_crowd_handling": "Same-class IoD >= 0.5",
    "classification_error": "Unmatched FP with wrong-class IoU >= 0.5",
    "localisation_error": "Unmatched FP with same-class IoU >= 0.1 and < 0.5, after duplicate and classification checks",
    "duplicate_error": "Unmatched FP with same-class IoU >= 0.5",
    "selected_images": SELECTED,
    "selection_scope": "Illustrative success and failure cases",
    "limitations": [
        "Fixed-confidence analysis is not APsmall",
        "Error subcategories are heuristic",
        "Classification errors are a subset of false positives",
        "Image selection is conditional, not representative",
        "Image pixel hashes were not compared with Kaggle originals",
        "Visual overlays omit correctly matched larger objects",
        "Ignore-overlapping VisDrone predictions remain primary FPs"
    ]
}

with (OUTPUT / "qualitative_analysis_protocol.json").open("w") as f:
    json.dump(protocol, f, indent=2)

png_count = len(list(FIGURES.glob("*.png")))
pdf_count = len(list(FIGURES.glob("*.pdf")))
detail_count = len(list(DETAILS.glob("*.json")))

assert png_count == 8
assert pdf_count == 8
assert detail_count == 24
assert len(rows) == 24

print("\n" + "=" * 65)
print("FINAL QUALITATIVE ANALYSIS SUMMARY")
print("=" * 65)

print("Verified images: 8/8")
print("Verified model-image combinations: 24/24")
print("PNG figures:", png_count)
print("PDF figures:", pdf_count)
print("Detailed detection records:", detail_count)
print("Summary CSV rows:", len(rows))
print("Analysis protocol: SAVED")
print("FINAL STATUS: PASS")
print("Runtime:", round(time.time()-START, 2), "seconds")
print("Output directory:", OUTPUT)
print("=" * 65)
