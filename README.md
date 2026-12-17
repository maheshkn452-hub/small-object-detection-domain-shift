# Impact of Data Augmentation and Domain Shift on Small Object Detection

**Master's thesis | Kaunas University of Technology (KTU)**

![Research](https://img.shields.io/badge/Research-Master%27s%20Thesis-345678) ![Model](https://img.shields.io/badge/Model-YOLOv8n-555555) ![Progress](https://img.shields.io/badge/Progress-RP3%20completed-287745)

| Academic information | Details |
|---|---|
| Researcher | Mahesha Kothuru Narayanaswamy |
| Supervisor | Assoc. Prof. Armantas Ostreika |
| University | Kaunas University of Technology, Lithuania |
| Faculty | Faculty of Informatics |
| Programme | Artificial Intelligence in Computer Science (Master's) |
| Research period | 2025–present |
| Current status | RP1–RP3 completed; RP4 planned |
| Last updated | 17 December 2026 |

## Overview

This research investigates how data augmentation and domain shift influence small-object detection. Small objects contain limited visual information and are particularly vulnerable to resizing, cropping, occlusion and changes in image acquisition conditions. A detector trained on aerial imagery may also generalise poorly to images from a different domain.

The thesis progresses from a literature review and baseline experiments to the development of **Small-object-Aware Augmentation (SAA)**, a methodology designed to balance small-object preservation and augmentation diversity. Experiments use YOLOv8n, VisDrone and COCO to examine in-domain performance and cross-domain generalisation.

The central finding is that augmentation improves small-object detection relative to no augmentation under the evaluated conditions, but stronger preservation does not automatically produce better detection. The proposed method provides explicit control over preservation, with domain-dependent detection outcomes.

## Contents

- [Research aim and objectives](#research-aim-and-objectives)
- [Research progression](#research-progression)
- [RP1 — Literature review and research foundations](#rp1--literature-review-and-research-foundations)
- [RP2 — Baseline experiments and domain shift](#rp2--baseline-experiments-and-domain-shift)
- [RP3 — Proposed methodology and experimental validation](#rp3--proposed-methodology-and-experimental-validation)
- [Quantitative results](#quantitative-results)
- [Research findings and hypotheses](#research-findings-and-hypotheses)
- [RP4 — Planned research](#rp4--planned-research)
- [Repository structure](#repository-structure)
- [Reproducibility](#reproducibility)
- [Limitations](#limitations)

## Research aim and objectives

**Aim:** Investigate and improve small-object detection under data augmentation and cross-domain distribution shift through a controlled experimental methodology.

1. Review small-object detection, augmentation and domain generalisation literature.
2. Establish a baseline detection and cross-dataset evaluation pipeline.
3. Investigate the effects of conventional augmentation and training configurations.
4. Develop an augmentation methodology that explicitly considers small-object preservation.
5. Separate the effects of adaptive scaling and preservation constraints through controlled ablation.
6. Quantify preservation, augmentation diversity, detection performance and uncertainty.
7. Refine the proposed method and identify directions for further validation.

## Research progression

![RP1 to RP4 research roadmap](assets/research-roadmap.svg)

| Stage | Focus | Status |
|---|---|---|
| RP1 — Semester 1 | Literature review, research gap and experimental planning | Completed |
| RP2 — Semester 2 | Baseline implementation, comparative experiments and initial domain-shift analysis | Completed |
| RP3 — Semester 3 | SAA development, controlled experiments, ablation and refinement | Completed |
| RP4 — Semester 4 | Further methodological validation and final thesis | Planned |

## RP1 — Literature review and research foundations

The first semester established the scientific foundation of the thesis. The literature review examined small-object detection challenges, aerial imagery, multi-scale detection, conventional and advanced augmentation, and domain shift caused by differences in viewpoint, resolution and environmental conditions.

Key issues identified were limited object pixels, loss of spatial information during downsampling, sensitivity to geometric transformations, and reduced generalisation across datasets. Augmentation can improve diversity but can also remove or shrink already-small objects. These observations motivated investigation of the relationship between preservation, diversity and detection performance.

The initial research plan identified VisDrone as the primary training domain, COCO as a candidate external evaluation domain, and YOLO-based detection as an experimental starting point. Other architectures and datasets considered during planning are not claimed as completed experiments.

## RP2 — Baseline experiments and domain shift

The second semester translated the research plan into an experimental pipeline using YOLOv8n. Work included dataset preparation, annotation conversion, training and validation, five comparative experimental configurations, and initial cross-domain evaluation using a COCO-small subset.

The experiments examined the effects of training settings, image resolution and augmentation. The initial evaluation indicated a substantial performance gap between VisDrone and COCO-small, motivating further investigation of evaluation validity and augmentation design.

RP2 established the baseline workflow but did not yet introduce the proposed SAA methodology. Its preliminary COCO-small results should not be directly compared with RP3 results because the evaluation protocol was subsequently revised.

**RP2 artefacts:** [Research notebook](research-project-sem2.ipynb) · [Report graphs](final_report_graphs/) · [Selected outputs](latest_report_outputs_selected%203/)

## RP3 — Proposed methodology and experimental validation

[Detailed RP3 documentation](RP3/README.md) | [All RP3 research artefacts](RP3/)

### 1. Evaluation methodology validation

RP3 revisited the initial cross-domain evaluation, harmonised shared class mappings and used the full COCO validation set for evaluation over six shared classes. Small-object performance is reported using area-specific AP rather than removing larger ground-truth objects and treating their detections as ordinary false positives.

| Dataset | Role | Validation images |
|---|---|---:|
| VisDrone | Training domain and in-domain validation | 548 |
| COCO val2017 | Cross-domain validation | 5,000 |

APsmall is the principal metric for RP3 comparisons. It uses the COCO small-object area range (below 32 × 32 square pixels in the evaluation coordinate system). Overall detection metrics and qualitative examples provide complementary evidence.

### 2. Proposed Small-object-Aware Augmentation (SAA)

![SAA methodology architecture](assets/saa-architecture.svg)

SAA introduces three components:

- **C1 — Small-object proportion estimation:** Estimate the proportion of small objects in an image.
- **C2 — Image-dependent adaptive scaling:** Select a scaling range according to the estimated proportion.
- **C3 — Preservation constraints:** Check visibility, relative bounding-box area and small-object retention; use an identity fallback when the candidate transformation fails the constraints.

```mermaid
flowchart TD
    A[Training image and annotations] --> B[Estimate small-object proportion]
    B --> C[Select adaptive scaling range]
    C --> D[Generate candidate transformation]
    D --> E{Preservation constraints satisfied?}
    E -->|Yes| F[Accept transformed sample]
    E -->|No| G[Identity fallback]
    F --> H[Detector training]
    G --> H
```

| Small-object proportion | Adaptive scaling range |
|---|---|
| Below 30% | 0.50–1.50 |
| 30% to below 80% | 0.85–1.30 |
| 80% or above | 1.00–1.30 |

The original SAA configuration uses 70% minimum visibility, 72.25% minimum relative bounding-box area and 90% minimum small-object preservation. The refined SAA-P50 configuration relaxes the preservation threshold to 50% to investigate the preservation–diversity trade-off.

### 3. Controlled experimental design

![Training and evaluation pipeline](assets/experimental-pipeline.svg)

| Configuration | Description |
|---|---|
| E0 | No augmentation |
| E1 | Conventional augmentation |
| E2 | Original SAA: adaptive scaling with preservation constraints |
| E3 | Fixed scaling with preservation constraints |
| E4 | Adaptive scaling without preservation constraints |
| E5 | Fixed scaling without preservation constraints |
| SAA-P50 | Refined SAA with 50% preservation threshold |

| Training parameter | Setting |
|---|---|
| Detector | YOLOv8n |
| Image size | 960 × 960 |
| Epochs per formal run | 30 |
| Batch size | 8 |
| Optimiser | AdamW |
| Seeds | 42, 123, 2026 for E0–E2; 42 for remaining configurations |
| Formal configurations | 7 |
| Formal training runs | 13 |
| Total formal training epochs | 390 |
| Primary dataset evaluations | 26 |

## Quantitative results

### Seed-42 small-object detection performance

![Seed-42 APsmall comparison](assets/apsmall-results.svg)

APsmall values are expressed as percentages; higher is better.

| Configuration | VisDrone APsmall (%) | COCO APsmall (%) |
|---|---:|---:|
| E0 | 12.39 | 1.82 |
| E1 | **15.09** | 4.12 |
| E2 | 14.60 | 4.01 |
| E3 | 14.78 | 3.96 |
| E4 | 14.40 | 4.01 |
| E5 | 14.33 | **4.18** |
| SAA-P50 | 14.78 | 3.99 |

All evaluated augmentation configurations outperform E0 on both datasets at seed 42. E1 achieves the highest in-domain score, while E5 achieves the highest cross-domain score. Original SAA improves over the no-augmentation baseline but does not universally outperform conventional augmentation.

### Multi-seed validation

| Configuration | Mean VisDrone APsmall (%) | Mean COCO APsmall (%) |
|---|---:|---:|
| E0 | 12.10 | 2.00 |
| E2 | 15.02 | 3.81 |
| E2 − E0 | +2.92 pp | +1.81 pp |

E0, E1 and E2 were evaluated across three seeds. E2 achieves the highest mean in-domain APsmall among these three configurations, while E1 achieves the highest mean cross-domain APsmall. The table highlights the E0–E2 comparison; complete results and uncertainty analyses are available in the RP3 artefacts.

### Component-level ablation

| Configuration | Candidate preservation (%) | Final preservation (%) | Fallback (%) |
|---|---:|---:|---:|
| E2 | 92.40 | 98.54 | 22.78 |
| E3 | 60.25 | 99.15 | 44.56 |
| E4 | 92.40 | 92.40 | 0.00 |
| E5 | 60.25 | 60.25 | 0.00 |

The augmentation analysis uses 300 images with three repetitions per configuration. E2 improves final preservation over E5 by 38.29 percentage points. Compared with E3, adaptive scaling in E2 reduces fallback frequency by 21.78 percentage points. Independent detection benefits of the individual components remain inconclusive.

### Preservation–diversity trade-off

| Preservation setting | Final preservation (%) | Scaling entropy | Fallback (%) |
|---|---:|---:|---:|
| Unconstrained (E4) | 92.40 | 0.8600 | 0.00 |
| P50 | 94.61 | 0.7717 | 9.89 |
| P70 | 95.81 | 0.7566 | 13.22 |
| P80 | 96.78 | 0.7494 | 15.56 |
| P90 (E2) | 98.54 | 0.7247 | 22.78 |

Stricter constraints increase final preservation but reduce scaling diversity and increase identity fallbacks. P70 and P80 were analysed at the augmentation level only, not as formally trained detector configurations.

### Refined SAA-P50

Relative to original SAA (P90), P50 increases scaling entropy by approximately 6.49% and reduces fallback frequency by approximately 56.59%, while reducing final preservation by 3.93 percentage points. Seed-42 detection performance remains numerically comparable (14.78% vs 14.60% in-domain and 3.99% vs 4.01% cross-domain). This is exploratory evidence, not proof of equivalence or an optimal threshold.

## Research findings and hypotheses

| Hypothesis | Outcome |
|---|---|
| H1 — SAA improves preservation relative to matched conventional geometric augmentation | Supported |
| H2 — Stricter preservation improves retention but reduces diversity and increases fallback | Supported |
| H3 — SAA improves small-object detection relative to no augmentation in both domains | Supported |
| H4 — Relative effectiveness of SAA and conventional augmentation depends on the domain | Supported |
| H5 — Relaxed constraints improve diversity with comparable detection performance | Partially supported |
| H6 — Image-dependent adaptive scaling independently improves detection under matched constraints | Inconclusive |

The main methodological contribution is explicit control and analysis of small-object preservation during augmentation, rather than a claim of universal detection superiority. Qualitative examples complement the quantitative results but are illustrative rather than statistically representative.

## RP4 — Planned research

The fourth semester will focus on further validation and final thesis preparation, subject to supervisor guidance:

- Repeat refined SAA-P50 training across additional seeds.
- Further investigate adaptive versus non-adaptive scaling under matched constraints.
- Evaluate intermediate preservation thresholds through detector training where feasible.
- Strengthen uncertainty analysis, methodological justification and literature comparison.
- Consolidate the final Master's thesis and prepare the defence.

## Repository structure

```text
small-object-detection-domain-shift/
├── README.md
├── assets/
├── research-project-sem2.ipynb
├── final_report_graphs/
├── latest_report_outputs_selected 3/
└── RP3/
    ├── README.md
    ├── .gitignore
    ├── 01_Initial_Evaluation/
    ├── 02_Controlled_Augmentation_Experiments/
    ├── 03_Final_Evaluation_and_Domain_Shift/
    ├── 04_Supplementary_Qualitative_Analysis/
    ├── 05_Preservation_Diversity_Analysis/
    ├── 06_Refined_SAA_P50_Training/
    ├── 07_Final_Comparative_Analysis/
    └── multi seed training/
```

The root-level notebook and output folders preserve RP2 work. RP3 is maintained in its own directory, including notebooks, configurations, metrics, analysis figures and selected model checkpoints. RP1 is documented here as research background; a separate RP1 artefact directory is not currently included.

## Technologies and datasets

- Python, Jupyter Notebook, PyTorch and Ultralytics YOLOv8
- NumPy, pandas, OpenCV, Matplotlib and COCO evaluation utilities
- GPU-accelerated model training and evaluation
- [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) and [COCO](https://cocodataset.org/)
- Git and GitHub for research version control

## Reproducibility

Clone the repository:

```bash
git clone https://github.com/maheshkn452-hub/small-object-detection-domain-shift.git
cd small-object-detection-domain-shift
```

For RP2, start with `research-project-sem2.ipynb`. For RP3, read [RP3/README.md](RP3/README.md) and follow the numbered research directories in order. Obtain the datasets from their official sources, configure local dataset and output paths, and install the dependencies required by each notebook or script. The supplementary qualitative analysis includes its own requirements file.

The public repository is a selected research artefact collection, not a complete execution environment. Raw predictions, local virtual environments and selected preliminary runs are retained outside GitHub. Integrity manifests from complete backups may reference files not included here. Exact reproduction requires compatible dependencies, datasets, model initialisation, hardware and configuration settings. Independent end-to-end reproduction has not been established by this README.

## Limitations

- Cross-domain APsmall remains substantially lower than in-domain APsmall.
- Experiments focus on one detector architecture and two datasets.
- Multi-seed training covers E0–E2; remaining configurations use a single seed.
- P50 is exploratory and its numerical similarity does not establish statistical equivalence.
- Preservation metrics do not directly guarantee detection improvements.
- The independent detection contribution of adaptive scaling remains inconclusive.
- Qualitative examples are selected illustrations, not population-level evidence.

## References and attribution

- [Ultralytics YOLO documentation](https://docs.ultralytics.com/)
- [VisDrone dataset](https://github.com/VisDrone/VisDrone-Dataset)
- [COCO dataset](https://cocodataset.org/)
- [COCO API](https://github.com/cocodataset/cocoapi)

These links identify core external resources rather than the complete thesis bibliography. Third-party datasets, software and model artefacts remain subject to their respective terms. Public availability of this repository does not itself grant permission to redistribute third-party material. No new repository-wide licence is asserted here.

## Acknowledgements

This research is conducted as part of the Master's programme in Artificial Intelligence in Computer Science at Kaunas University of Technology, under the supervision of Assoc. Prof. Armantas Ostreika.

---

**Research status:** RP1–RP3 completed · RP4 planned · Master's thesis ongoing.
