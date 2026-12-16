# Impact of Data Augmentation and Domain Shift on Small Object Detection

## Research Project 3 (RP3)

Kaunas University of Technology (KTU)

Master's Programme in Artificial Intelligence in Computer Science

## 1. Research Overview

This research investigates the impact of data augmentation and
domain shift on small object detection using YOLOv8n.

RP3 extends the previous RP2 investigation through a controlled
experimental methodology and the development of a proposed
Small-object-Aware Augmentation (SAA) approach.

The research focuses on small-object preservation, adaptive
geometric scaling, augmentation diversity and cross-domain
generalisation.

## 2. Research Objectives

- Validate and improve the previous evaluation methodology.
- Develop a small-object-aware augmentation approach.
- Investigate the contribution of individual SAA components.
- Evaluate the preservation-diversity trade-off.
- Assess in-domain and cross-domain detection performance.
- Investigate experimental variability across random seeds.
- Evaluate a refined SAA configuration with relaxed preservation
  constraints.

## 3. Datasets

| Dataset | Purpose |
|---|---|
| VisDrone | Training and in-domain evaluation |
| COCO | Cross-domain evaluation |

The evaluation uses six shared object classes to support
consistent comparison across both domains.

Small-object performance is assessed using APsmall alongside
additional detection and domain-shift metrics.

## 4. Proposed Methodology

The proposed Small-object-Aware Augmentation (SAA) methodology
incorporates three principal components:

1. Small-object proportion estimation.
2. Image-dependent adaptive scaling.
3. Small-object preservation constraints with identity fallback.

The refined SAA-P50 configuration investigates whether relaxing
the preservation threshold improves augmentation diversity while
maintaining comparable detection performance.

## 5. Experimental Configurations

| ID | Configuration |
|---|---|
| E0 | No augmentation |
| E1 | Conventional augmentation |
| E2 | Original SAA |
| E3 | Fixed scaling with preservation constraints |
| E4 | Adaptive scaling without preservation constraints |
| E5 | Fixed scaling without preservation constraints |
| SAA-P50 | Refined SAA with 50% preservation threshold |

## 6. Experimental Design

| Parameter | Configuration |
|---|---|
| Detection model | YOLOv8n |
| Image resolution | 960 x 960 |
| Training epochs per run | 30 |
| Batch size | 8 |
| Optimiser | AdamW |
| Random seeds | 42, 123, 2026 |
| Experimental configurations | 7 |
| Training runs | 13 |
| Total training epochs | 390 |
| Primary dataset evaluations | 26 |

Repeated-seed experiments were conducted for E0, E1 and E2.
The remaining configurations were evaluated using seed 42.

## 7. Repository Structure

    .
    |-- 01_Initial_Evaluation/
    |-- 02_Controlled_Augmentation_Experiments/
    |-- 03_Final_Evaluation_and_Domain_Shift/
    |-- 04_Supplementary_Qualitative_Analysis/
    |-- 05_Preservation_Diversity_Analysis/
    |-- 06_Refined_SAA_P50_Training/
    |-- 07_Final_Comparative_Analysis/
    |-- multi seed training/
    |-- README.md
    |-- .gitignore

## 8. Research Notebooks

| Notebook | Purpose |
|---|---|
| Notebook 01 | Initial evaluation and methodological validation |
| Notebook 02 | Controlled augmentation experiments and training |
| Notebook 03 | Final evaluation, domain shift and comparative analysis |

The repository also includes supplementary qualitative analysis,
training configurations, model checkpoints, experimental metrics,
visualisations and research metadata.

## 9. Principal Research Findings

- Data augmentation improved small-object detection compared
  with the no-augmentation baseline.
- SAA improved small-object preservation compared with matched
  conventional geometric augmentation.
- Stronger preservation constraints increased object preservation
  but reduced scaling diversity and increased fallback frequency.
- Relative augmentation effectiveness differed between in-domain
  and cross-domain evaluation.
- The refined SAA-P50 configuration increased scaling diversity
  while achieving numerically comparable detection performance
  to the original SAA in the single-seed evaluation.
- The independent detection benefit of adaptive scaling remains
  inconclusive and requires further experimental validation.

The findings do not establish universal superiority of SAA over
conventional augmentation.

## 10. Research Hypotheses

| ID | Research focus | Outcome |
|---|---|---|
| H1 | Small-object preservation | Supported |
| H2 | Preservation-diversity trade-off | Supported |
| H3 | Detection improvement over no augmentation | Supported |
| H4 | Domain-dependent augmentation effectiveness | Supported |
| H5 | Relaxed preservation constraints | Partially supported |
| H6 | Independent adaptive scaling benefit | Inconclusive |

## 11. Technologies

- Python
- Jupyter Notebook
- PyTorch
- Ultralytics YOLOv8
- NumPy
- Pandas
- OpenCV
- Matplotlib
- COCO evaluation tools

## 12. Reproducibility

The repository provides research notebooks, experimental
configurations, selected model checkpoints, evaluation results
and supporting research artifacts.

Dataset files, large raw prediction files, preliminary training
artifacts and Python virtual environments are not intended for
distribution through this repository.

Additional local research artifacts and the original backups are
retained separately.

Original integrity manifests describe the corresponding complete
research backups rather than the reduced repository contents.

Reproducing the experiments requires obtaining the datasets,
installing the required dependencies and configuring the
appropriate dataset and model paths.

## 13. Research Limitations and Future Work

- Additional repeated-seed evaluation of SAA-P50.
- Further investigation of independent adaptive scaling effects.
- Training and evaluation of intermediate preservation thresholds.
- Investigation of extremely small and distant objects.
- Further validation of cross-domain generalisation.

These directions form the foundation for subsequent RP4 research
and Master's thesis development.

## 14. Dataset and Software Attribution

VisDrone, COCO, Ultralytics and other third-party resources
remain subject to their respective licences and usage conditions.

## 15. Research Status

RP3 experimental research completed.
Further methodological validation and refinement are planned
for RP4.
