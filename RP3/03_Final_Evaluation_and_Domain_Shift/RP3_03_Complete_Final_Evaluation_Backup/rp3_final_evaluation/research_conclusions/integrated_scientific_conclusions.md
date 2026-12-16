# Integrated Research Conclusions

## Research objective

This research investigates the impact of data augmentation
and domain shift on small-object detection using six
controlled YOLOv8n training configurations.

The proposed small-object-aware augmentation methodology
combines density-dependent adaptive scaling and
small-object preservation constraints.

## Augmentation-level effectiveness

Complete SAA achieved
98.5394%
final small-object preservation compared with
60.2457%
for the matched baseline.

The improvement was
38.2937 percentage points,
with an individual 95% bootstrap confidence interval of
[33.7417,
42.7964].

Adaptive scaling improved candidate preservation and
reduced identity fallback frequency. Preservation
constraints improved final small-object preservation.

However, preservation must be considered together
with transformation diversity and fallback frequency.

## Detection-level effectiveness

Complete SAA achieved APsmall values of
14.5957%
on VisDrone and
4.0109%
on COCO.

Both values exceed the no-augmentation baseline.

Conventional augmentation achieved higher observed
primary APsmall than complete SAA in both domains.

The research therefore does not establish overall
detection superiority of complete SAA over
conventional augmentation.

## Cross-domain generalisation

All six models exhibited lower APsmall on COCO
than on VisDrone.

Complete SAA retained
27.4798%
of its source-domain APsmall on the target dataset.

The highest observed primary source-domain APsmall
was achieved by E1.

The highest observed primary target-domain APsmall
and cross-domain retention were achieved by
E5 and
E5, respectively.

These rankings describe observed point estimates
and do not independently establish statistical
superiority.

## Principal scientific contribution

The research demonstrates that small-object
preservation during augmentation can be improved
substantially through adaptive scaling and
preservation constraints.

However, improved augmentation-level preservation
does not necessarily translate into superior
detection-level performance.

The results identify a trade-off between annotation
preservation, transformation diversity and downstream
detection effectiveness.

## Statistical interpretation

Bootstrap confidence intervals quantify evaluation-image
sampling uncertainty conditional on the trained models.

Training-seed uncertainty is not estimated.

Individual confidence intervals are not adjusted for
multiple comparisons.

## Final conclusion

Small-object-aware augmentation is supported as an
effective annotation-preservation methodology under
the investigated augmentation conditions.

Its superiority as a general detection augmentation
strategy is not established by the present experiments.

Future research should investigate preservation-aware
transformation diversity, independent evaluation
populations and repeated model training.