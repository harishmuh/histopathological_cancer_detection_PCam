# Protocol: Notebook 9, Grad-CAM Layer Sensitivity on Unseen Slides

Date: 23 December 2026. Defined before any Grad-CAM map of the additional layers was calculated.

## Motivation
Notebook 6: Grad-CAM center share close to an even spread for both models (0.103 and 0.110; even spread 0.111).
Notebook 8: blurring the central block reduced the probability of Tumor of EfficientNetB0 about twice as much as a peripheral block; no such preference for the Baseline CNN. Grad-CAM and perturbation agreed for the Baseline CNN but not for EfficientNetB0.

## Research questions (all non-directional)
- RQ1: Does the center share of the Grad-CAM evidence depend on the target layer?
- RQ2: At which target layer does the distribution of the evidence over the nine 32 × 32 blocks agree best with Δp of the same blocks (Notebook 8)?
- RQ3: Does the result of Notebook 6 (center share does not distinguish TP from FP) hold at every target layer?

## Target layers
- EfficientNetB0: `top_activation` (3 × 3), `block6a_expand_activation` (6 × 6, reference, Notebooks 3 and 6), `block4a_expand_activation` (12 × 12), `block3a_expand_activation` (24 × 24).
- Baseline CNN: second Conv2D (48 × 48), third Conv2D (24 × 24, reference). First Conv2D not used.

## Method
- Grad-CAM as in Notebook 6 (gradient of the Tumor logit, oriented to the predicted class, rectified); all layers of a model from one forward and backward pass.
- Every map divided into 3 × 3 equal blocks (all resolutions divisible by 3, no interpolation). Center share = share of the central block. Maps without positive evidence excluded.
- Agreement = Spearman correlation per patch between the nine block shares and the nine Δp values (blur, predicted class) of Notebook 8. Secondary: top-block agreement (chance 1/9). All patches used.
- All 29,383 unique PCam test patches; all ten runs of Notebook 5. No retraining.

## Primary comparisons (one per model and question)
Highest-resolution layer (EfficientNetB0 24 × 24; Baseline CNN 48 × 48) versus reference layer:
1. Difference in center share (RQ1).
2. Difference in agreement (RQ2).
3. Center share TP − FP at the highest-resolution layer (RQ3).
All other layers, outcomes and measures are secondary or descriptive.

## Uncertainty
Slide-level bootstrap, 1,000 resamples, seed 42; mean over seeds within each resample; 95% percentile CI; two-sided bootstrap p; Wilcoxon signed-rank test on slide values for comparisons 1 and 2; significance at p < 0.05; no adjustment for multiple comparisons; seed variation reported separately.

## Checks
- Every layer has the expected resolution; the Grad-CAM path reproduces the model output and Notebook 5; the reference layers reproduce the center share of Notebook 6 (tolerance 0.001).
- Model randomization test for every layer (seed 42, 1,000 random patches). A layer whose maps are similar to those of the random model is not used for conclusions.

## Pre-specified reading of the results
- Center share of EfficientNetB0 above 0.111 and higher agreement at 12 × 12 or 24 × 24: the disagreement in Notebook 8 is probably due to the layer resolution.
- Even spread at all layers: Grad-CAM on this model does not capture the dependence on the center.
- Early layers failing the randomization test: higher resolution, but maps not trustworthy.

## Limitation
Planned after the results of Notebooks 5 to 8 were known; maps of the additional layers not yet calculated.
