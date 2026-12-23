# Protocol: Notebook 8, Region Perturbation on Unseen Slides

Date: 23 December 2026. Defined before any perturbed patch was predicted.

## Research questions
- RQ1: Does blurring the central 32 × 32 region change the probability of the predicted class more than blurring a peripheral 32 × 32 block of the same size?
- RQ2: Does this dependence on the central region differ between the Baseline CNN and EfficientNetB0?
- RQ3: Is the center share of the Grad-CAM evidence (Notebook 6) associated with the change in the probability when the central region is blurred?

All hypotheses are non-directional.

## Data and models
- All 29,383 unique patches of the PCam test set (same order as Notebook 6).
- All ten runs of Notebook 5 (Baseline CNN and EfficientNetB0, seeds 42 to 46). No retraining.

## Conditions
- Grid of 3 × 3 blocks of 32 × 32 pixels; the central block defines the label.
- (a) original; (b) central block blurred; (c) each of the eight peripheral blocks blurred separately; (d) all peripheral blocks blurred, central block unchanged.
- Primary perturbation: Gaussian blur, σ = 5 pixels; the whole patch is blurred and the blurred pixels are copied into the selected region.
- Sensitivity perturbation: region filled with the mean color of the same patch.

## Measures
- Δp = probability of the predicted class (original) − probability of the same class (perturbed); predicted class from the Notebook 5 probabilities at 0.5.
- Center excess = Δp(central block) − mean Δp(eight peripheral blocks). Primary measure.

## Primary comparisons
1. Center excess of each model compared with zero (RQ1).
2. Center excess of EfficientNetB0 − Baseline CNN (RQ2).
3. Spearman correlation between center share and Δp(central block), averaged over seeds, per model (RQ3).

## Secondary analyses
Δp per outcome (TP, FP, TN, FN); ROC-AUC and share of changed predictions per condition; center excess with the mean-color fill; center excess without slide test_049; Δp(periphery).

## Uncertainty
Slide-level bootstrap, 1,000 resamples, seed 42 (as Notebook 6); 95% percentile CI; two-sided bootstrap p-value; Wilcoxon signed-rank test on slide values for RQ1 and RQ2; significance at p < 0.05; no adjustment for multiple comparisons; seed variation reported separately.

## Model randomization test (descriptive)
Seed 42 models; 1,000 random patches (seed 42); Grad-CAM maps with trained and random weights for the class predicted by the trained model; median Spearman similarity of the maps and mean center share.

## Limitation
Planned after the results of Notebooks 5 to 7 were known; perturbed predictions not yet calculated.
