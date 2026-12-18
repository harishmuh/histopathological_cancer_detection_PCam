# Compact CNN versus EfficientNetB0 for Tumor Detection in Lymph Node Patches: Performance and Grad-CAM Evidence on Unseen Slides

This project examines how well deep learning models classify small histopathology image patches from lymph node tissue as **Tumor** or **Non-tumor**, and where in the patch the evidence for their predictions lies. A compact convolutional neural network (CNN) with about 0.10 million parameters is compared with EfficientNetB0, an ImageNet-pretrained network with about 4.05 million parameters. The models are evaluated on tissue slides that were not used during model development, and their predictions are examined with Grad-CAM.

The work is organised into six connected notebooks in three phases: an initial study, a slide-independent re-evaluation, and an in-depth analysis.

> **Scope:** This project evaluates patch-level image classification on data from one source (CAMELYON16). It does not perform whole-slide analysis and does not validate a clinical diagnostic tool.

> **What changed since version 2.0:** Notebooks 5 and 6 were added. The two main models were trained five times with weights and thresholds selected on unseen slides (Notebook 5), and Grad-CAM was applied to all unique patches of the unseen test slides (Notebook 6). The main findings and the research questions are now based on these two notebooks. The results of Notebooks 1 to 4 are unchanged. Earlier versions of this page are available under the tags [`v1.0`](https://github.com/harishmuh/histopathological_cancer_detection_PCam/tree/v1.0) and [`v2.0`](https://github.com/harishmuh/histopathological_cancer_detection_PCam/tree/v2.0).

### Study at a glance

```mermaid
flowchart LR
    subgraph P1["Phase 1: Initial study"]
        N1["1. Exploratory data analysis"] --> N2["2. Model development"] --> N3["3. Grad-CAM on 20 patches"]
    end
    subgraph P2["Phase 2: Slide-independent re-evaluation"]
        N4["4. Evaluation on unseen slides"]
    end
    subgraph P3["Phase 3: In-depth analysis"]
        N5["5. Repeated training, five seeds"] --> N6["6. Grad-CAM on all test patches"]
    end
    N3 --> N4 --> N5
```

| Phase | Notebook | Question | Key result |
|---|---|---|---|
| 1. Initial study | [1. Exploratory data analysis](https://colab.research.google.com/drive/1OBdHzRYHUnBSCYgP6_vZC9hh8NsRRH7l?usp=sharing) | What are the properties of the dataset? | Technically consistent data; the label depends only on the central 32 × 32 region |
| | [2. Model development](https://colab.research.google.com/drive/1Bx0hhaj7sm0DtdRw46hPiDdYOuZaLgMF?usp=sharing) | How well do three CNN approaches classify the patches? | ROC-AUC 0.964 to 0.984 on an internal test set |
| | [3. Explainability](https://colab.research.google.com/drive/1zKpHzPHPHaJIIjUyOTVAbgG6Dg6tCvww?usp=sharing) | Where does the Grad-CAM evidence lie on selected patches? | Evidence spread over the whole patch, not concentrated in the label region |
| 2. Slide-independent re-evaluation | [4. Slide-independent evaluation](https://colab.research.google.com/drive/15UMP7hYAulcfcaiF6JRBlzH8fPsz3Ddl?usp=sharing) | Do the results hold on slides that were not used during model development? | All test slides of Notebook 2 also occur in the training set; ROC-AUC 0.865 to 0.907 on unseen slides |
| 3. In-depth analysis | [5. Repeated training](https://colab.research.google.com/drive/171900LYud0Q9H7CkKX_SNqQiFNioRHiD?usp=sharing) | Do the compact CNN and EfficientNetB0 differ on unseen slides when the training is repeated? | No clear difference in ROC-AUC; the compact CNN is less stable across seeds |
| | [6. Grad-CAM on unseen slides](https://colab.research.google.com/drive/1Ov1v0F-tSGGAQIf5IpXf1OAmJ54itkcS?usp=sharing) | Where does the evidence lie, and does it differ between correct and incorrect predictions? | Evidence spread evenly in both models; its location hardly distinguishes correct from incorrect predictions |

**Why three phases?** The initial study used a random patch-level split. Notebook 4 showed that this split placed patches of the same slides in the training and test sets, which made the results too optimistic. Notebooks 5 and 6 were therefore designed to answer the main questions on unseen slides, with repeated training and statistical comparisons. They were planned after the results of Notebook 4 were known, which should be considered when interpreting them.

---

### Main findings

The findings below come from Phase 3 (Notebooks 5 and 6), unless stated otherwise.

- **No clear difference in performance on unseen slides.** Over five training runs, the mean ROC-AUC on 129 unseen slides was 0.905 for the compact Baseline CNN and 0.912 for EfficientNetB0. The difference of 0.007 was uncertain (95% CI −0.025 to 0.050), although EfficientNetB0 has about 40 times as many parameters.
- **The compact CNN was less stable.** The standard deviation of the ROC-AUC across the five seeds was 0.013 for the Baseline CNN and 0.003 for EfficientNetB0. For the Baseline CNN, the variation between runs was larger than the difference between the models.
- **Decision thresholds did not transfer fully.** Thresholds selected for 95% recall on one group of unseen slides reached a recall of about 0.90 and a specificity of about 0.70 on another group.
- **The evidence was not concentrated in the label region.** The mean share of the Grad-CAM evidence inside the central 32 × 32 region was 0.103 for the Baseline CNN and 0.110 for EfficientNetB0, close to the 0.111 expected for an even spread. The difference between the models was consistent but small (0.007, 95% CI 0.005 to 0.010).
- **The location of the evidence hardly distinguished correct from incorrect predictions.** The center share did not differ between true positives and false positives. A small difference between true negatives and false negatives remained within slides for the Baseline CNN only. As a secondary finding, the false positives of the Baseline CNN were associated with stronger and more localised evidence than its true positives, whereas the opposite was found for EfficientNetB0.
- **The initial results were optimistic (Phase 2).** All 216 slides of the internal test set also occurred in the training set. On this set, the ROC-AUC was 0.964 to 0.984, compared with 0.865 to 0.907 on unseen slides for the same models.

### Key terms

| Term | Meaning in this project |
|---|---|
| **Patch** | A 96 × 96 pixel image taken from a histopathology scan of lymph node tissue |
| **Slide** | A digital scan of one tissue section. Many patches come from the same slide, and they often look similar. |
| **Unseen slides** | Slides that were not used in any step of model development. Here, these are the slides of the official PCam test and validation sets. |
| **Internal test set** | The test patches of Notebook 2. They come from the same slides as the training patches. |
| **Tumor / Non-tumor** | The patch label. A patch is labelled Tumor if at least one tumor pixel is present in its central 32 × 32 pixel region; otherwise, it is labelled Non-tumor. |
| **TP, TN, FP, FN** | True positive, true negative, false positive, and false negative predictions. A false positive is a Non-tumor patch predicted as Tumor; a false negative is a Tumor patch predicted as Non-tumor. |
| **Seed** | A number that controls the random parts of training. Training with different seeds shows how much a result depends on chance. |
| **ROC-AUC** | A measure of how well a model ranks Tumor patches above Non-tumor patches across thresholds. A value of 1.0 indicates perfect ranking; 0.5 indicates chance level. |
| **Recall / Specificity** | The proportion of Tumor patches classified as Tumor, and of Non-tumor patches classified as Non-tumor. |
| **Grad-CAM** | Gradient-weighted Class Activation Mapping, a method that produces a heatmap of the image regions associated with a prediction. |
| **Center share** | The share of the Grad-CAM evidence inside the central 32 × 32 region. It is 0.111 if the evidence is spread evenly over the patch. |
| **Within-slide comparison** | A comparison of patches from the same slide only, which removes differences between slides such as staining. |
| **95% CI** | 95% confidence interval: the range of values that is consistent with the data. If the interval of a difference excludes zero, the difference is significant at p < 0.05. |

### Research questions

- **RQ1:** Does a compact CNN (about 0.10 million parameters) differ from EfficientNetB0 (about 4.05 million parameters) in ROC-AUC on unseen slides when the training is repeated with five seeds?
- **RQ2:** Does the share of the Grad-CAM evidence inside the central label region differ between the two models?
- **RQ3:** Do the Grad-CAM measures differ between correct and incorrect predictions of the same predicted class?

Each notebook numbers its own, more detailed questions. The table shows how they relate to the research questions above.

| Notebook | Its own questions | Contribution |
|---|---|---|
| 1 | Dataset properties | Background for all RQs |
| 2 | RQ1 to RQ4 (performance and cost on the internal test set) | Background for RQ1 |
| 3 | RQ1 to RQ3 (Grad-CAM on 20 selected patches) | Method and background for RQ2 and RQ3 |
| 4 | RQ1 to RQ3 (shared slides, performance on unseen slides) | Reason for Phase 3 |
| 5 | RQ1 to RQ3 (repeated training) | RQ1 |
| 6 | RQ1 and RQ2 (Grad-CAM on all patches) | RQ2 and RQ3 |

---

### Dataset

The study uses a duplicate-filtered version of the [PatchCamelyon (PCam) dataset](https://github.com/basveeling/pcam) (Veeling et al., 2018). PCam is derived from lymph node histopathology images in the [CAMELYON16 challenge](https://doi.org/10.1001/jama.2017.14585) (Ehteshami Bejnordi et al., 2017). This version was published for the Kaggle competition [Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection/data). A copy of the archive used in this project is available [here](https://drive.google.com/file/d/12hAmCswQ_cpOxdP4-10YtNG9JXmkcupv/view?usp=sharing). The unseen slides come from the official PCam release, which is provided by its authors on [Google Drive](https://drive.google.com/drive/folders/1gHou49cA1s5vua2V5L98Lt8TiWA3FrKB) and [Zenodo](https://zenodo.org/records/2546921).

| Set | Patches | Slides | Tumor patches | Use |
|---|---:|---:|---:|---|
| Development data (Kaggle version) | 220,025 | 216 | 40.5% | Training (154,017 patches in all phases); validation and internal test set in Phase 1 |
| PCam validation set | 32,768 | 54 | 50.0% | Additional threshold analysis (Phase 2); selection of weights and thresholds (Phase 3) |
| PCam test set | 32,768 | 129 | 50.0% | Evaluation on unseen slides (Phases 2 and 3); 29,383 unique patches in Notebook 6 |

The three sets have no slide in common. The slides of the development data were identified with a [public table](https://github.com/aRealGem/histopath-cancer-detection) that assigns each patch to its slide. This table was not published by the PCam authors. It agreed with the dataset labels and with the official PCam training metadata, but the assignment of single patches was not verified.

**How the labels work.** The label depends only on the central 32 × 32 pixel region, which covers one ninth of the patch. Tumor tissue outside this region does not change the label, although the models receive the entire 96 × 96 image as input. This distinction is important when interpreting the Grad-CAM heatmaps.

![Representative PCam histopathology patches](figures/sample_images.png)

---

### Methods

#### Phase 1: Initial study (Notebooks 1 to 3)

The exploratory analysis checked the readability, format, labels, and exact duplicates of all images, and described the class balance and colour characteristics.

Three models were trained once on a random, stratified patch-level split (70% training, 15% validation, 15% test, seed 42).

| Model | Description | Parameters |
|---|---|---:|
| **Baseline CNN** | A custom CNN with three convolutional blocks, trained from scratch | 101,569 |
| **Augmented CNN** | The same CNN trained with random flips and rotations of up to ±90° | 101,569 |
| **EfficientNetB0** | A CNN (Tan & Le, 2019) initialised with ImageNet weights and fine-tuned on the patches | 4,050,852 |

Grad-CAM (Selvaraju et al., 2017) was then applied to 20 test patches, five per prediction outcome, selected from the most confident predictions after an image-quality filter.

<details>
<summary><strong>Training configuration (used in Phases 1 and 3)</strong></summary>

| Setting | Configuration |
|---|---|
| Input | 96 × 96 RGB images |
| Training budget | 20 epochs per model (EfficientNetB0: 5 epochs with a frozen backbone, then 15 epochs of fine-tuning of the final 30 layers) |
| Batch size | 128 |
| Loss | Binary cross-entropy |
| Optimiser | Adam (Kingma & Ba, 2015) |
| Learning-rate schedule | Cosine decay (Loshchilov & Hutter, 2017) |
| Model selection | Weights from the epoch with the highest validation ROC-AUC |
| Early stopping | Not used |
| Decision threshold | 0.5, and the highest threshold with at least 95% recall on the validation set |

</details>

<details>
<summary><strong>Image-quality filter for the Grad-CAM examples (Notebooks 3 and 6)</strong></summary>

| Criterion | Purpose | Threshold |
|---|---|---|
| Tissue fraction | Excludes empty background | ≥ 0.70 (whole patch), ≥ 0.80 (central region) |
| Black pixel fraction | Excludes black padding | ≤ 0.05 |
| Median gray level of tissue | Excludes images that are too dark or too pale | 90 to 200 |
| Gray-level standard deviation | Excludes flat images | ≥ 18 |
| Nuclear fraction | Excludes images without visible nuclei | ≥ 0.10 |
| H&E colour fraction (blue > green) | Excludes brown or yellow debris and pigment | ≥ 0.85 |
| Sharpness (variance of the Laplacian) | Excludes blurred images | ≥ 3,479.8 |

</details>

#### Phase 2: Slide-independent re-evaluation (Notebook 4)

The overlap of slides between the training and internal test sets was examined with the public slide table. The three trained models were then applied, without retraining, to the PCam test set. The confidence intervals were calculated with the slide as the resampling unit, because patches from the same slide are not independent (Rutter, 2000).

#### Phase 3: In-depth analysis (Notebooks 5 and 6)

**Repeated training (Notebook 5).** The Baseline CNN and EfficientNetB0 were each trained with five seeds (42 to 46). The training patches and settings were the same as in Phase 1. The weights and the operating thresholds were selected on the PCam validation set (54 unseen slides), and the models were evaluated on the PCam test set (129 other unseen slides). The Augmented CNN was not trained again, because the comparison of interest is between a compact CNN and a pretrained network.

**Grad-CAM on all patches (Notebook 6).** Grad-CAM was applied to all 29,383 unique patches of the PCam test set and to all ten trained models. The method was the same as in Notebook 3. The target layers were the last convolutional layer of the Baseline CNN (24 × 24 positions) and `block6a_expand_activation` of EfficientNetB0 (6 × 6 positions). Each heatmap was summarised with three measures.

| Measure | Definition | Role |
|---|---|---|
| Center share | Evidence inside the central 32 × 32 region divided by the total evidence | Primary; compared between and within models |
| Active area | Share of heatmap positions above 50% of the maximum of the same patch | Secondary; compared within models only |
| Peak strength | Maximum evidence of the patch relative to the 99th percentile of the same run | Secondary; compared within models only |

**Statistics.** The evaluation rules were defined before the training (Notebook 5) and before the heatmaps were calculated (Notebook 6). The results were averaged over the five seeds, and the variation between seeds was reported as the standard deviation. The 95% confidence intervals and p-values were calculated with a slide-level bootstrap (1,000 resamples). In Notebook 6, the Wilcoxon signed-rank test (Wilcoxon, 1945) was applied to one value per slide as an additional analysis. True positives were compared with false positives, and true negatives with false negatives, because these pairs have the same predicted class. These comparisons were made over all patches and within slides. The p-values were not adjusted for multiple comparisons; the primary comparisons were therefore defined in advance.

**Illustrative examples.** Three patches per outcome were selected at random (seed 42) among the patches that passed the image-quality filter and had the same outcome for both models.

---

### Results

#### Phase 3: Performance on unseen slides (RQ1)

| Model | ROC-AUC, mean ± SD over 5 seeds | 95% CI (slide level) | Recall at operating threshold | Specificity at operating threshold |
|---|---:|---:|---:|---:|
| Baseline CNN | 0.905 ± 0.013 | 0.864 to 0.938 | 0.899 ± 0.023 | 0.697 ± 0.029 |
| EfficientNetB0 | 0.912 ± 0.003 | 0.883 to 0.937 | 0.904 ± 0.010 | 0.698 ± 0.012 |
| Difference (EfficientNetB0 − Baseline CNN) | 0.007 | −0.025 to 0.050 | 0.006 (−0.040 to 0.065) | 0.002 (−0.010 to 0.014) |

*The PCam test set contains 32,768 patches from 129 unseen slides. The operating thresholds were selected for at least 95% recall on the PCam validation set. The same results were obtained without duplicate patches (ROC-AUC difference 0.005, 95% CI −0.028 to 0.053).*

<p align="center"><img src="figures/nb5_test_auc_per_seed.png" alt="ROC-AUC of each seed on the PCam test set" width="60%"></p>
<p align="center"><em>ROC-AUC of each training run on unseen slides. Dots: seeds; black line: mean; bar: 95% slide-level confidence interval.</em></p>

EfficientNetB0 had the higher ROC-AUC in three of the five seeds. On the PCam validation set, the Baseline CNN had the higher value in all five seeds, so the order of the two models depended on the slides that were evaluated.

The recall varied strongly between slides. One slide was difficult for both models in all ten runs, and three further slides in eight or nine runs. Other slides were difficult for only one of the two models.

<p align="center"><img src="figures/nb5_recall_per_slide_two_models.png" alt="Recall per slide of the two models" width="45%"></p>
<p align="center"><em>Recall of each slide at the threshold of 0.5, averaged over the five seeds. Slides far from the diagonal were difficult for one model only.</em></p>

#### Phase 3: Location of the evidence (RQ2)

| Comparison | Estimate | 95% CI | p (bootstrap) | p (Wilcoxon) | Seeds in the same direction |
|---|---:|---:|---:|---:|---:|
| Center share, EfficientNetB0 − Baseline CNN | 0.007 | 0.005 to 0.010 | ≤ 0.002 | < 0.001 | 5 of 5 |
| Center share, Baseline CNN − 0.111 | −0.009 | −0.010 to −0.007 | ≤ 0.002 | < 0.001 | 5 of 5 |
| Center share, EfficientNetB0 − 0.111 | −0.001 | −0.004 to 0.001 | 0.26 | 0.19 | 4 of 5 |

*All 29,383 unique patches of the PCam test set; 129 slides. With 1,000 bootstrap resamples, the smallest possible p-value is about 0.002.*

<p align="center"><img src="figures/nb6_center_share_per_outcome.png" alt="Center share per outcome for both models" width="70%"></p>
<p align="center"><em>Mean center share per outcome. Dots: seeds; line: mean; dashed line: even spread of the evidence (0.111).</em></p>

Both models spread their evidence over the whole patch, in proportion to the area. The Baseline CNN produced small and localised areas of evidence (mean active area 0.050), whereas EfficientNetB0 produced broader areas (0.152). This difference is partly due to the resolution of the heatmaps and was not tested.

#### Phase 3: Correct and incorrect predictions (RQ3)

| Model | Comparison | Center share, all patches | Center share, within slides |
|---|---|---:|---:|
| Baseline CNN | TP − FP | 0.004 (−0.001 to 0.008; p = 0.08) | 0.004 (−0.002 to 0.009; p = 0.20) |
| Baseline CNN | TN − FN | −0.009 (−0.012 to −0.006; p ≤ 0.002) | −0.009 (−0.013 to −0.006; p ≤ 0.002) |
| EfficientNetB0 | TP − FP | 0.003 (−0.005 to 0.010; p = 0.46) | 0.004 (−0.011 to 0.016; p = 0.60) |
| EfficientNetB0 | TN − FN | 0.011 (0.005 to 0.016; p ≤ 0.002) | 0.007 (−0.002 to 0.015; p = 0.14) |

*Estimate (95% CI; p from the slide-level bootstrap). Within slides, only slides with at least five patches of each outcome were used (28 to 46 slides per run).*

The difference between TN and FN patches of EfficientNetB0 disappeared within slides. The false negatives are concentrated on a few difficult slides, so this difference probably reflected differences between slides rather than between correct and incorrect predictions.

<details>
<summary><strong>Secondary measures: active area and peak strength</strong></summary>

| Model | Comparison | Peak strength, all patches | Peak strength, within slides |
|---|---|---:|---:|
| Baseline CNN | TP − FP | −0.52 (−0.69 to −0.35; p ≤ 0.002) | −0.37 (−0.58 to −0.19; p ≤ 0.002) |
| EfficientNetB0 | TP − FP | 0.22 (0.17 to 0.27; p ≤ 0.002) | 0.24 (0.17 to 0.32; p ≤ 0.002) |

In the Baseline CNN, false positives had stronger and more localised evidence than true positives (active area TP − FP: 0.008, 95% CI 0.006 to 0.011). In EfficientNetB0, the evidence of false positives was weaker than that of true positives. The differences between TN and FN patches were small and partly inconsistent between the bootstrap and the Wilcoxon test. These comparisons were not adjusted for multiple comparisons and should be interpreted with care.

<p align="center"><img src="figures/nb6_within_slide_differences.png" alt="Within-slide differences in center share" width="75%"></p>

</details>

#### Phase 3: Illustrative examples

The examples were selected at random and are not used for any statistical comparison. The dashed square marks the central 32 × 32 region. Colour scales are shared within a model but not between the models. The examples were described by the author, who is not a pathologist; the descriptions refer to nuclear morphology only and do not identify tumor cells.

| True positives | False positives |
|:---:|:---:|
| ![TP examples](figures/nb6_examples_tp.png) | ![FP examples](figures/nb6_examples_fp.png) |
| The patches contain cells with large pleomorphic nuclei. The Baseline CNN highlighted small, localised areas, inside or outside the central region; EfficientNetB0 showed broader areas. | The patches contain a mixture of elongated or irregular nuclei and fibrous tissue. The strongest evidence lay mainly outside the central region, and the probabilities were close to the threshold. |

<details>
<summary><strong>True negative and false negative examples</strong></summary>

| True negatives | False negatives |
|:---:|:---:|
| ![TN examples](figures/nb6_examples_tn.png) | ![FN examples](figures/nb6_examples_fn.png) |
| Mainly small, round, densely stained nuclei of uniform size, resembling lymphocytes. Both models showed weak evidence. | No clear group of large pleomorphic nuclei was observed in the central region. The evidence of both models was weak and diffuse. |

</details>

#### Phase 2: Slide-independent re-evaluation

<details>
<summary><strong>Results of Notebook 4</strong></summary>

| Model | ROC-AUC, internal test set (95% CI) | ROC-AUC, unseen slides (95% CI) | Recall, internal → unseen | Specificity, internal → unseen |
|---|---:|---:|---:|---:|
| Baseline CNN | 0.984 (0.980–0.988) | 0.896 (0.858–0.933) | 95.1% → 70.3% | 92.7% → 92.2% |
| Augmented CNN | 0.964 (0.955–0.972) | 0.865 (0.802–0.922) | 94.9% → 79.6% | 80.3% → 80.4% |
| EfficientNetB0 | 0.979 (0.973–0.984) | 0.907 (0.878–0.932) | 95.1% → 77.1% | 88.7% → 89.7% |

*Single training run per model, with weights and thresholds selected on the validation set of Notebook 2. All intervals are 95% slide-level bootstrap intervals.*

All 216 slides of the internal test set also occurred in the training set. With the slide as the resampling unit, the confidence intervals of the ROC-AUC were about four times wider than with the patch as the unit.

![Performance on the internal test set and on unseen slides](figures/original_vs_unseen_slides.png)

</details>

#### Phase 1: Initial study

<details>
<summary><strong>Results of Notebooks 1 to 3 (internal test set with shared slides)</strong></summary>

**Dataset.** All 220,025 labelled patches and 57,458 unlabelled images were read successfully, and no exact duplicates were found. The labelled set contains 130,908 Non-tumor patches (59.5%) and 89,117 Tumor patches (40.5%).

**Performance on the internal test set.**

| Model | ROC-AUC (95% CI, patch level) | Recall | Specificity | Parameters | Median time per epoch |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.9843 (0.9831–0.9854) | 95.1% | 92.7% | 101,569 | 55.9 s |
| Augmented CNN | 0.9638 (0.9618–0.9656) | 94.9% | 80.3% | 101,569 | 54.9 s |
| EfficientNetB0 | 0.9789 (0.9776–0.9802) | 95.1% | 88.7% | 4,050,852 | 53.5 s |

*These values are optimistic, because the internal test set shares its slides with the training set (Phase 2). The ranking of the models was not confirmed on unseen slides.*

![ROC curves on the internal test set](figures/roc_curves.png)

**Grad-CAM on 20 selected patches.** The mean center share was 0.116 (Baseline CNN), 0.113 (Augmented CNN), and 0.095 (EfficientNetB0). The order of the Baseline CNN and EfficientNetB0 was reversed on all patches of unseen slides in Notebook 6, which shows that a small selected sample may not represent a model's behaviour.

</details>

---

### Discussion

- **Compact versus pretrained models.** On unseen slides, the compact CNN reached a similar ROC-AUC as EfficientNetB0 with about 40 times fewer parameters. Raghu et al. (2019) made a similar observation in medical imaging tasks. However, the compact CNN depended more on the individual training run, so comparisons between such models should be based on several runs.
- **Evaluation on unseen slides.** The internal test set gave optimistic results and a ranking of the models that was not confirmed on unseen slides. Shared subjects between training and test data are known to inflate performance in digital pathology (Bussola et al., 2021). The decrease cannot be attributed to the shared slides alone, because the test sets also differ in their slides.
- **Location of the evidence.** Both models spread their evidence over the whole patch rather than concentrating it in the region that defines the label. A possible explanation is that the models receive the whole patch and combine all positions by global average pooling, while the labelling rule is not given to them.
- **Correct and incorrect predictions.** The location of the evidence was of little use for recognising incorrect predictions. A strong and localised area of evidence in the Baseline CNN did not indicate a reliable Tumor prediction; it was more typical of false positives. The within-slide comparison showed that some differences between outcomes can result from differences between slides.
- **Possible causes of errors.** Besides the appearance of the tissue, a false positive may result from tissue outside the labelled region, and a false negative may contain only a small amount of tumor tissue near the border of an annotation (Litjens et al., 2018). Neither explanation could be examined without the original annotations or a pathologist.

### Limitations

- **Design after earlier results.** Notebooks 5 and 6 were planned after the results of Notebook 4 were known, and the PCam test set had already been evaluated with the earlier models.
- **Training data.** All models were trained on patches from 216 slides with a patch-level split. The training settings (20 epochs, 96 × 96 input, no colour augmentation) were not varied.
- **Five seeds.** Five runs give only a rough estimate of the variation between runs. The confidence intervals do not include this variation.
- **Grad-CAM.** Grad-CAM shows where the output is sensitive to the image, but not why a prediction was made. Saliency maps have shown limited localisation accuracy and reliability in medical imaging (Arun et al., 2021; Venkatesh et al., 2024). The faithfulness of the heatmaps was not tested, and the heatmaps of the two models differ in resolution.
- **Multiple comparisons.** The secondary comparisons were not adjusted for multiplicity.
- **No pathological validation.** No tumor annotations were available at the patch level, and the examples were not reviewed by a pathologist.
- **One data source.** All slides come from the CAMELYON16 challenge. Slides from other hospitals, scanners, or staining protocols were not evaluated.
- **Patch-level task.** The study does not address slide-level diagnosis or clinical use.

### Future work

1. **Comparison with tumor annotations:** Compare the heatmaps with the tumor annotations of the original slides.
2. **Review by a pathologist:** Review the difficult slides and the false positive and false negative patches.
3. **Faithfulness of the heatmaps:** Test the heatmaps, for example by randomising the model weights, and compare Grad-CAM with other explanation methods.
4. **Stain variation:** Train with colour or stain augmentation and evaluate on slides from other hospitals (Tellez et al., 2019).
5. **Calibration:** Calibrate the predicted probabilities, so that thresholds can be transferred between slides and models.

### Conclusion

- **RQ1.** On unseen slides, the compact Baseline CNN and EfficientNetB0 did not differ clearly in ROC-AUC (0.905 and 0.912; difference 0.007, 95% CI −0.025 to 0.050). The compact CNN was less stable across training runs.
- **RQ2.** Neither model concentrated its Grad-CAM evidence in the region that defines the label. The center share was close to an even spread in both models, and the difference between them was small (0.007).
- **RQ3.** The location of the evidence hardly distinguished correct from incorrect predictions. Only the Baseline CNN showed a small difference between true negatives and false negatives within slides. The false positives of the Baseline CNN were associated with strong and localised evidence.

Taken together, a compact CNN can reach a similar discrimination as a pretrained network on unseen slides, but its result depends more on the training run, and its heatmaps do not show whether a prediction is reliable. Evaluations of such models should use unseen slides, several training runs, and comparisons that account for the slide.

### Reproducibility

1. **Environment:** Google Colab with TensorFlow/Keras. Package versions are listed in `requirements.txt`.
2. **Execution order:** Run the notebooks in the order 1 to 6. Notebooks 3 and 4 use the outputs of Notebook 2, and Notebook 6 uses the outputs of Notebook 5. The outputs are saved to Google Drive.
3. **GPU time (Tesla T4):** Notebook 2 trains three models of about 20 minutes each. Notebook 5 trains ten models (about 3.5 hours in total) and can be continued after an interruption. Notebook 6 needs about 30 minutes. Notebooks 1, 3, and 4 need little or no training time.
4. **Data:** The development archive is about 6.8 GB. The PCam test and validation sets (about 0.8 GB each) are downloaded from the PCam authors and verified with MD5 checksums. No data are stored in this repository.
5. **Randomness:** The data split uses seed 42. The training seeds of Notebook 5 are 42 to 46. Small differences between runs with the same seed can occur on a GPU.

### References

- Arun, N., Gaw, N., Singh, P., Chang, K., Aggarwal, M., Chen, B., et al. (2021). Assessing the trustworthiness of saliency maps for localizing abnormalities in medical imaging. *Radiology: Artificial Intelligence*, 3(6), e200267. https://doi.org/10.1148/ryai.2021200267
- Bussola, N., Marcolini, A., Maggio, V., Jurman, G., & Furlanello, C. (2021). AI slipping on tiles: Data leakage in digital pathology. *Pattern Recognition. ICPR International Workshops and Challenges*, 167–182. https://doi.org/10.1007/978-3-030-68763-2_13
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Ehteshami Bejnordi, B., Veta, M., van Diest, P. J., et al. (2017). Diagnostic assessment of deep learning algorithms for detection of lymph node metastases in women with breast cancer. *JAMA*, 318(22), 2199–2210. https://doi.org/10.1001/jama.2017.14585
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations*.
- Litjens, G., Bandi, P., Ehteshami Bejnordi, B., Geessink, O., Balkenhol, M., Bult, P., et al. (2018). 1399 H&E-stained sentinel lymph node sections of breast cancer patients: The CAMELYON dataset. *GigaScience*, 7(6), giy065. https://doi.org/10.1093/gigascience/giy065
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *International Conference on Learning Representations*.
- Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019). Transfusion: Understanding transfer learning for medical imaging. *Advances in Neural Information Processing Systems*, 32.
- Rutter, C. M. (2000). Bootstrap estimation of diagnostic accuracy with patient-clustered data. *Academic Radiology*, 7(6), 413–419. https://doi.org/10.1016/s1076-6332(00)80381-5
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision*, 618–626.
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *International Conference on Machine Learning*, 6105–6114.
- Tellez, D., Litjens, G., Bándi, P., et al. (2019). Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology. *Medical Image Analysis*, 58, 101544.
- Veeling, B. S., Linmans, J., Winkens, J., Cohen, T., & Welling, M. (2018). Rotation equivariant CNNs for digital pathology. *MICCAI 2018*, 210–218. https://doi.org/10.1007/978-3-030-00934-2_24
- Venkatesh, K., Mutasa, S., Moore, F., Sulam, J., & Yi, P. H. (2024). Gradient-based saliency maps are not trustworthy visual explanations of automated AI musculoskeletal diagnoses. *Journal of Imaging Informatics in Medicine*, 37, 2490–2499. https://doi.org/10.1007/s10278-024-01136-4
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin*, 1(6), 80–83. https://doi.org/10.2307/3001968

### Version history

| Version | Content |
|---|---|
| [`v1.0`](https://github.com/harishmuh/histopathological_cancer_detection_PCam/tree/v1.0) | Notebooks 1 to 3 (initial study) |
| [`v2.0`](https://github.com/harishmuh/histopathological_cancer_detection_PCam/tree/v2.0) | Notebook 4 added (slide-independent re-evaluation) |
| `v3.0` | Notebooks 5 and 6 added (in-depth analysis); main findings and research questions revised |

### License

The original code in this repository is released under the **MIT License**. The original PatchCamelyon (PCam) dataset is provided under **CC0**, according to the [official PCam repository](https://github.com/basveeling/pcam). The MIT License applies only to the original code of this project and does not replace the terms that apply to the PCam data or other third-party materials. The dataset is not distributed in this repository, and users should check the terms of the specific dataset copy that they download.
