# Histopathological Cancer Detection PCam


# Tumor Detection in Lymph Node Histopathology Images: Comparing CNN Approaches and Examining Them with Grad-CAM

This project investigates deep learning approaches for classifying histopathology image patches of lymph node tissue as Tumor or Non-tumor. Using the PatchCamelyon (PCam) dataset, it characterizes the data, compares a baseline convolutional neural network (CNN), the same CNN with geometric data augmentation, and an EfficientNetB0 transfer learning model, and uses Grad-CAM to examine which image regions contribute most to their predictions. The work is organised in three notebooks (exploratory data analysis, model development and model explainability) that together form one study.

PCam consists of small patches cut from microscope scans of lymph node tissue. It is derived from Camelyon16, a challenge on the detection of lymph node metastases in breast cancer patients. Each patch is labelled Tumor or Non-tumor.

> **Scope.** The results support patch-level classification on this dataset. They do not constitute a validation of a clinical diagnostic tool.

### Project overview

| | |
|---|---|
| **Problem** | Classification of lymph node histopathology patches as Tumor or Non-tumor, and examination of the image regions that contribute to the predictions |
| **Data** | PatchCamelyon (PCam), duplicate-filtered version: 220,025 labelled patches of 96 × 96 pixels |
| **Methods** | A baseline CNN, the same CNN with geometric data augmentation, an EfficientNetB0 transfer learning model, and Grad-CAM |
| **Evaluation** | ROC AUC, recall and false positives, with 95% confidence intervals obtained by resampling the test set. The validation data were used for all model choices. |
| **Main findings** | The baseline CNN achieved the highest ROC AUC of the three models. Grad-CAM suggested that the models draw on the whole patch and not only on the central region that defines the label. |
| **Technical scope** | Data quality assessment, deep learning, statistical evaluation, model explainability and reproducible notebooks. Tools: Python, TensorFlow/Keras, scikit-learn, pandas, OpenCV, Matplotlib and Google Colab. |

<!-- IMAGE-PLACEHOLDER 1: overview figure (for example a simple diagram of the three notebooks, or one panel with the ROC curves and one with the Grad-CAM comparison).
Replace this comment with:
<p align="center"><img src="results/figures/fig1_overview.png" alt="Overview of the study" width="90%"></p>
<p align="center"><em>Figure 1. Overview of the study.</em></p>
-->

---

### Main findings

- **Dataset.** The dataset contains 220,025 labelled patches (59.5% Non-tumor and 40.5% Tumor), and no exact duplicates were found. Each label refers only to the central 32 × 32 pixel region of a patch.
- **Classification performance.** The baseline CNN achieved the highest ROC AUC (0.984) of the three models on the test set. Geometric data augmentation (0.964) and EfficientNetB0 transfer learning (0.979) did not improve on it.
- **False positives and computational cost.** At a decision threshold selected to identify about 95% of the Tumor patches, the baseline CNN produced the fewest false positives (1,426, compared with 2,221 for EfficientNetB0 and 3,875 for the augmented CNN). The training time per epoch was similar for the three models, although EfficientNetB0 has about 40 times as many parameters.
- **Model explainability.** Grad-CAM suggested that the models draw on the whole patch rather than on the central region alone. The three models predicted the same class for all 20 patches that were examined and therefore made the same errors.

#### Key terms

| Term | Definition |
|---|---|
| Patch | A small image (96 × 96 pixels) cut from a scan of tissue |
| Tumor / Non-tumor | The label of a patch. A patch is labelled Tumor if at least one tumor pixel lies in its central 32 × 32 pixel region |
| TP, TN, FP, FN | True positives and true negatives are correct predictions. A false positive is a Non-tumor patch predicted as Tumor, and a false negative is a Tumor patch predicted as Non-tumor |
| ROC AUC | The area under the ROC curve, which describes how well a model ranks Tumor patches above Non-tumor patches. A value of 1.0 is perfect and 0.5 corresponds to random ranking |
| Recall | The proportion of Tumor patches that are correctly identified |
| Decision threshold | The predicted probability above which a patch is classified as Tumor. The conventional value is 0.5. In addition, a threshold was selected on the validation data so that about 95% of the Tumor patches were identified |
| Grad-CAM | Gradient-weighted Class Activation Mapping, a method that produces a heatmap of the image regions that contributed most to a prediction |

---

### Research questions

- **RQ1:** What are the characteristics of the PCam dataset, and what implications do they have for model development?
- **RQ2:** What classification performance can a custom CNN achieve, and do geometric data augmentation or transfer learning improve it?
- **RQ3:** How do the three approaches compare in performance and computational cost under the same conditions?
- **RQ4:** Which image regions contribute most to the predictions, and do they differ between correct and incorrect predictions and between models?

<sub>Each notebook numbers its own questions. Notebook 2 (RQ1 to RQ3) corresponds to RQ2 here, and its RQ4 to RQ3 here. Notebook 3 (RQ1 to RQ3) corresponds to RQ4 here.</sub>

### Notebooks

| Notebook | Content | Main output | Answers | Links |
|---|---|---|---|---|
| [`01_exploratory_data_analysis`](notebooks/01_exploratory_data_analysis.ipynb) | Characterizes the dataset, the labels, the class balance and the limitations of the data | Understanding of the data | RQ1 | [![Open Notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/REPO-NAME/blob/main/notebooks/01_exploratory_data_analysis.ipynb) |
| [`02_model_development`](notebooks/02_model_development.ipynb) | Trains and compares the three models | Trained weights and test predictions | RQ2, RQ3 | [![Open Notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/REPO-NAME/blob/main/notebooks/02_model_development.ipynb) |
| [`03_model_explainability`](notebooks/03_model_explainability.ipynb) | Applies Grad-CAM to the trained models on selected test patches | Heatmaps and their comparison | RQ4 | [![Open Notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/REPO-NAME/blob/main/notebooks/03_model_explainability.ipynb) |

The notebooks are intended to be read in this order. Notebook 3 uses the trained weights and test predictions of Notebook 2 and does not retrain the models.

---

### Dataset

The study uses the duplicate-filtered version of the [PatchCamelyon (PCam) dataset](https://github.com/basveeling/pcam) (Veeling et al., 2018), which is based on lymph node sections from the Camelyon16 challenge (Bejnordi et al., 2017). This version retains the original image size and classification task and excludes the duplicate images of the original release. All three notebooks use the same copy: [dataset archive on Google Drive](https://drive.google.com/file/d/12hAmCswQ_cpOxdP4-10YtNG9JXmkcupv/view?usp=sharing).

| | |
|---|---|
| Tissue | Lymph node sections, H&E stained |
| Image size | 96 × 96 pixels, RGB |
| Labelled patches used | 220,025 (57,458 unlabelled test patches are not used) |
| Tumor | At least one tumor pixel in the central 32 × 32 pixel region |
| Non-tumor | No tumor pixel in the central 32 × 32 pixel region |

**Label definition.** The label depends only on the central 32 × 32 pixel region. Tumor tissue in the outer part of a patch does not change the label, whereas the models receive the whole patch. This property is important for the interpretation of the Grad-CAM results.

<!-- IMAGE-PLACEHOLDER 2: dataset overview (for example example Tumor and Non-tumor patches with the central 32 x 32 region drawn on them and labelled "1/9 of the area", plus the class distribution).
Replace this comment with:
<p align="center"><img src="results/figures/fig2_dataset_overview.png" alt="Example patches with the central region" width="80%"></p>
<p align="center"><em>Figure 2. Example patches. The dashed square is the central region that defines the label. It covers one ninth of the patch.</em></p>
-->

---

### Methods

| Model | Description |
|---|---|
| **Baseline CNN** | A small CNN with three convolutional blocks (about 0.1 million parameters), trained from scratch |
| **Augmented CNN** | The same CNN, trained with randomly flipped and rotated images |
| **EfficientNetB0** | A larger network (about 4 million parameters) initialised with weights pretrained on ImageNet (Tan & Le, 2019) and then fine-tuned on the data |

All models were trained and evaluated under the same conditions: the same data split (70% training, 15% validation and 15% test), the same training budget (20 epochs) and the same settings. The validation data were used to select the model weights and the decision threshold, and the test data were used only for the final evaluation. Differences between models are reported with 95% confidence intervals obtained by resampling the test set.

Grad-CAM was used to examine which image regions contributed most to the model predictions. The heatmaps were also summarised by the proportion of the highlighted area that fell within the central 32 × 32 pixel region used to assign the labels. This proportion is called the *center share* in Notebook 3 and is explained in the Results section.

<details>
<summary><strong>Technical details</strong></summary>

**Data split.** The 220,025 labelled patches were divided at random and stratified by label (random seed 42): 154,017 for training, 33,004 for validation and 33,004 for testing (13,367 Tumor and 19,637 Non-tumor patches in the test set).

**Training.**

| Condition | Configuration |
|---|---|
| Models | Baseline CNN (101,569 parameters), Augmented CNN (101,569), EfficientNetB0 (4,050,852) |
| Augmentation | Random flips and rotation up to ±90° (Augmented CNN only) |
| EfficientNetB0 | Stage 1: 5 epochs with a frozen backbone. Stage 2: 15 epochs with the last 30 layers unfrozen |
| Loss and optimizer | Binary cross-entropy, Adam (Kingma & Ba, 2015), batch size 128 |
| Model selection | Weights of the epoch with the highest validation ROC AUC. No early stopping |

**Decision threshold.** The highest threshold that identified at least 95% of the Tumor patches in the validation data was selected and then applied to the test data. The 95% target is an example and not a clinical requirement.

**Confidence intervals.** 95% percentile intervals from 1,000 resamples of the test set, using the same resamples for all models (Efron & Tibshirani, 1993).

**Grad-CAM.**
- Grad-CAM (Selvaraju et al., 2017) was applied to the trained weights without retraining. The implementation was verified by checking that it reproduces the predicted probabilities of each model.
- Twenty test patches were examined: five each of TP, TN, FP and FN, as classified by the baseline CNN at a threshold of 0.5. Within each group, the patches were ranked by the confidence of the baseline CNN, patches that cannot be interpreted (mostly empty, blurred, debris, almost no nuclei) were removed by a numerical filter, and the first five that passed were selected. Two patches were excluded manually, and all exclusions are recorded in a selection log.
- The two CNNs produce heatmaps of 24 × 24 cells, and EfficientNetB0 produces a coarser heatmap of 6 × 6 cells.

</details>

---

### Results

#### Dataset characteristics (RQ1)

- All 220,025 labelled patches and 57,458 unlabelled test patches could be read, and no exact duplicates were found within or between the two sets.
- The labelled data contain 130,908 Non-tumor patches (59.5%) and 89,117 Tumor patches (40.5%). A model that always predicted Non-tumor would be correct for 59.5% of the patches.
- Colour alone separated the classes only weakly. Non-tumor patches were more variable and included a group of very bright images.

#### Classification performance and computational cost (RQ2 and RQ3)

| Model | ROC AUC (95% CI) | Recall | False positives | Parameters | Median time per epoch |
|---|---|---:|---:|---:|---:|
| Baseline CNN | **0.9843** (0.9831 to 0.9854) | 95.1% | **1,426** | 101,569 | 55.9 s |
| Augmented CNN | 0.9638 (0.9618 to 0.9656) | 94.9% | 3,875 | 101,569 | 54.9 s |
| EfficientNetB0 | 0.9789 (0.9776 to 0.9802) | 95.1% | 2,221 | 4,050,852 | 53.5 s |

*Test set results. Recall and false positives were obtained at the decision threshold selected on the validation data. The three models identified about the same proportion of Tumor patches, so they differ mainly in the number of false positives. Time per epoch was measured on a Tesla T4 GPU.*

In a paired comparison on the same test patches, the ROC AUC of the augmented CNN was 0.0205 lower than that of the baseline CNN (95% CI 0.0192 to 0.0219), and that of EfficientNetB0 was 0.0053 lower (95% CI 0.0041 to 0.0066).

<!-- IMAGE-PLACEHOLDER 3: ROC curves of the three models on the test set.
Replace this comment with:
<p align="center"><img src="results/figures/fig3_roc_curves.png" alt="ROC curves of the three models" width="65%"></p>
<p align="center"><em>Figure 3. ROC curves of the three models on the test set.</em></p>
-->

<details>
<summary><strong>Full results</strong></summary>

| Model | Average precision | Recall | Specificity | Precision | F1-score | Decision threshold |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 0.9789 | 0.9514 | 0.9274 | 0.8992 | 0.9245 | 0.316 |
| Augmented CNN | 0.9551 | 0.9494 | 0.8027 | 0.7661 | 0.8480 | 0.079 |
| EfficientNetB0 | 0.9733 | 0.9511 | 0.8869 | 0.8513 | 0.8984 | 0.231 |

Each experiment had a stated hypothesis. A difference between two models was considered present when its 95% interval did not include zero.

| Experiment | Hypothesis | Outcome |
|---|---|---|
| Baseline CNN | A small CNN trained from scratch separates the classes well (lower limit of the ROC AUC interval above 0.90) | Supported (0.9831) |
| Augmented CNN | Geometric augmentation changes the ROC AUC | Supported, with a lower ROC AUC |
| EfficientNetB0 | Pretrained features are useful (validation ROC AUC above 0.90 after Stage 1), and the final ROC AUC differs from that of the baseline CNN | Both supported, with a small difference |

</details>

#### Model explainability with Grad-CAM (RQ4)

Grad-CAM was used to examine which image regions contributed most to the model predictions. It was applied to the 20 patches described in the Methods section. We also measured how much of the highlighted area fell within the central 32 × 32 pixel region used to assign the labels (the *center share*). This region covers one ninth of a patch. If the highlighted area were spread evenly over the patch, a proportion of 1/9 = 0.111 would fall within it. A center share close to 0.11 therefore indicates no preference for the central region, and a clearly higher value indicates that the model draws more on the central region.

| Model | TP | TN | FP | FN | All 20 patches |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.109 | 0.119 | 0.135 | 0.101 | 0.116 |
| Augmented CNN | 0.114 | 0.095 | 0.127 | 0.114 | 0.113 |
| EfficientNetB0 | 0.082 | 0.130 | 0.058 | 0.111 | 0.095 |

*Mean center share per group. A value of 0.111 corresponds to an even spread.*

All values were close to 0.11, which indicates that the highlighted areas were spread over the whole patch. Individual patches differed. In one false positive patch (07c5952d), the three models highlighted two rounded structures outside the central region (center share 0.04 to 0.07), and in another (3b951023), both CNNs highlighted one large area inside it (0.26 and 0.28).

**Patterns by group.**

| Group (5 patches each) | Baseline CNN and Augmented CNN | EfficientNetB0 |
|---|---|---|
| **TP** | Several separate areas on nuclei or small groups of nuclei, spread over the patch | Coarse and weak, broad areas |
| **TN** | Weak and sparse | Weak and broad |
| **FP** | Small and intense areas, at different locations in different patches | Weaker, mostly outside the central region |
| **FN** | Weak and diffuse; the patches resembled the TN patches | The weakest |

**Comparison between models.** The two CNNs highlighted similar locations (correlation of the center share across the 20 patches: 0.77), and the augmented CNN was more concentrated in the TP patches. EfficientNetB0 produced coarser, broader and weaker heatmaps, partly because its heatmap has fewer cells. All three models predicted the same class for all 20 patches and therefore made the same errors.

<!-- IMAGE-PLACEHOLDER 4: Grad-CAM comparison of the three models (one or two TP, TN, FP and FN patches: original image and the three heatmaps, dashed square = central 32 x 32 region).
Replace this comment with:
<p align="center"><img src="results/figures/fig4_gradcam_comparison.png" alt="Grad-CAM comparison of the three models" width="95%"></p>
<p align="center"><em>Figure 4. Grad-CAM heatmaps of the three models. Warmer colours indicate a stronger contribution to the prediction. The dashed square is the central region that defines the label. Colours can be compared within a model but not between models.</em></p>
-->

<!-- IMAGE-PLACEHOLDER 5 (optional): center share by group and model as a bar chart, with a horizontal line at 0.111 (even spread).
Replace this comment with:
<p align="center"><img src="results/figures/fig5_center_share.png" alt="Center share by group and model" width="65%"></p>
<p align="center"><em>Figure 5. Proportion of the highlighted area inside the central region. The line marks an even spread (0.111).</em></p>
-->

<details>
<summary><strong>Two additional measures used in Notebook 3</strong></summary>

- **Active area:** the proportion of the patch in which the highlight exceeds half of the strongest highlight of the same patch. A small value indicates a few concentrated areas.
- **Peak strength:** the strongest highlight of a patch, relative to the colour scale of the model (values above 1 are possible).

| Group | Active area (Baseline / Augmented / EfficientNetB0) | Peak strength (Baseline / Augmented / EfficientNetB0) |
|---|---|---|
| TP | 0.198 / 0.066 / 0.140 | 1.19 / 1.41 / 0.88 |
| TN | 0.078 / 0.082 / 0.263 | 0.88 / 0.69 / 0.80 |
| FP | 0.038 / 0.017 / 0.051 | 2.03 / 2.75 / 0.86 |
| FN | 0.025 / 0.049 / 0.251 | 0.77 / 0.71 / 0.52 |

In the two CNNs, patches predicted as Tumor (TP and FP) had a higher peak strength than patches predicted as Non-tumor (TN and FN). This pattern was not clear in EfficientNetB0. Its large active areas for TN and FN arise from weak and flat heatmaps and do not indicate strong evidence.

</details>

---

### Discussion

The following statements are interpretations. Where a cause is mentioned, it was not tested.

- **Performance of the baseline CNN.** A small CNN was sufficient for this dataset. The label may depend on local texture and cell structure, which a small network can learn. The performance estimates may be optimistic, as described in the first limitation.
- **Effect of data augmentation.** Augmentation lowered the performance, and the cause could not be determined, because flips and rotations were applied together. Possible explanations are rotations by arbitrary angles (Veeling et al., 2018, built symmetry to 90° rotations and reflections into their network), slower learning, and limited benefit when the test data come from the same source as the training data (Tellez et al., 2019). At the conventional threshold of 0.5, the augmented CNN also identified fewer Tumor patches than the baseline CNN (80% compared with 92%).
- **Effect of transfer learning.** Transfer learning led to faster initial convergence but not to a better final result. After the first epoch, the validation ROC AUC was about 0.92, compared with 0.89 for the baseline CNN and 0.84 for the augmented CNN. This is consistent with Raghu et al. (2019), who found that ImageNet pretraining mainly accelerates training in medical imaging. Possible limiting factors are the small image size (96 × 96 pixels), the difference between natural photographs and stained tissue, and the limited fine-tuning.
- **Use of the whole patch.** The results suggest that the models draw on the appearance of the whole patch, including tissue outside the central region. This is plausible because the models receive the whole patch and are not informed that only the central region defines the label. Predictions may therefore be influenced by tissue that does not determine the label, and the highlighted regions should not be interpreted as the locations of tumor cells.
- **Errors.** In some false positive patches, the highlighted areas lay mostly outside the central region, so the models may have responded to tissue that does not determine the label. In another, they lay inside it. The false negative patches showed weak evidence and resembled the Non-tumor patches. The three models made the same errors, which may indicate that these patches are difficult to classify or that their labels are uncertain. This finding should not be generalised, because the 20 patches include the most confident errors of the baseline CNN.

---

### Limitations

- **Possible overlap between training and test data.** The dataset does not provide slide or patient identifiers. Patches from the same slide may therefore appear in both the training and the test partitions. The performance estimates may be optimistic, the confidence intervals are probably too narrow, and the ranking of the models could change.
- **Single training run.** Each model was trained once, so differences between models cannot be separated from random variation between runs. This applies in particular to the small difference between EfficientNetB0 and the baseline CNN.
- **Fixed settings.** The comparison applies to 20 epochs and 96 × 96 pixel images. Flips and rotations were evaluated only together, and no colour or stain augmentation was used.
- **Probabilities and thresholds.** The predicted probabilities were not calibrated. Thresholds therefore cannot be compared between models, and the 95% recall target is only an example.
- **Data checks.** Only exact duplicates were checked. Near-duplicates and overlapping patches were not assessed.
- **Grad-CAM.** Grad-CAM shows where the output of a model is sensitive to the image, not the biological reason for a prediction. Only 20 selected patches were examined, no tumor annotations or pathologist review were available, and the measures were not tested statistically.
- **Scope.** The study used one dataset at patch level. It did not include external validation, whole slides or a clinical evaluation.

---

### Future work

1. **Evaluation on independent slides.** Split the data so that all patches of a slide belong to the same partition, and evaluate on an independent dataset.
2. **Verification of the Grad-CAM results.** Compare the heatmaps with tumor annotations (for example from the original Camelyon16 slides), obtain a pathologist review, use a larger random sample of patches, and compare with other explanation methods.
3. **Effects of augmentation and model choice.** Evaluate flips, 90° rotations and free rotations separately, add colour augmentation, repeat the training with several random seeds, and examine whether the heatmaps remain stable when a patch is rotated or flipped (histopathology patches have no preferred orientation; Veeling et al., 2018).

---

### Reproducibility

1. **Environment.** Google Colab with TensorFlow/Keras (Notebook 2 used a Tesla T4 GPU). Package versions are listed in `requirements.txt`. Notebook 3 requires an internet connection, because the EfficientNetB0 structure is rebuilt with ImageNet weights that the trained weights then replace.
2. **Data.** The notebooks download the dataset archive (about 6.8 GB) from the [Google Drive copy](https://drive.google.com/file/d/12hAmCswQ_cpOxdP4-10YtNG9JXmkcupv/view?usp=sharing). The dataset is not part of this repository, and its own terms of use apply. Documentation of the original benchmark is available at [github.com/basveeling/pcam](https://github.com/basveeling/pcam).
3. **Order.** Run Notebook 1, then 2, then 3. Notebook 3 requires the trained weights and test predictions of Notebook 2 (download links in `models/README.md`).
4. **Randomness.** The random seed is 42. Training times depend on the hardware.

### Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_model_development.ipynb
│   └── 03_model_explainability.ipynb
├── results/
│   ├── figures/        # figures used in this README
│   └── tables/         # metrics, confidence intervals, Grad-CAM measures
├── models/             # download links for the trained weights (models/README.md)
└── data/               # dataset download instructions only (data/README.md)
```


### References

- Bejnordi, B. E., Veta, M., van Diest, P. J., et al. (2017). Diagnostic assessment of deep learning algorithms for detection of lymph node metastases in women with breast cancer. *JAMA*, 318(22), 2199–2210.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
- Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019). Transfusion: Understanding transfer learning for medical imaging. *NeurIPS*, 32.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 618–626.
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 6105–6114.
- Tellez, D., Litjens, G., Bándi, P., et al. (2019). Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology. *Medical Image Analysis*, 58, 101544.
- Veeling, B. S., Linmans, J., Winkens, J., Cohen, T., & Welling, M. (2018). Rotation equivariant CNNs for digital pathology. *MICCAI*, 210–218.

### License





---

### Notebook overview in this project
| Notebook | Purpose | Output |
|---|---|---|
| 1. EDA | Describe data structure, quality, labels, and colour | Data checks and decisions for model development |
| 2. Model Development | Train and evaluate the classifier | Trained model |
| 3. Explainability | Show which image regions influence predictions | Interpretation of model behaviour |



