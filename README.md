# Deep Learning for Tumor Detection in Lymph Node Histopathology Patches: Model Comparison and Grad-CAM Analysis


![banner](https://github.com/harishmuh/histopathological_cancer_detection_PCam/blob/main/figures/Banner.png?raw=true)

This project examines deep learning approaches for classifying small histopathology image patches from lymph node tissue as **Tumor** or **Non-tumor**. Using a duplicate-filtered version of the PatchCamelyon (PCam) dataset, the study compares three approaches: a baseline convolutional neural network (CNN), the same CNN with geometric data augmentation, and an EfficientNetB0 transfer learning model. Grad-CAM is then used to examine which image regions contribute to the models' predictions.

The work is organised into three connected notebooks covering dataset exploration, model development, and model explainability.

> **Scope:** This project evaluates patch-level image classification on one dataset. It does not perform whole-slide analysis and does not validate a clinical diagnostic tool.

### Project overview

| | |
|---|---|
| **Research problem** | Classifying lymph node histopathology patches as Tumor or Non-tumor and examining the image regions that contribute to model predictions |
| **Dataset** | PatchCamelyon (PCam), duplicate-filtered version; 220,025 labelled patches, each 96 × 96 pixels |
| **Models** | Baseline CNN, CNN with geometric data augmentation, and EfficientNetB0 with ImageNet-pretrained weights |
| **Explainability** | Grad-CAM analysis of 20 selected test patches |
| **Evaluation** | ROC-AUC with 95% bootstrap confidence intervals, recall, specificity, false positives, model parameters, training time, and inference time |
| **Main result** | The Baseline CNN achieved the highest test ROC-AUC (0.9843) among the three evaluated models. At a validation-selected threshold targeting approximately 95% recall, it also produced the fewest false positives. |
| **Tools** | Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, OpenCV, Matplotlib, and Google Colab |

<!-- IMAGE-PLACEHOLDER 1 (optional): overview figure, for example a simple diagram of the three notebooks, or one panel with the ROC curves and one with the Grad-CAM comparison.
Replace this comment with:
<p align="center"><img src="results/figures/fig1_overview.png" alt="Overview of the study" width="90%"></p>
<p align="center"><em>Figure 1. Overview of the study.</em></p>
-->

### Main findings

- **Dataset characteristics.** The labelled dataset contains 220,025 patches: 130,908 Non-tumor (59.5%) and 89,117 Tumor (40.5%). No exact pixel-level duplicates were found within the labelled set, within the official unlabelled set, or between them. The label is determined only by the central 32 × 32 pixel region of each patch.
- **Classification performance.** The Baseline CNN achieved the highest test ROC-AUC (0.9843), followed by EfficientNetB0 (0.9789) and the Augmented CNN (0.9638).
- **False positives at a similar recall.** At thresholds selected using validation data to target approximately 95% recall, the Baseline CNN produced 1,426 false positives, compared with 2,221 for EfficientNetB0 and 3,875 for the Augmented CNN.
- **Computational requirements.** The Baseline and Augmented CNNs each have 101,569 parameters, while EfficientNetB0 has 4,050,852. Median training time per epoch was similar across the three models. Measured inference time was 0.156 ms per image for the Baseline CNN, 0.311 ms for the Augmented CNN, and 0.261 ms for EfficientNetB0. These inference measurements were taken once and should be treated as indicative.
- **Grad-CAM analysis.** Across the 20 selected patches, the mean share of positive Grad-CAM evidence within the central label-defining region was close to the area-based reference of 0.111 for all three models. Individual patches showed different spatial patterns. This small, selected sample does not establish how the models behave across the full test set.

### Key terms

| Term | Meaning in this project |
|---|---|
| **Patch** | A 96 × 96 pixel image taken from a histopathology scan of lymph node tissue |
| **Tumor / Non-tumor** | The patch label. A patch is labelled Tumor if at least one tumor pixel is present in its central 32 × 32 pixel region; otherwise, it is labelled Non-tumor. |
| **TP, TN, FP, FN** | True positive, true negative, false positive, and false negative predictions. A false positive is a Non-tumor patch predicted as Tumor; a false negative is a Tumor patch predicted as Non-tumor. |
| **ROC-AUC** | A measure of how well a model ranks Tumor patches above Non-tumor patches across classification thresholds. A value of 1.0 indicates perfect ranking; 0.5 indicates chance-level ranking. |
| **Recall** | The proportion of actual Tumor patches correctly classified as Tumor. |
| **Specificity** | The proportion of actual Non-tumor patches correctly classified as Non-tumor. |
| **Decision threshold** | The predicted probability above which a patch is classified as Tumor. The reference threshold is 0.5. A second threshold was selected for each model using validation data to target at least 95% recall. |
| **Grad-CAM** | Gradient-weighted Class Activation Mapping, a method that produces a heatmap showing image regions associated with a model's prediction. |

### Research questions

- **RQ1:** What are the characteristics of the PCam dataset, and what implications do they have for model development and evaluation?
- **RQ2:** How well does a custom CNN classify Tumor and Non-tumor patches, and how do geometric data augmentation and EfficientNetB0 transfer learning compare with it?
- **RQ3:** How do the three models compare in classification performance and computational requirements under the same conditions?
- **RQ4:** Which image regions contribute to the predictions, and how do the Grad-CAM patterns vary across prediction outcomes and models?

The research questions above bring together the questions addressed in the three notebooks. Each notebook numbers its own, more detailed questions: Notebook 2 (RQ1 to RQ4) corresponds to RQ2 and RQ3 here, and Notebook 3 (RQ1 to RQ3) corresponds to RQ4 here.

### Notebooks

| Notebook | Main content | Output | Research question |
|---|---|---|---|
| [`01_exploratory_data_analysis.ipynb`](https://colab.research.google.com/drive/1OBdHzRYHUnBSCYgP6_vZC9hh8NsRRH7l?usp=sharing) | Examines dataset structure, image quality, labels, class balance, image characteristics, and exact duplicates | Dataset summary and visualisations | RQ1 |
| [`02_model_development.ipynb`](https://colab.research.google.com/drive/1Bx0hhaj7sm0DtdRw46hPiDdYOuZaLgMF?usp=sharing) | Trains and compares the Baseline CNN, Augmented CNN, and EfficientNetB0 | Trained model weights, predictions, performance metrics, and computational measurements | RQ2, RQ3 |
| [`03_model_explainability.ipynb`](https://colab.research.google.com/drive/1zKpHzPHPHaJIIjUyOTVAbgG6Dg6tCvww?usp=sharing) | Applies Grad-CAM to the trained models using selected test patches | Heatmaps and descriptive comparisons of image-region evidence | RQ4 |

Read the notebooks in this order. Notebook 3 uses the trained model weights and test predictions produced in Notebook 2; it does not train the models again.

---

### Dataset

The study uses a duplicate-filtered version of the [PatchCamelyon (PCam) dataset](https://github.com/basveeling/pcam) (Veeling et al., 2018). PCam is derived from lymph node histopathology images in the [CAMELYON16 challenge](https://doi.org/10.1001/jama.2017.14585) (Ehteshami Bejnordi et al., 2017). The dataset archive used in this project is available [here](https://drive.google.com/file/d/12hAmCswQ_cpOxdP4-10YtNG9JXmkcupv/view?usp=sharing).

| Characteristic | Description |
|---|---|
| Tissue | H&E-stained lymph node sections |
| Image format | RGB images |
| Image dimensions | 96 × 96 pixels |
| Labelled patches used | 220,025 |
| Official unlabelled images | 57,458; not used for model training or performance evaluation because labels are unavailable |
| Tumor label | At least one tumor pixel is present in the central 32 × 32 pixel region |
| Non-tumor label | No tumor pixel is present in the central 32 × 32 pixel region |

**How the labels work.** The label depends only on the central 32 × 32 pixel region, which covers one ninth of the patch. Tumor tissue outside this region does not change the label, although the models receive the entire 96 × 96 image as input. This distinction is important when interpreting the Grad-CAM heatmaps.

Compared with the original PCam release (327,680 patches, balanced classes, and splits that do not share slides; official PCam repository), the version used here contains 220,025 labelled patches with unequal class proportions and no slide identifiers. The results are therefore not directly comparable with published PCam benchmark results.

The exploratory data analysis also checked exact pixel-level duplicates using image content. No exact duplicates were found within the labelled images, within the official unlabelled images, or between these two groups. This check does not assess near-duplicates or overlapping patches.

<!-- IMAGE-PLACEHOLDER 2: example Tumor and Non-tumor patches, the central 32 × 32 label region, and the class distribution.
Replace this comment with:
<p align="center"><img src="https://github.com/harishmuh/histopathological_cancer_detection_PCam/blob/main/figures/sample_images.png?raw=true" alt="Example patches and class distribution" width="80%"></p>
<p align="center"><em>Figure 2. Example patches. The dashed square is the central region that defines the label. It covers one ninth of the patch.</em></p>
-->

![Representative PCam histopathology patches](figures/sample_images.png)

---

### Methods

#### Models

| Model | Description |
|---|---|
| **Baseline CNN** | A custom CNN with three convolutional blocks, trained from scratch. It has 101,569 parameters. |
| **Augmented CNN** | The same CNN trained with random flips and rotations of up to ±90°. It has 101,569 parameters. |
| **EfficientNetB0** | A CNN (Tan & Le, 2019) initialised with ImageNet-pretrained weights and then fine-tuned on the PCam images. It has 4,050,852 parameters. |

#### Training and evaluation

All three models used the same image partitions and a fixed training budget of 20 epochs. Model weights were selected using validation ROC-AUC. The test set was used only for final performance evaluation.

The 220,025 labelled patches were divided into:

| Data group | Number of patches | Proportion |
|---|---:|---:|
| Training | 154,017 | 70% |
| Validation | 33,004 | 15% |
| Test | 33,004 | 15% |

The split was random and stratified by class, using random seed 42. The test set contains 13,367 Tumor patches and 19,637 Non-tumor patches.

> **Data-splitting consideration:** The dataset archive used in this project does not provide patient or tissue-slide identifiers. The split was therefore performed at image level while maintaining similar class proportions. Patches originating from the same slide may consequently appear in more than one data group. The reported performance should be interpreted with this limitation in mind, particularly when considering performance on previously unseen slides.

#### Model training details

<details>
<summary><strong>Technical training configuration</strong></summary>

| Setting | Configuration |
|---|---|
| Input | 96 × 96 RGB images |
| Training budget | 20 epochs per model |
| Batch size | 128 |
| Loss | Binary cross-entropy |
| Optimiser | Adam (Kingma & Ba, 2015) |
| Learning-rate schedule | Cosine decay (Loshchilov & Hutter, 2017) for the Baseline and Augmented CNNs; EfficientNetB0 used a two-stage schedule |
| Model selection | Weights from the epoch with the highest validation ROC-AUC |
| Random seed | 42 |
| Early stopping | Not used |

**EfficientNetB0 training:** Stage 1 trained the classification head for five epochs while keeping the backbone frozen. Stage 2 fine-tuned the final 30 backbone layers for 15 epochs, while keeping batch-normalisation layers frozen.

**Decision threshold:** For each model, the highest threshold that achieved at least 95% recall on the validation set was selected and then applied to the test set. The 95% target is an illustrative operating point for comparing the models, not a clinical requirement. The predicted probabilities were not calibrated, so threshold values should not be compared directly between models.

**Confidence intervals:** 95% percentile bootstrap confidence intervals (Efron & Tibshirani, 1993) were calculated from 1,000 resamples of the test set. The same resamples were used for all models to support paired comparisons. The intervals are based on image-level resampling and do not account for possible clustering of patches by tissue slide.

</details>

#### Grad-CAM analysis

Grad-CAM (Selvaraju et al., 2017) was applied to the trained models without retraining. The implementation was checked by confirming that the model probabilities reproduced through the Grad-CAM pipeline matched the saved model predictions.

Twenty test patches were examined: five true positives (TP), five true negatives (TN), five false positives (FP), and five false negatives (FN). These categories were assigned using the Baseline CNN at the reference threshold of 0.5. Within each category, patches were ranked by the Baseline CNN confidence score and screened using image-quality criteria. Two patches were also excluded manually, with the exclusions recorded in a selection log. The same 20 patches were used for all three models.

The two custom CNNs produced 24 × 24 Grad-CAM heatmaps, while EfficientNetB0 produced 6 × 6 heatmaps. The different resolutions limit direct comparisons of spatial detail across architectures.

The analysis summarised three descriptive measures:

- **Central-region evidence share:** the proportion of positive Grad-CAM evidence located within the central 32 × 32 pixel region. If positive evidence were evenly distributed across the patch, the expected share would be 0.111.
- **Active area:** the proportion of image pixels with evidence greater than 50% of that image's maximum evidence. This describes how concentrated or spread the heatmap appears, independently of its overall strength.
- **Peak strength:** the maximum evidence value relative to the colour scale used for that model.

These measures describe the 20 selected patches only. Because the heatmaps have different resolutions and use model-specific colour scales, their values should not be treated as directly comparable measures of explanation quality across architectures.

<details>
<summary><strong>Image-quality screening criteria</strong></summary>

The criteria were set before any heatmap was generated and were applied in the same way to all four categories.

| Criterion | Purpose | Threshold |
|---|---|---|
| Tissue fraction | Excludes empty background | ≥ 0.70 (whole patch), ≥ 0.80 (central region) |
| Black pixel fraction | Excludes black padding | ≤ 0.05 |
| Median gray level of tissue | Excludes images that are too dark or too pale | 90 to 200 |
| Gray-level standard deviation | Excludes flat images | ≥ 18 |
| Nuclear fraction | Excludes images without visible nuclei | ≥ 0.10 |
| H&E colour fraction (blue > green) | Excludes brown or yellow debris and pigment | ≥ 0.85 |
| Sharpness (variance of the Laplacian) | Excludes blurred images | ≥ 3,479.8 |

The categories contained 12,287 (TP), 18,804 (TN), 833 (FP), and 1,080 (FN) test patches before screening.

</details>


---

### Results

#### Dataset characteristics (RQ1)

- All 220,025 labelled patches and 57,458 official unlabelled images were read successfully.
- No exact pixel-level duplicates were found within or between the labelled and official unlabelled groups.
- The labelled dataset contains 130,908 Non-tumor patches (59.5%) and 89,117 Tumor patches (40.5%). A classifier that always predicted Non-tumor would therefore achieve 59.5% accuracy.
- The two classes showed overlapping colour distributions. Non-tumor patches were more variable and included a group of very bright images. Individual colour measurements alone provided weak separation between the classes.

#### Classification performance and computational requirements (RQ2 and RQ3)

| Model | Test ROC-AUC (95% CI) | Recall | Specificity | False positives | Parameters | Median time per epoch | Inference time per image |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline CNN** | **0.9843** (0.9831–0.9854) | 95.1% | **92.7%** | **1,426** | 101,569 | 55.9 s | 0.156 ms |
| Augmented CNN | 0.9638 (0.9618–0.9656) | 94.9% | 80.3% | 3,875 | 101,569 | 54.9 s | 0.311 ms |
| EfficientNetB0 | 0.9789 (0.9776–0.9802) | 95.1% | 88.7% | 2,221 | 4,050,852 | 53.5 s | 0.261 ms |

*ROC-AUC confidence intervals are 95% bootstrap intervals. Recall, specificity, and false-positive counts use the decision threshold selected on validation data to target at least 95% recall. Training time was measured on a Tesla T4 GPU. Inference time is a single measurement and is reported as indicative only.*

In paired comparisons using the same test patches, the Augmented CNN's ROC-AUC was 0.0205 lower than the Baseline CNN's (95% CI for the difference: 0.0192–0.0219). EfficientNetB0's ROC-AUC was 0.0053 lower than the Baseline CNN's (95% CI for the difference: 0.0041–0.0066). These comparisons describe the evaluated training runs and this particular image-level split.

<!-- IMAGE-PLACEHOLDER 3: ROC curves of the three models on the test set (from the model development notebook).
Replace this comment with:
<p align="center"><img src="results/figures/fig3_roc_curves.png" alt="ROC curves of the three models" width="65%"></p>
<p align="center"><em>Figure 3. ROC curves of the three models on the test set.</em></p>
-->

![ROC curves comparing the three models](figures/roc_curves.png)

<details>
<summary><strong>Additional classification metrics</strong></summary>

| Model | Average precision | Precision | F1-score | Decision threshold |
|---|---:|---:|---:|---:|
| Baseline CNN | 0.9789 | 0.8992 | 0.9245 | 0.316 |
| Augmented CNN | 0.9551 | 0.7661 | 0.8480 | 0.079 |
| EfficientNetB0 | 0.9733 | 0.8513 | 0.8984 | 0.231 |

The thresholds were selected separately for each model using validation data. Since the predicted probabilities were not calibrated, the threshold values should not be interpreted as directly comparable measures of model confidence.

</details>

#### Grad-CAM analysis (RQ4)

The central 32 × 32 pixel region covers one ninth of each 96 × 96 patch. If positive Grad-CAM evidence were evenly distributed across the image, 0.111 of the evidence would fall within this region. The table reports the mean central-region evidence share for the 20 selected patches.

| Model | TP | TN | FP | FN | All 20 patches |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.109 | 0.119 | 0.135 | 0.101 | 0.116 |
| Augmented CNN | 0.114 | 0.095 | 0.127 | 0.114 | 0.113 |
| EfficientNetB0 | 0.082 | 0.130 | 0.058 | 0.111 | 0.095 |

*Values are descriptive means from five selected patches per category. The 0.111 reference represents an even distribution of positive evidence across the patch; it is not a statistical significance threshold.*

Across these 20 selected patches, the mean central-region evidence shares were close to 0.111. This does not establish that the heatmaps were uniformly distributed or that the models generally rely on the entire patch. Individual patches showed substantial variation. For example, one false-positive patch had most of its highlighted evidence outside the central region, while another showed substantial evidence within it.

**Patterns observed in the selected patches:**

| Prediction group | Baseline CNN and Augmented CNN | EfficientNetB0 |
|---|---|---|
| **TP** | Several separate highlighted regions, often around nuclei or small groups of nuclei | Coarser and generally weaker highlighted regions |
| **TN** | Weak and sparse evidence | Weak and broader evidence |
| **FP** | Small, intense regions at varying locations across patches | Weaker evidence, often outside the central region |
| **FN** | Generally weak and diffuse evidence; some patches visually resembled TN examples | Generally weak evidence |

The two custom CNNs had a positive correlation in their central-region evidence shares across the 20 selected patches (r = 0.77). This indicates an association between the summary measurements, but it does not demonstrate that the models highlighted the same pixel locations. EfficientNetB0 produced lower-resolution heatmaps, which limits direct comparison of spatial detail. All three models predicted the same class for each of the 20 selected patches, including the same false-positive and false-negative cases.

These 20 patches were selected for qualitative analysis using the Baseline CNN's predictions and confidence scores, followed by image-quality screening. They should not be considered a random or representative sample of the full test set.


#### Grad-CAM Analysis Across Prediction Categories

Representative Grad-CAM visualizations for correctly and incorrectly classified histopathology patches, comparing the positive evidence highlighted by the three models.

| True Positive (TP) | True Negative (TN) |
|:---:|:---:|
| ![TP](figures/true_positive.png) | ![TN](figures/true_negative.png) |
| Baseline and Augmented CNN highlight several distinct regions, whereas EfficientNetB0 produces coarser and generally weaker evidence. | Both custom CNNs show weak and sparse evidence, while EfficientNetB0 produces broader but generally weak evidence. |

| False Positive (FP) | False Negative (FN) |
|:---:|:---:|
| ![FP](figures/false_positive.png) | ![FN](figures/false_negative.png) |
| The custom CNNs show multiple intense activation regions at varying locations, while EfficientNetB0 produces weaker evidence, often outside the central region. | All models generally show weak evidence, with some patches displaying patterns resembling those observed in true-negative cases. |

*Note: Each category shows one illustrative patch. Grad-CAM highlights positive evidence supporting each model's predicted class. The dashed box marks the central 32 × 32 label-defining region. Heatmap colour scales are normalized separately for each model; intensities should not be compared directly across models.*


<!-- IMAGE-PLACEHOLDER 4: Grad-CAM comparison of the three models on the same selected patches (original image and the three heatmaps; dashed square = central 32 × 32 region).
Replace this comment with:
<p align="center"><img src="results/figures/fig4_gradcam_comparison.png" alt="Grad-CAM comparison of the three models" width="95%"></p>
<p align="center"><em>Figure 4. Grad-CAM heatmaps of the three models for the same selected patches. Warmer colours indicate stronger evidence for the predicted class. The colour scale is shared within a model but not between models.</em></p>
-->

<!-- IMAGE-PLACEHOLDER 5 (optional): mean central-region evidence share by prediction group and model as a bar chart, with a horizontal line at 0.111.
Replace this comment with:
<p align="center"><img src="results/figures/fig5_central_evidence_share.png" alt="Central-region evidence share by group and model" width="65%"></p>
<p align="center"><em>Figure 5. Mean central-region evidence share. The line marks an even distribution (0.111).</em></p>
-->

<details>
<summary><strong>Additional Grad-CAM measures</strong></summary>

| Prediction group | Active area (Baseline / Augmented / EfficientNetB0) | Peak strength (Baseline / Augmented / EfficientNetB0) |
|---|---|---|
| TP | 0.198 / 0.066 / 0.140 | 1.19 / 1.41 / 0.88 |
| TN | 0.078 / 0.082 / 0.263 | 0.88 / 0.69 / 0.80 |
| FP | 0.038 / 0.017 / 0.051 | 2.03 / 2.75 / 0.86 |
| FN | 0.025 / 0.049 / 0.251 | 0.77 / 0.71 / 0.52 |

In the two custom CNNs, the selected Tumor-predicted patches (TP and FP) generally had higher peak strength than the selected Non-tumor-predicted patches (TN and FN). This pattern was not clear in EfficientNetB0. Its larger active areas in some TN and FN examples reflect broad, relatively weak heatmaps and should not be interpreted as stronger evidence.

</details>

---

### Discussion

- **Baseline CNN performance.** The Baseline CNN achieved the highest ROC-AUC among the evaluated models. This result suggests that a relatively small network can perform strongly on this particular patch-classification task. One possible explanation is that local tissue texture and cell structure provide useful information, but this explanation was not directly tested.
- **Effect of geometric augmentation.** The Augmented CNN performed below the Baseline CNN. The cause cannot be identified because flips and rotations were applied together. The experiment therefore does not show which transformation affected performance. In computational pathology, colour and stain augmentation have been reported to be particularly important for generalisation across laboratories (Tellez et al., 2019); these were not evaluated here. Further experiments should test each transformation separately.
- **Effect of transfer learning.** EfficientNetB0 achieved a higher validation ROC-AUC early in training, but this early advantage did not translate into the highest final test performance. Its lower final ROC-AUC may relate to the small input size, differences between natural images and stained tissue images, or the limited fine-tuning strategy. These explanations were not tested separately. Raghu et al. (2019) reported limited performance benefits from ImageNet pretraining in the medical imaging tasks they examined.
- **Interpretation of Grad-CAM.** The selected heatmaps show that model-associated evidence can occur both inside and outside the central region used to assign labels. This is plausible because the models receive the full patch as input. Grad-CAM does not establish that highlighted regions contain tumor cells or explain the biological basis of a prediction.
- **Classification errors.** Some selected false-positive examples showed highlighted regions outside the central label area, while others showed evidence within it. The selected false-negative examples generally showed weak or diffuse evidence. These observations describe the selected cases only and should not be generalised to all model errors.



### Limitations

- **Image-level data split.** The dataset archive used here does not provide patient or tissue-slide identifiers. Patches from the same slide may therefore appear in different data groups. This may lead to optimistic estimates of performance on previously unseen slides. The image-level bootstrap intervals also do not account for clustering by slide.
- **One training run per model.** Each model was trained once. The analysis therefore cannot separate differences between model configurations from variation across random initialisations and training runs. This is particularly relevant to the relatively small ROC-AUC difference between the Baseline CNN and EfficientNetB0.
- **Fixed training setup.** The comparison used 20 epochs and 96 × 96 pixel inputs. A longer training schedule and larger input sizes were not evaluated.
- **Combined augmentation.** Flips and rotations were applied together. The effect of each transformation cannot be isolated, and colour or stain augmentation was not tested.
- **Uncalibrated probabilities.** The predicted probabilities were not calibrated. The selected thresholds are illustrative operating points and cannot be compared directly between models.
- **Duplicate checks.** The analysis checked exact pixel-level duplicates. It did not assess near-duplicates or overlapping patches.
- **Grad-CAM sample and interpretation.** The explainability analysis examined 20 selected patches, not a random sample of the test set. No pixel-level tumor annotations or pathologist review were available to validate the highlighted regions. The reported Grad-CAM measures are descriptive and were not tested statistically.
- **Heatmap resolution.** The custom CNNs produced 24 × 24 heatmaps, while EfficientNetB0 produced 6 × 6 heatmaps. This difference limits direct comparisons of spatial detail and heatmap measurements across architectures.
- **Study scope.** The study used one dataset and evaluated patch-level classification only. It did not include external validation, whole-slide analysis, or clinical evaluation.
- **Timing measurements.** Training and inference times were measured in one session on one GPU. They are indicative and may vary with hardware and software conditions.

### Future work

1. **Slide-level evaluation:** Repeat the experiments using partitions that keep all patches from each tissue slide in the same group, and evaluate the models on independent slides.
2. **Repeated training runs:** Train each model with multiple random seeds and report the mean and variation in performance.
3. **External validation:** Evaluate the models on an independent histopathology dataset to examine performance beyond PCam.
4. **More controlled augmentation experiments:** Test flips, rotations by multiples of 90°, arbitrary-angle rotations, and colour or stain augmentation separately.
5. **Further evaluation of EfficientNetB0:** Test larger input sizes and alternative fine-tuning strategies.
6. **Grad-CAM validation:** Examine a larger random sample of patches, measure the spatial agreement between the heatmaps of different models directly (for example, by pixel-wise correlation or overlap), compare heatmaps with available tumor annotations, seek expert review, and assess additional explanation methods.
7. **Probability calibration:** Evaluate calibration methods before comparing operating thresholds or interpreting predicted probabilities.

### Conclusion

- **RQ1.** The dataset is technically consistent, with readable images of one format, matching labels, and no exact duplicates. The classes are mildly imbalanced (59.5% and 40.5%), and the label describes only the central 32 × 32 region. The classes overlap in colour but differ in brightness and variability. The absence of slide identifiers also limits slide-level data partitioning.

- **RQ2.** The Baseline CNN achieved the highest test ROC-AUC (0.9843), followed by EfficientNetB0 (0.9789) and the Augmented CNN (0.9638). Geometric augmentation did not improve the baseline model, while transfer learning with EfficientNetB0 did not produce better final classification performance.

- **RQ3.** The Baseline CNN provided the most favourable balance between classification performance and computational requirements. At the selected operating threshold, it achieved 95.1% recall and 92.7% specificity with only 101,569 parameters. EfficientNetB0 required approximately 4.05 million parameters, while the three models showed similar median training times per epoch. Inference time measurements were indicative only.

- **RQ4.** Grad-CAM revealed variation in prediction-associated regions across models and prediction outcomes. The mean central-region evidence shares were 0.116, 0.113, and 0.095 for the Baseline CNN, Augmented CNN, and EfficientNetB0, respectively. Individual patches showed evidence both inside and outside the central label region. These patterns describe the 20 selected patches and do not establish biological relevance or spatial agreement between models.

These conclusions come from model training with an image-level split. They do not show how the models perform on previously unseen slides or in clinical practice.

### Reproducibility

1. **Environment:** The notebooks were developed in Google Colab using TensorFlow/Keras. Notebook 2 used a Tesla T4 GPU. Package versions are listed in `requirements.txt`. Notebook 3 requires an internet connection, because the EfficientNetB0 structure is rebuilt with ImageNet weights, which are then replaced by the trained weights.
2. **Dataset:** The notebooks use the dataset archive linked in the Dataset section. The archive is approximately 6.8 GB. The dataset is not stored in this repository.
3. **Execution order:** Run Notebook 1, then Notebook 2, then Notebook 3. Notebook 3 requires the trained weights and saved predictions from Notebook 2.
4. **Randomness:** The main data split uses random seed 42. Training and inference times depend on the available hardware and software environment.
5. **Model files:** Download instructions for the trained model weights and saved predictions are provided in `models/README.md`, so that Notebook 3 can be reproduced without retraining.




### References

- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Ehteshami Bejnordi, B., Veta, M., van Diest, P. J., et al. (2017). Diagnostic assessment of deep learning algorithms for detection of lymph node metastases in women with breast cancer. *JAMA*, 318(22), 2199–2210. https://doi.org/10.1001/jama.2017.14585
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations*.
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *International Conference on Learning Representations*.
- Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019). Transfusion: Understanding transfer learning for medical imaging. *Advances in Neural Information Processing Systems*, 32.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision*, 618–626.
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *International Conference on Machine Learning*, 6105–6114.
- Tellez, D., Litjens, G., Bándi, P., et al. (2019). Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology. *Medical Image Analysis*, 58, 101544.
- Veeling, B. S., Linmans, J., Winkens, J., Cohen, T., & Welling, M. (2018). Rotation equivariant CNNs for digital pathology. *arXiv:1806.03962*. https://arxiv.org/abs/1806.03962

### License

The original code in this repository is released under the **MIT License**. The original PatchCamelyon (PCam) dataset is provided under **CC0**, according to the [official PCam repository](https://github.com/basveeling/pcam). The MIT License applies only to the original code of this project and does not replace the terms that apply to the PCam data or other third-party materials. The dataset is not distributed in this repository, and users should check the terms of the specific dataset copy that they download.
