# Deep Learning for Tumor Detection in Lymph Node Histopathology Patches: Model Comparison, Grad-CAM Analysis, and Evaluation on Unseen Slides


This project examines deep learning approaches for classifying small histopathology image patches from lymph node tissue as **Tumor** or **Non-tumor**. Using a duplicate-filtered version of the PatchCamelyon (PCam) dataset, the study compares three approaches: a baseline convolutional neural network (CNN), the same CNN with geometric data augmentation, and an EfficientNetB0 transfer learning model. Grad-CAM is used to examine which image regions contribute to the models' predictions. Finally, the trained models are evaluated on tissue slides that were not used during model development.

The work is organised into four connected notebooks covering dataset exploration, model development, model explainability, and evaluation on unseen slides.

> **Scope:** This project evaluates patch-level image classification on data from one source (CAMELYON16). It does not perform whole-slide analysis and does not validate a clinical diagnostic tool.

> **What is new in version 2.0:** Notebook 4 was added. It shows that the performance on unseen slides is lower than on the original test set and that the advantage of the Baseline CNN is not confirmed. The main result and the conclusions were revised accordingly. The models were not retrained, and the results of Notebooks 1 to 3 are unchanged. The previous version of this page is available under the tag [`v1.0`](https://github.com/harishmuh/histopathological_cancer_detection_PCam/tree/v1.0).

### Project overview

| | |
|---|---|
| **Research problem** | Classifying lymph node histopathology patches as Tumor or Non-tumor, examining the image regions that contribute to model predictions, and testing whether the results hold on unseen slides |
| **Dataset** | Model development: PatchCamelyon (PCam), duplicate-filtered version; 220,025 labelled patches from 216 slides. Evaluation on unseen slides: official PCam test set; 32,768 patches from 129 other slides. Each patch is 96 × 96 pixels. |
| **Models** | Baseline CNN, CNN with geometric data augmentation, and EfficientNetB0 with ImageNet-pretrained weights |
| **Explainability** | Grad-CAM analysis of 20 selected test patches |
| **Evaluation** | ROC-AUC with 95% bootstrap confidence intervals (patch level and slide level), recall, specificity, false positives, model parameters, training time, and inference time |
| **Main result** | On unseen slides, the ROC-AUC was 0.865 to 0.907, compared with 0.964 to 0.984 on the original test set, which shared all its slides with the training set. The specificity was maintained, but the recall decreased from about 95% to 70–80%. No clear difference in ROC-AUC between the Baseline CNN and EfficientNetB0 was found on unseen slides. |
| **Tools** | Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, OpenCV, Matplotlib, and Google Colab |

### Main findings

- **Dataset characteristics.** The labelled dataset contains 220,025 patches: 130,908 Non-tumor (59.5%) and 89,117 Tumor (40.5%). No exact pixel-level duplicates were found within the labelled set, within the official unlabelled set, or between them. The label is determined only by the central 32 × 32 pixel region of each patch.
- **Performance on unseen slides.** The ROC-AUC was 0.896 for the Baseline CNN, 0.865 for the Augmented CNN, and 0.907 for EfficientNetB0. These values are lower than on the original test set for all three models.
- **Shared slides.** All 216 slides of the original test set also occur in the training set. The original test results are therefore optimistic and should be read as an internal comparison.
- **Missed tumors.** At the thresholds selected for about 95% recall, only 70.3% to 79.6% of the Tumor patches were detected on unseen slides. The recall varied strongly between slides.
- **Performance on the original test set.** The Baseline CNN achieved the highest ROC-AUC (0.9843), followed by EfficientNetB0 (0.9789) and the Augmented CNN (0.9638). This ranking was not confirmed on unseen slides.
- **False positives on the original test set.** At thresholds selected using validation data to target approximately 95% recall, the Baseline CNN produced 1,426 false positives, compared with 2,221 for EfficientNetB0 and 3,875 for the Augmented CNN.
- **Computational requirements.** The Baseline and Augmented CNNs each have 101,569 parameters, while EfficientNetB0 has 4,050,852. Median training time per epoch was similar across the three models. Measured inference time was 0.156 ms per image for the Baseline CNN, 0.311 ms for the Augmented CNN, and 0.261 ms for EfficientNetB0. These inference measurements were taken once and should be treated as indicative.
- **Grad-CAM analysis.** Across the 20 selected patches, the mean share of positive Grad-CAM evidence within the central label-defining region was close to the area-based reference of 0.111 for all three models. Individual patches showed different spatial patterns. This small, selected sample does not establish how the models behave across the full test set.

### Key terms

| Term | Meaning in this project |
|---|---|
| **Patch** | A 96 × 96 pixel image taken from a histopathology scan of lymph node tissue |
| **Tumor / Non-tumor** | The patch label. A patch is labelled Tumor if at least one tumor pixel is present in its central 32 × 32 pixel region; otherwise, it is labelled Non-tumor. |
| **TP, TN, FP, FN** | True positive, true negative, false positive, and false negative predictions. A false positive is a Non-tumor patch predicted as Tumor; a false negative is a Tumor patch predicted as Non-tumor. |
| **Slide** | A digital scan of one tissue section. Many patches are taken from the same slide, and they often look similar. |
| **Original test set** | The 33,004 test patches of Notebook 2. They come from the same slides as the training patches. |
| **Unseen slides** | Slides that were not used in any step of model development. Here, these are the slides of the official PCam test set. |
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
- **RQ5:** How well do the trained models perform on unseen slides, and does the ranking of the models remain the same?

The research questions above bring together the questions addressed in the four notebooks. Each notebook numbers its own, more detailed questions: Notebook 2 (RQ1 to RQ4) corresponds to RQ2 and RQ3 here, Notebook 3 (RQ1 to RQ3) corresponds to RQ4 here, and Notebook 4 (RQ1 to RQ3) corresponds to RQ5 here.

### Notebooks

| Notebook | Main content | Output | Research question |
|---|---|---|---|
| [`01_exploratory_data_analysis.ipynb`](https://colab.research.google.com/drive/1OBdHzRYHUnBSCYgP6_vZC9hh8NsRRH7l?usp=sharing) | Examines dataset structure, image quality, labels, class balance, image characteristics, and exact duplicates | Dataset summary and visualisations | RQ1 |
| [`02_model_development.ipynb`](https://colab.research.google.com/drive/1Bx0hhaj7sm0DtdRw46hPiDdYOuZaLgMF?usp=sharing) | Trains and compares the Baseline CNN, Augmented CNN, and EfficientNetB0 | Trained model weights, predictions, performance metrics, and computational measurements | RQ2, RQ3 |
| [`03_model_explainability.ipynb`](https://colab.research.google.com/drive/1zKpHzPHPHaJIIjUyOTVAbgG6Dg6tCvww?usp=sharing) | Applies Grad-CAM to the trained models using selected test patches | Heatmaps and descriptive comparisons of image-region evidence | RQ4 |
| [`04_slide_independent_evaluation.ipynb`](https://colab.research.google.com/drive/15UMP7hYAulcfcaiF6JRBlzH8fPsz3Ddl?usp=sharing) | Examines shared slides in the original split and evaluates the trained models on unseen slides | Slide-level confidence intervals, performance on unseen slides, recall per slide | RQ5 |

Read the notebooks in this order. Notebooks 3 and 4 use the trained model weights and test predictions produced in Notebook 2; they do not train the models again.

---

### Dataset

The study uses a duplicate-filtered version of the [PatchCamelyon (PCam) dataset](https://github.com/basveeling/pcam) (Veeling et al., 2018). PCam is derived from lymph node histopathology images in the [CAMELYON16 challenge](https://doi.org/10.1001/jama.2017.14585) (Ehteshami Bejnordi et al., 2017). This version was published for the Kaggle competition [Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection/data). A copy of the archive used in this project is available [here](https://drive.google.com/file/d/12hAmCswQ_cpOxdP4-10YtNG9JXmkcupv/view?usp=sharing).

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

Compared with the original PCam release (327,680 patches, balanced classes, and splits that do not share slides; official PCam repository), the version used here contains 220,025 labelled patches with unequal class proportions and no slide identifiers in the archive. The results on the original test set are therefore not directly comparable with published PCam benchmark results.

The exploratory data analysis also checked exact pixel-level duplicates using image content. No exact duplicates were found within the labelled images, within the official unlabelled images, or between these two groups. This check does not assess near-duplicates or overlapping patches.

**Data for the evaluation on unseen slides (Notebook 4).** Two sets of the official PCam release were used. Their slide names are provided by the PCam authors, and neither set shares slides with the 216 slides used for model development or with the other set.

| Set | Patches | Slides | Tumor patches | Use |
|---|---:|---:|---:|---|
| PCam test set | 32,768 | 129 | 50.0% | Main evaluation on unseen slides |
| PCam validation set | 32,768 | 54 | 50.0% | Additional analysis: selection of new decision thresholds |

The slides of the development data were identified with a [public table](https://github.com/aRealGem/histopath-cancer-detection) that assigns each patch to its slide. The table was not published by the PCam authors. It agreed with the dataset labels and with the official PCam training metadata, but the assignment of single patches was not verified.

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

> **Data-splitting consideration:** The dataset archive does not contain patient or slide identifiers, so the split was performed at image level. Notebook 4 later showed that all 216 slides of the test set also occur in the training set. The results on this test set describe new patches from known slides, not performance on unseen slides.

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

**Confidence intervals:** 95% percentile bootstrap confidence intervals (Efron & Tibshirani, 1993) were calculated from 1,000 resamples of the test set. The same resamples were used for all models to support paired comparisons. These intervals are based on image-level resampling and do not account for the clustering of patches by slide. Notebook 4 therefore uses slide-level intervals.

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


#### Evaluation on unseen slides

Notebook 4 applies the trained models to the PCam test set without retraining. The weights and the decision thresholds are the same as in Notebook 2. The loaded models were first checked by reproducing the saved predictions on 256 patches.

- **Slide-level confidence intervals:** Patches from the same slide are not independent. Whole slides were therefore drawn with replacement (1,000 resamples) instead of single patches (Rutter, 2000). The same resamples were used for all models.
- **Additional analyses:** Recall per slide, results without duplicate patches, and decision thresholds selected on the PCam validation set. These analyses were added after the main results were known and are exploratory.

---

### Results

#### Dataset characteristics (RQ1)

- All 220,025 labelled patches and 57,458 official unlabelled images were read successfully.
- No exact pixel-level duplicates were found within or between the labelled and official unlabelled groups.
- The labelled dataset contains 130,908 Non-tumor patches (59.5%) and 89,117 Tumor patches (40.5%). A classifier that always predicted Non-tumor would therefore achieve 59.5% accuracy.
- The two classes showed overlapping colour distributions. Non-tumor patches were more variable and included a group of very bright images. Individual colour measurements alone provided weak separation between the classes.

#### Performance on the original test set and computational requirements (RQ2 and RQ3)

The original test set shares its slides with the training set. These values are an internal comparison of the models (see RQ5 for unseen slides).

| Model | Test ROC-AUC (95% CI) | Recall | Specificity | False positives | Parameters | Median time per epoch | Inference time per image |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline CNN** | **0.9843** (0.9831–0.9854) | 95.1% | **92.7%** | **1,426** | 101,569 | 55.9 s | 0.156 ms |
| Augmented CNN | 0.9638 (0.9618–0.9656) | 94.9% | 80.3% | 3,875 | 101,569 | 54.9 s | 0.311 ms |
| EfficientNetB0 | 0.9789 (0.9776–0.9802) | 95.1% | 88.7% | 2,221 | 4,050,852 | 53.5 s | 0.261 ms |

*ROC-AUC confidence intervals are 95% bootstrap intervals. Recall, specificity, and false-positive counts use the decision threshold selected on validation data to target at least 95% recall. Training time was measured on a Tesla T4 GPU. Inference time is a single measurement and is reported as indicative only.*

In paired comparisons using the same test patches, the Augmented CNN's ROC-AUC was 0.0205 lower than the Baseline CNN's (95% CI for the difference: 0.0192–0.0219). EfficientNetB0's ROC-AUC was 0.0053 lower than the Baseline CNN's (95% CI for the difference: 0.0041–0.0066). These comparisons describe the evaluated training runs and this particular image-level split.

![ROC curves of the three models on the original test set](figures/roc_curves.png)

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

#### Evaluation on unseen slides (RQ5)

| Model | ROC-AUC, original test set (95% CI) | ROC-AUC, unseen slides (95% CI) | Recall, original → unseen | Specificity, original → unseen |
|---|---:|---:|---:|---:|
| Baseline CNN | 0.984 (0.980–0.988) | 0.896 (0.858–0.933) | 95.1% → 70.3% | 92.7% → 92.2% |
| Augmented CNN | 0.964 (0.955–0.972) | 0.865 (0.802–0.922) | 94.9% → 79.6% | 80.3% → 80.4% |
| EfficientNetB0 | 0.979 (0.973–0.984) | 0.907 (0.878–0.932) | 95.1% → 77.1% | 88.7% → 89.7% |

*All intervals are 95% slide-level bootstrap intervals. They are wider than the image-level intervals in the previous table. Recall and specificity use the decision thresholds selected in Notebook 2.*

![Performance on the original test set and on unseen slides](figures/original_vs_unseen_slides.png)

- **Lower performance on unseen slides.** The ROC-AUC decreased by 0.07 to 0.10. The specificity remained almost unchanged, but more Tumor patches were missed.
- **Ranking of the models.** EfficientNetB0 had the highest ROC-AUC on unseen slides, but its difference to the Baseline CNN was uncertain (0.011, 95% CI −0.020 to 0.045).
- **Differences between slides.** On the original test set, no slide with at least 20 Tumor patches had a recall below 0.72. On unseen slides, 4 to 7 of the 49 slides with Tumor patches had a recall below 0.5, depending on the model.

![Recall per slide on the original test set and on unseen slides](figures/recall_per_slide.png)

<details>
<summary><strong>Additional analyses on unseen slides</strong></summary>

**Second set of unseen slides.** On the PCam validation set (54 slides), the ROC-AUC was 0.945 (0.914–0.971) for the Baseline CNN, 0.916 (0.876–0.950) for the Augmented CNN, and 0.938 (0.909–0.964) for EfficientNetB0. This confirms the lower performance on unseen slides, but the size of the decrease depends on the selected slides.

**New decision thresholds.** Thresholds were selected again on the PCam validation set for at least 95% recall and then applied to the PCam test set.

| Model | Threshold, original → new | Recall, original → new | Specificity, original → new |
|---|---:|---:|---:|
| Baseline CNN | 0.316 → 0.039 | 70.3% → 88.6% | 92.2% → 68.3% |
| Augmented CNN | 0.079 → 0.028 | 79.6% → 87.6% | 80.4% → 61.3% |
| EfficientNetB0 | 0.231 → 0.032 | 77.1% → 90.5% | 89.7% → 66.3% |

The new thresholds increased the recall, but the target of 95% was not reached and the number of false positives increased clearly.

**Duplicate patches.** The PCam test set contains 3,385 duplicate patches. Without them, the ROC-AUC was similar (0.907, 0.875, and 0.908 for the Baseline CNN, Augmented CNN, and EfficientNetB0). In this analysis, the Augmented CNN was lower than both other models, with intervals that exclude zero.

</details>

---

### Discussion

- **Performance on unseen slides.** The original test set gave optimistic results because it contained new patches but no new slides. Bussola et al. (2021) also reported that shared subjects between training and test data can inflate performance in digital pathology. However, the decrease cannot be attributed entirely to the shared slides, because the two test sets also differ in their slides and patch selection.
- **Decision thresholds.** A threshold selected on known slides did not keep its recall on unseen slides. Selecting a new threshold on other unseen slides helped only in part, which suggests that the models also separate the classes less well on new slides.
- **Baseline CNN and EfficientNetB0.** The Baseline CNN achieved the highest ROC-AUC on the original test set, but this advantage was not confirmed on unseen slides. Based on these results, neither model can be considered better than the other in ROC-AUC.
- **Comparison with published results.** On the same PCam test set, Veeling et al. (2018) reported a ROC-AUC of 0.955 for a DenseNet with 128,000 parameters and 0.963 for a rotation-equivariant version. The models in this project are below these values and should not be considered a competitive benchmark.
- **Effect of geometric augmentation.** The Augmented CNN had the lowest ROC-AUC on the original test set and on both sets of unseen slides. On the PCam test set, the interval of its difference to the Baseline CNN included zero (−0.031, 95% CI −0.070 to 0.004). There is no indication that this form of augmentation improved performance on new slides. The cause cannot be identified because flips and rotations were applied together. The experiment therefore does not show which transformation affected performance. In computational pathology, colour and stain augmentation have been reported to be particularly important for generalisation across laboratories (Tellez et al., 2019); these were not evaluated here. Further experiments should test each transformation separately.
- **Effect of transfer learning.** EfficientNetB0 achieved a higher validation ROC-AUC early in training, but this early advantage did not translate into the highest performance on the original test set. Its lower ROC-AUC there may relate to the small input size, differences between natural images and stained tissue images, or the limited fine-tuning strategy. These explanations were not tested separately. Raghu et al. (2019) reported limited performance benefits from ImageNet pretraining in the medical imaging tasks they examined.
- **Interpretation of Grad-CAM.** The selected heatmaps show that model-associated evidence can occur both inside and outside the central region used to assign labels. This is plausible because the models receive the full patch as input. Grad-CAM does not establish that highlighted regions contain tumor cells or explain the biological basis of a prediction.
- **Classification errors.** Some selected false-positive examples showed highlighted regions outside the central label area, while others showed evidence within it. The selected false-negative examples generally showed weak or diffuse evidence. These observations describe the selected cases only and should not be generalised to all model errors.



### Limitations

- **Image-level data split.** The weights and the decision thresholds were selected on validation patches that share their slides with the training set. The models were not retrained with a slide-level split, so the effect of the shared slides cannot be separated from other differences between the test sets.
- **Slide table.** The slides of the development data were identified with a public table that was not published by the PCam authors.
- **One training run per model.** Each model was trained once. The analysis therefore cannot separate differences between model configurations from variation across random initialisations and training runs. This is particularly relevant to the relatively small ROC-AUC difference between the Baseline CNN and EfficientNetB0.
- **Fixed training setup.** The comparison used 20 epochs and 96 × 96 pixel inputs. A longer training schedule and larger input sizes were not evaluated.
- **Combined augmentation.** Flips and rotations were applied together. The effect of each transformation cannot be isolated, and colour or stain augmentation was not tested.
- **Uncalibrated probabilities.** The predicted probabilities were not calibrated. The selected thresholds are illustrative operating points and cannot be compared directly between models.
- **Duplicate checks.** The analysis checked exact pixel-level duplicates. It did not assess near-duplicates or overlapping patches.
- **Grad-CAM sample and interpretation.** The explainability analysis examined 20 selected patches, not a random sample of the test set. All of them come from slides that the models had already seen. Heatmaps were not calculated for unseen slides. No pixel-level tumor annotations or pathologist review were available to validate the highlighted regions. The reported Grad-CAM measures are descriptive and were not tested statistically.
- **Heatmap resolution.** The custom CNNs produced 24 × 24 heatmaps, while EfficientNetB0 produced 6 × 6 heatmaps. This difference limits direct comparisons of spatial detail and heatmap measurements across architectures.
- **Study scope.** The study evaluated patch-level classification only. The unseen slides come from the same CAMELYON16 challenge as the development data. The study did not include slides from other hospitals, whole-slide analysis, or clinical evaluation.
- **Timing measurements.** Training and inference times were measured in one session on one GPU. They are indicative and may vary with hardware and software conditions.

### Future work

1. **Slide-level training split:** Retrain the models with partitions that keep all patches from each slide in the same group, so that the weights and thresholds are also selected on unseen slides.
2. **Repeated training runs:** Train each model with multiple random seeds and report the mean and variation in performance.
3. **External validation:** Evaluate the models on slides from other hospitals to examine performance beyond CAMELYON16.
4. **More controlled augmentation experiments:** Test flips, rotations by multiples of 90°, arbitrary-angle rotations, and colour or stain augmentation separately.
5. **Further evaluation of EfficientNetB0:** Test larger input sizes and alternative fine-tuning strategies.
6. **Grad-CAM validation:** Apply Grad-CAM to unseen slides, in particular to slides with many missed Tumor patches. Examine a larger random sample of patches, measure the spatial agreement between the heatmaps of different models directly (for example, by pixel-wise correlation or overlap), compare heatmaps with available tumor annotations, seek expert review, and assess additional explanation methods.
7. **Probability calibration:** Evaluate calibration methods before comparing operating thresholds or interpreting predicted probabilities.

### Conclusion

- **RQ1.** The dataset is technically consistent, with readable images of one format, matching labels, and no exact duplicates. The classes are mildly imbalanced (59.5% and 40.5%), and the label describes only the central 32 × 32 region. The classes overlap in colour but differ in brightness and variability. The archive does not contain slide identifiers, which limited the data partitioning in Notebook 2.

- **RQ2.** On the original test set, the Baseline CNN achieved the highest ROC-AUC (0.9843), followed by EfficientNetB0 (0.9789) and the Augmented CNN (0.9638). Geometric augmentation did not improve the baseline model, while transfer learning with EfficientNetB0 did not produce better final classification performance.

- **RQ3.** On the original test set, the Baseline CNN provided the most favourable balance between classification performance and computational requirements. At the selected operating threshold, it achieved 95.1% recall and 92.7% specificity with only 101,569 parameters. EfficientNetB0 required approximately 4.05 million parameters, while the three models showed similar median training times per epoch. Inference time measurements were indicative only.

- **RQ4.** Grad-CAM revealed variation in prediction-associated regions across models and prediction outcomes. The mean central-region evidence shares were 0.116, 0.113, and 0.095 for the Baseline CNN, Augmented CNN, and EfficientNetB0, respectively. Individual patches showed evidence both inside and outside the central label region. These patterns describe the 20 selected patches and do not establish biological relevance or spatial agreement between models.

- **RQ5.** The performance was lower on unseen slides, with a ROC-AUC between 0.865 and 0.907. The specificity was maintained, but the recall at the original thresholds decreased to 70.3% to 79.6%. The ranking of the models changed, and the advantage of the Baseline CNN over EfficientNetB0 was not confirmed.

Overall, an image-level split gave too optimistic results and a ranking of models that was not confirmed on unseen slides. The results on unseen slides should be considered the main estimate of performance. They do not show how the models perform on slides from other hospitals or in clinical practice.

### Reproducibility

1. **Environment:** The notebooks were developed in Google Colab using TensorFlow/Keras. Notebooks 2 and 4 used a GPU (Tesla T4 for Notebook 2). Package versions are listed in `requirements.txt`. Notebooks 3 and 4 require an internet connection, because the EfficientNetB0 structure is rebuilt with ImageNet weights, which are then replaced by the trained weights.
2. **Dataset:** The notebooks use the dataset archive linked in the Dataset section. The archive is approximately 6.8 GB. Notebook 4 also downloads the official PCam test and validation sets (about 0.8 GB each) from the [Google Drive of the PCam authors](https://drive.google.com/drive/folders/1gHou49cA1s5vua2V5L98Lt8TiWA3FrKB) or [Zenodo](https://zenodo.org/records/2546921). The dataset is not stored in this repository.
3. **Execution order:** Run the notebooks in the order 1 to 4. Notebooks 3 and 4 require the trained weights and saved predictions from Notebook 2.
4. **Randomness:** The main data split uses random seed 42. Training and inference times depend on the available hardware and software environment.
5. **Model files:** Notebooks 3 and 4 download the trained model weights and saved predictions from Google Drive, so they can be reproduced without retraining.




### References

- Bussola, N., Marcolini, A., Maggio, V., Jurman, G., & Furlanello, C. (2021). AI slipping on tiles: Data leakage in digital pathology. *Pattern Recognition. ICPR International Workshops and Challenges*, 167–182. https://doi.org/10.1007/978-3-030-68763-2_13
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Ehteshami Bejnordi, B., Veta, M., van Diest, P. J., et al. (2017). Diagnostic assessment of deep learning algorithms for detection of lymph node metastases in women with breast cancer. *JAMA*, 318(22), 2199–2210. https://doi.org/10.1001/jama.2017.14585
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations*.
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *International Conference on Learning Representations*.
- Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019). Transfusion: Understanding transfer learning for medical imaging. *Advances in Neural Information Processing Systems*, 32.
- Rutter, C. M. (2000). Bootstrap estimation of diagnostic accuracy with patient-clustered data. *Academic Radiology*, 7(6), 413–419. https://doi.org/10.1016/s1076-6332(00)80381-5
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision*, 618–626.
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *International Conference on Machine Learning*, 6105–6114.
- Tellez, D., Litjens, G., Bándi, P., et al. (2019). Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology. *Medical Image Analysis*, 58, 101544.
- Veeling, B. S., Linmans, J., Winkens, J., Cohen, T., & Welling, M. (2018). Rotation equivariant CNNs for digital pathology. *arXiv:1806.03962*. https://arxiv.org/abs/1806.03962

### License

The original code in this repository is released under the **MIT License**. The original PatchCamelyon (PCam) dataset is provided under **CC0**, according to the [official PCam repository](https://github.com/basveeling/pcam). The MIT License applies only to the original code of this project and does not replace the terms that apply to the PCam data or other third-party materials. The dataset is not distributed in this repository, and users should check the terms of the specific dataset copy that they download.
