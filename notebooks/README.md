# Notebooks

This folder contains the eleven notebooks of the study, numbered in the order in which they were run. The work was carried out in three phases. Phase 1 (Notebooks 1 to 3) used a random patch-level split of the Kaggle version of PatchCamelyon (PCam). Phase 2 (Notebook 4) identified the slide of each patch and re-evaluated the Phase 1 models on unseen slides. Phase 3 (Notebooks 5 to 11) addressed the four research questions (RQs) of the manuscript on the 129 unseen slides of the PCam test set.

All notebooks were run on Google Colab with one NVIDIA Tesla T4 GPU. Each notebook can also be opened directly in Colab with the links below.

## Overview

| No. | Notebook | Phase | Purpose | Manuscript |
|---|---|---|---|---|
| 01 | [EDA](01_EDA_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/1OBdHzRYHUnBSCYgP6_vZC9hh8NsRRH7l?usp=sharing)) | 1 | Integrity checks and description of the Kaggle data set (data set A) | Data Sets and Labels; Online Resource 1, Section S1 |
| 02 | [Model development](02_model_development_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/1Bx0hhaj7sm0DtdRw46hPiDdYOuZaLgMF?usp=sharing)) | 1 | Patch-level split and training of the Baseline CNN, the Augmented CNN, and EfficientNetB0 (seed 42) | Online Resource 1, Section S2 and Table S1 |
| 03 | [Model explainability](03_model_explainability_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/1zKpHzPHPHaJIIjUyOTVAbgG6Dg6tCvww?usp=sharing)) | 1 | Grad-CAM on 20 selected internal test patches | Online Resource 1, Section S3 |
| 04 | [Slide-independent evaluation](04_slide_independent_evaluation_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/15UMP7hYAulcfcaiF6JRBlzH8fPsz3Ddl?usp=sharing)) | 2 | Slide identification, slide-level CIs, and evaluation of the Phase 1 models on unseen slides | Results (Slide Leakage); Online Resource 1, Table S1 |
| 05 | [Repeated training](05_repeated_training_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/171900LYud0Q9H7CkKX_SNqQiFNioRHiD?usp=sharing)) | 3 | Training of the Baseline CNN and EfficientNetB0 with five seeds (42 to 46) and evaluation on the PCam test set | RQ1; Table 4; Fig. 3 |
| 06 | [Grad-CAM on unseen slides](06_gradcam_unseen_slides_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/1Ov1v0F-tSGGAQIf5IpXf1OAmJ54itkcS?usp=sharing)) | 3 | Grad-CAM and center share for all 29,383 unique test patches and all ten models | RQ2; Table 5; Fig. 4; Online Resource 1, Table S2 |
| 06b | [Grad-CAM images](06_save_images_gradcam_unseen_slides_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/1XvP8RJY9aX7tk9q_wWLchRay2MZdrzVE?usp=sharing)) | 3 | Supporting notebook of Notebook 6 that saves the Grad-CAM images | – |
| 07 | [Slide mapping verification](07_slide_mapping_verification_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/1aQ3DJbHkfV9Lqd8uAKJ8PkdALZ3bMlwt?usp=sharing)) | 3 | Independent check of the slide table by matching every patch of data set A to the official PCam training set | Data Partitioning and Slide Identification; Online Resource 1, Section S1 |
| 08 | [Region perturbation](08_region_perturbation_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/1umFgrnvOZjSprXb5IKxGm-fRm0LCOWPm?usp=sharing)) | 3 | Block occlusion and center excess | RQ3; Table 5; Fig. 5 |
| 09 | [Grad-CAM layer sensitivity](09_gradcam_layer_sensitivity_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/1qm1duQTS3Fe15PqEylzSWsgj4Al5sL0T?usp=sharing)) | 3 | Grad-CAM at additional layers and agreement with occlusion | RQ4 (layer comparisons); Table 5; Fig. 6c |
| 10 | [Additional analyses](10_additional_analyses_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/15UpaJcFEBMuAIhjAY6QyYu5DetgQ5DlG?usp=sharing)) | 3 | Rank difference of the central block between Grad-CAM and occlusion | RQ4 (rank difference); Table 5; Fig. 6a and 6b |
| 11 | [Manuscript figures](11_manuscript_figures_lymph_node_histopathology_patches.ipynb) ([Link](https://colab.research.google.com/drive/105cxtHj-_9mk8iAimTk3XZRgRXyg3k-C?usp=sharing)) | 3 | Final figures of the manuscript and the per-slide center excess | Figs. 1 to 7; Online Resource 1, Figs. S1 to S3 |

CI: confidence interval, CNN: convolutional neural network, Grad-CAM: gradient-weighted class activation mapping, RQ: research question

## Structure of the notebooks

All notebooks follow the same structure. The first section states the purpose, the input data, and the rules of the analysis. The middle sections contain the calculations, each followed by a short description of the result. The last section summarizes the outputs and lists the files that were saved. Therefore, a notebook can be read without running it.

## Protocols

Notebooks 8, 9, and 10 were planned after the results of the earlier notebooks were known. To limit the influence of these results, their outcomes, primary comparisons, and selection rules were written in a protocol before the analysis was run. The protocols are stored in the [`protocols`](../protocols) folder. The rules of Notebooks 5 and 6 were defined in the first section of each notebook. In Notebook 5, they were fixed before the training, and in Notebook 6 before the Grad-CAM maps were calculated.

## Running the notebooks

1. **Order.** Run the notebooks in their numerical order. Each notebook reads the outputs of earlier notebooks from Google Drive. Notebooks 3 and 4 use the models of Notebook 2. Notebook 6 uses the models of Notebook 5, and Notebook 11 uses the saved outputs of Notebooks 5 to 10.
2. **Data.** Data set A is available from the Kaggle Histopathologic Cancer Detection competition. The PCam validation and test sets are available from the PCam authors. The download links are given in the main [README](../README.md).
3. **GPU time.** Notebook 2 trains three models of about 20 min each. Notebook 5 trains ten models, which takes about 3.5 h in total, and it can be continued after an interruption. Notebook 6 needs about 30 min.
4. **Randomness.** The data split uses seed 42, and the training seeds of Notebook 5 are 42 to 46. Small differences between runs with the same seed can occur on a GPU.
5. **Software.** The library versions are listed in [`requirements.txt`](../requirements.txt).

