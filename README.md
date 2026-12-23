# Teacher-Assisted Deep Learning for Knee MRI Abnormality Detection

A multi-label deep learning pipeline for detecting **12 knee abnormalities from MRI studies**, developed for the [RSNA Knee Abnormality Detection Kaggle competition](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection).

> **Final reported competition performance:** 0.942 public leaderboard AUC and 0.925 private leaderboard AUC.  
> **Expert-set performance:** 0.913 macro AUC on the 58 expert-labelled studies (reported for the final five-family system).  
>
> This is an academic research project and a competition solution—not a clinically validated diagnostic system.

---

## Table of Contents

- [Project Overview](#project-overview)
- [The Challenge](#the-challenge)
- [Target Abnormalities](#target-abnormalities)
- [System Pipeline](#system-pipeline)
- [1. MRI Image Preparation](#1-mri-image-preparation)
- [2. Weak Supervision and Label Refinement](#2-weak-supervision-and-label-refinement)
- [3. Model Architecture](#3-model-architecture)
- [4. Training and Validation](#4-training-and-validation)
- [5. Ensemble and Inference](#5-ensemble-and-inference)
- [Results](#results)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Running the Project](#running-the-project)
- [Important Implementation Notes](#important-implementation-notes)
- [Limitations and Future Work](#limitations-and-future-work)
- [Team and Contributions](#team-and-contributions)
- [Acknowledgements and Data Attribution](#acknowledgements-and-data-attribution)
- [AI Tool Disclosure](#ai-tool-disclosure)
- [Disclaimer](#disclaimer)

---

## Project Overview

Knee MRI studies contain multiple imaging series and hundreds of two-dimensional slices. Detecting abnormalities across these images is challenging, particularly when expert annotations are scarce.

The RSNA challenge provides **4,407 training studies**, but only **58 studies (approximately 1.3%)** have expert image-based labels for all 12 target findings. The remaining **4,349 studies** are accompanied by free-text radiology reports, including reports written in multiple languages. The hidden test set contains images without corresponding reports.

This project explores a **teacher-assisted, weakly supervised, multi-label learning framework** that uses report-derived soft labels, image-model predictions and a multi-series 2.5D architecture to learn from this limited supervision.

For each MRI study, the model predicts 12 scores in the range [0, 1], one for each target abnormality. The competition metric is the macro-averaged area under the receiver operating characteristic curve (macro ROC-AUC) across all 12 findings.

### Key Highlights

- Weak supervision using multilingual radiology-report label tables.
- Quality screening of candidate label sources against the 58 expert-labelled studies.
- Teacher-assisted refinement using out-of-fold image-model predictions.
- Multi-series 2.5D input representation using three neighbouring MRI slices per image.
- CNN feature extraction followed by view/position embeddings and transformer-based cross-slice interaction.
- Finding-specific attention pooling for 12 independent prediction outputs.
- Five-fold grouped cross-validation and rank-based model ensembling.
- Offline inference designed for the competition's constrained Kaggle runtime.

---

## The Challenge

| Dataset characteristic | Details |
|---|---:|
| Training studies | 4,407 |
| Expert-labelled studies | 58 |
| Report-only training studies | 4,349 |
| Hidden test studies | Approximately 1,300 |
| Approximate DICOM training data size | 570 GB |
| Prediction targets | 12 abnormalities |
| Scoring metric | Macro ROC-AUC |
| Scored inference environment | Offline Kaggle environment |
| Inference time limit | 9 hours |
| Training hardware available | Up to 2 NVIDIA T4 GPUs per Kaggle session |

The central challenge is the **limited availability of expert annotations**. Radiology reports provide a scalable source of supervision, but they are imperfect: a report may omit a finding that is visible in the MRI, and uncertainty or language differences can affect the extracted labels.

The 58 expert-labelled studies are therefore retained as a trusted reference set and are excluded from model training.

---

## Target Abnormalities

The model performs multi-label classification for the following 12 findings:

| Category | Finding | Description |
|---|---|---|
| Ligament | ACL | Anterior cruciate ligament tear |
| Ligament | MCL | Medial collateral ligament injury |
| Meniscus | Medial meniscus | Medial meniscal tear |
| Meniscus | Lateral meniscus | Lateral meniscal tear |
| Osteoarthritis | Medial OA | Medial compartment osteoarthritis |
| Osteoarthritis | Lateral OA | Lateral compartment osteoarthritis |
| Osteoarthritis | PF OA | Patellofemoral osteoarthritis |
| Fluid | Effusion | Joint effusion / excess fluid |
| Soft tissue | Synovitis | Inflammation of the synovial lining |
| Soft tissue | Baker's cyst | Fluid-filled cyst behind the knee |
| Bone | Contusion | Bone bruise |
| Bone | Fracture | Fracture |

Each finding receives an independent score. Multiple abnormalities may be predicted for the same study.

---

## System Pipeline

![Overall system architecture](images/figure-04-system-architecture.png)

*Figure 1. Overall system architecture showing the four major modules of the project.*

The solution is organised into three main stages:

```text
                  RSNA Knee MRI Dataset
                           |
             +-------------+-------------+
             |                           |
       MRI DICOM Studies           Radiology Reports
             |                           |
             v                           v
     1. Image Preparation       2. Label Construction
          (CPU)                  and Refinement
             |                           |
             v                           |
       Prepared Image Store              |
             |                           |
             +-------------+-------------+
                           |
                           v
                 3. Model Training
                  (2 x NVIDIA T4)
                           |
                Five-fold model families
                           |
                           v
                  Trained Model Weights
                           |
                           v
                 Offline Test Inference
                           |
                  Fold-level averaging
                           |
                   Rank-based ensemble
                           |
                           v
                     submission.csv
```

The image store is generated once because reading and decoding the full DICOM collection is expensive. Training and prediction then consume the prepared image data.

---

## 1. MRI Image Preparation

The first stage converts the original DICOM studies into a consistent image store that can be read efficiently during training and inference.

### Preprocessing workflow

1. **Series selection:** Select the relevant MRI series for the sagittal, coronal and axial views. Later model families also use an additional non-fat-suppressed sagittal series.
2. **Slice ordering:** Sort slices using DICOM spatial metadata rather than file names.
3. **Slice selection:** Retain the middle 88% of each series to reduce uninformative end slices.
4. **Physical-space cropping:** Use `PixelSpacing` to crop a consistent anatomical field of view across scanners.
5. **Resizing:** Resize slices to a fixed image resolution.
6. **Intensity normalisation:** Clip the extreme intensity range using the 1st and 99th percentiles.
7. **Laterality normalisation:** Mirror left-knee images to a consistent orientation where laterality can be determined reliably.
8. **Storage:** Encode the prepared slices as JPEG images and write index files. The image store is divided into four parts.

### Final image-store configuration

| Property | Earlier store | Sharper store |
|---|---:|---:|
| Image dimensions | 288 × 288 | 384 × 384 |
| Stored field of view | 140 mm | 160 mm |
| Model crop used | 140 mm | 140 mm |
| Effective model resolution | Approximately 0.49 mm/pixel | Approximately 0.42 mm/pixel |
| Slice coverage | Every slice in the middle 88% | Every slice in the middle 88% |

The larger stored field of view allows training to sample different windows while retaining the central anatomical region.

### DICOM compatibility

Some competition scans use compressed transfer syntaxes, including JPEG Lossless and JPEG 2000. The prediction environment has no internet access, so the required decoder packages are bundled with the prepared resources and installed offline. The pipeline checks DICOM readability before inference.

---

## 2. Weak Supervision and Label Refinement

![Weak supervision and label construction](images/figure-05-label-construction.png)

*Figure 2. Report-derived label construction, screening and teacher-assisted refinement.*

### 2.1 Report-derived labels

Because expert labels are available for only 58 studies, candidate report-label tables are used to construct training targets for the remaining studies.

The project evaluates multiple sources:

- A multilingual keyword-based labeler developed by the team.
- Public report-label tables released by competition participants.
- A team-generated label table produced by applying an LLM to the radiology reports using fixed reading rules.

Each candidate table is evaluated against the 58 expert-labelled studies using macro AUC.

**Label screening rules:**

- AUC ≥ 0.98: exclude the table because near-perfect agreement may indicate copied expert labels and could contaminate the reference set.
- AUC < 0.80: exclude the table because agreement is too weak.
- Otherwise: retain the table for label aggregation.

Accepted label tables are averaged cell by cell to produce soft labels in the range [0, 1].

The best report-label combinations achieved approximately **0.900–0.903 AUC agreement** with the expert studies, depending on the label construction strategy.

### 2.2 Teacher-assisted label refinement

The first image models performed better than report-derived labels for selected findings, including effusion, contusion, Baker's cyst and medial osteoarthritis.

To exploit this, the team generated **out-of-fold (OOF) predictions**. For each training study, its teacher prediction is produced by a fold model that did not train on that study.

The teacher target is a weighted mixture of report labels and model predictions:

\[
y_{s,k} = (1-\lambda_k)r_{s,k} + \lambda_k m_{s,k}
\]

where:

- \(r_{s,k}\) is the report-derived soft label for study \(s\) and finding \(k\).
- \(m_{s,k}\) is the out-of-fold image-model prediction.
- \(\lambda_k\) is the teacher contribution for finding \(k\).

The teacher contribution is selected per finding based on the observed relative performance of report labels and image-model predictions.

This refinement improved the ConvNeXt-Tiny Kaggle score from **0.926 to 0.932** in the measured experiment.

### 2.3 Mixed labels and report-code supervision

Additional model families use a second label construction strategy that combines the team's report reading with a public image-model prediction file on a rank scale. This creates complementary supervision and encourages model diversity.

The newest families also predict report-status codes as an auxiliary training task. These codes represent how the report describes a finding—for example, clearly present, possibly present, clearly absent or not mentioned.

The auxiliary report-code head is used during training and removed from the deployed prediction model.

---

## 3. Model Architecture

![Model architecture](images/figure-06-model-architecture.png)

*Figure 3. Multi-series CNN–Transformer model architecture used in the project.*

The proposed model is a **multi-series 2.5D CNN–Transformer architecture**.

### 3.1 2.5D input representation

A conventional 2D image backbone expects three input channels. Instead of using three unrelated colour channels, the project stacks **three neighbouring MRI slices from the same series** into the three channels.

This provides limited through-plane context while retaining compatibility with pretrained 2D image encoders.

![Three-slice 2.5D MRI input illustration](images/figure-2.5d-mri-input-reference.png)

*Reference illustration: three adjacent sagittal slices are combined as a three-channel input. This image is from a separate Kaggle competition write-up and is included only to illustrate the general 2.5D input concept. Its additional depth-attention and OA-coupling panels are not claimed as components of Group 28's implementation.*


At prediction time:

- Earlier model families use 70 three-slice images per study.
- The newest families use 84 images per study by including an additional sagittal series.

### 3.2 Architecture components

| Component | Function |
|---|---|
| CNN backbone | Extracts visual features from each 2.5D image |
| Linear projection | Projects backbone features to a shared 256-dimensional representation |
| View embedding | Identifies the MRI series/view associated with each image |
| Slice-position embedding | Encodes the relative position of the image within its series |
| Transformer encoder | Allows image tokens from different views and positions to exchange information |
| Finding-specific attention | Learns which image tokens are most relevant to each abnormality |
| Sigmoid output heads | Produce 12 independent probabilities |

The transformer uses **two encoder layers**, four attention heads and a feed-forward dimension of 512. Each image token is projected to 256 dimensions before the transformer.

### 3.3 Finding-specific attention pooling

Rather than averaging all image features uniformly, the network has one attention head for each target finding.

Each attention head assigns a normalised weight to the image tokens, producing a finding-specific representation. The corresponding output head then predicts the probability of that abnormality.

This allows different findings to focus on different slices and MRI views.

### 3.4 Backbones evaluated

The team evaluated multiple pretrained feature extractors in the same general architecture.

| Backbone | Pretraining | Kaggle score |
|---|---|---:|
| ConvNeXt-Tiny | ImageNet-22K | 0.926 |
| EfficientNetV2-S | ImageNet-21K | 0.924 |
| CoAtNet-0 | ImageNet-1K | 0.916 |
| ViT-Small | DINOv3 | 0.892 |
| ResNet50 | RadImageNet | 0.877 |
| ConvNeXt-Tiny with finding queries | ImageNet-22K | 0.897 |
| DenseNet121 | RadImageNet | 0.647 |
| ConvNeXt-Tiny | DINOv3 | 0.616 |

In these experiments, ImageNet-pretrained ConvNeXt and EfficientNetV2 backbones performed better than the tested medical-image-pretrained alternatives.

---

## 4. Training and Validation

### Training configuration

| Setting | Configuration |
|---|---|
| Framework | PyTorch |
| Optimiser | AdamW |
| Weight decay | 0.05 |
| Training rounds | 14 |
| Batch size | Typically 4 studies per step; reduced for larger models |
| Learning rate | Backbone and newly added layers use separate learning rates |
| Learning-rate schedule | One warm-up round followed by cosine decay |
| Main loss | Soft-target binary cross-entropy across 12 findings |
| Auxiliary loss | Report-code classification loss for the newest families |
| Regularisation | Dropout, stochastic depth and image augmentation |
| Hardware | Up to 2 NVIDIA T4 GPUs |

### Data augmentation

The training pipeline applies transformations intended to improve robustness to acquisition and scanner variation:

- Small rotations, translations, zoom and shear.
- Brightness, contrast and gamma variation.
- Blur, noise and simulated low-resolution effects.
- Uneven coil-shading simulation.
- Randomly erased image regions.
- Random slice-position and field-of-view sampling.
- Occasional series dropout.
- Anatomical mirroring for the newest model families, with the appropriate medial/lateral target handling.

### Five-fold grouped cross-validation

The 4,349 report-only studies are split into five folds using `GroupKFold`, grouping by normalised report text. Studies with identical report text therefore remain in the same fold.

For each fold:

- Four folds are used for training.
- The remaining fold is used for out-of-fold evaluation.
- Each model family consists of its fold-specific trained models.

The 58 expert-labelled studies are excluded from training and retained for expert evaluation.

**Evaluation terminology:**

- **Check AUC:** out-of-fold score against the training labels; used for epoch/model monitoring.
- **Expert AUC:** score on the 58 expert-labelled studies.
- **Public leaderboard AUC:** score on the public portion of the hidden Kaggle test set.
- **Private leaderboard AUC:** score on the private portion of the hidden test set; the least biased competition estimate among these leaderboard measures.

---

## 5. Ensemble and Inference

![Inference and submission workflow](images/figure-07-inference-submission.png)

*Figure 4. Test-time inference and submission-generation workflow.*

The final inference pipeline is designed to operate within the competition's offline runtime limit.

### Inference workflow

1. Load the trained model configurations and fold checkpoints.
2. Install the bundled DICOM decoder dependencies without internet access.
3. Prepare test studies using the same preprocessing conventions used during training.
4. Run the fold models belonging to each selected model family.
5. Average predictions across folds within each family.
6. For families trained with anatomical mirroring, average normal and mirrored-view predictions after restoring the appropriate label orientation.
7. Convert family predictions to percentile ranks and combine them through rank averaging.
8. Apply the validated per-finding family selection strategy where supported by the held-out expert evaluation.
9. Validate and save the final `submission.csv`.

### Why rank averaging?

AUC depends on the ranking of predictions rather than their absolute numerical scale. Rank averaging places predictions from different model families on a comparable scale before combining them.

### Submission safeguards

The inference notebook includes checks for:

- Missing or unreadable scans.
- GPU/runtime failures.
- Missing predictions.
- Time-limit protection.
- Correct submission columns and row count.
- Unique study identifiers.
- Missing, infinite or out-of-range prediction values.

The final output contains one row per test study and 12 prediction columns.

---

## Results

![Per-finding results](images/figure-13-per-finding-results.png)

*Figure 5. Per-finding performance comparison reported in the project report.*

### Final reported performance

| Evaluation split | Macro ROC-AUC |
|---|---:|
| Public leaderboard | **0.942** |
| Private leaderboard | **0.925** |
| Expert-labelled studies | **0.913** |

The final report records the five-family A–E submission at 0.942 on the public leaderboard and 0.925 on the private leaderboard. Earlier project progress notes contain a 0.940 development snapshot; the final report's 0.942 / 0.925 figures are used here as the final reported competition results.

### Development progression

| Development stage | Public Kaggle AUC |
|---|---:|
| Initial model with random weights | 0.550 |
| ImageNet-pretrained backbone | 0.711 |
| Improved report labels and laterality handling | 0.861 |
| Five-fold averaging | 0.881 |
| CNN–Transformer architecture with view/position embeddings and attention | 0.926 |
| Three-backbone ensemble | 0.928 |
| Teacher-assisted labels | 0.932 |
| Every-slice storage and stronger training | 0.935 |
| Improved three-family ensemble | 0.937 |
| Final five-family system | **0.942** |

The largest gains came from pretrained weights, improved report-derived labels and the redesigned model architecture. Later improvements were smaller and should be interpreted in light of leaderboard and expert-set uncertainty.

### Per-finding observations

The final report identifies strong performance for findings such as ACL tear, medial meniscal tear, medial OA and effusion. The most persistent weak findings were:

- Lateral meniscal tear
- Lateral osteoarthritis
- Patellofemoral osteoarthritis
- Synovitis

These findings remained challenging across the model families, limiting the benefit of ensembling.

### Interpretation and evaluation caveats

The 58-study expert set is small, and several findings have very few positive examples. The expert set was also consulted during some label-mixing and model-selection decisions; consequently, expert-set results are not a fully untouched estimate of generalisation. The private leaderboard score is the least biased estimate available from the competition evaluation.

---

## Technology Stack

| Area | Tools / Libraries |
|---|---|
| Programming language | Python 3.13 |
| Deep learning | PyTorch 2.11 |
| Model backbones | `timm` 1.0.29 |
| Medical image reading | `pydicom` 3.0.2 |
| DICOM decoding | `pylibjpeg`, `pylibjpeg-libjpeg`, `pylibjpeg-openjpeg`, `python-gdcm` |
| Image processing | OpenCV, Pillow |
| Data processing | NumPy, pandas |
| Validation and metrics | scikit-learn |
| Compute platform | Kaggle Notebooks |
| Hardware | NVIDIA T4 GPUs |

---

## Repository Structure

> **Figure assets:** All six PNG figures are stored in the `images/` directory. The Markdown below references them using relative paths, so GitHub will render them when the complete repository structure is uploaded.

The repository contains the team's Kaggle notebooks and experiment variants. Notebook filenames reflect their development history; the following is a functional guide rather than a strict execution order.

```text
Deep-Learning-based-Knee-Abnormality-Detection/
│
├── 01-eda (10).ipynb
│
├── cache-builder.ipynb
│
├── knee-store-v7-0 (1).ipynb
├── knee-store-v7-1 (1).ipynb
├── knee-store-v7-2 (1).ipynb
├── knee-store-v7-3 (1).ipynb
│
├── convnet (5).ipynb
├── convnext-v6 (1).ipynb
├── training-v7.ipynb
├── v7-3-4 (1).ipynb
├── v7-train-2.ipynb
│
├── effnet (3).ipynb
├── effnet-2-3 (1).ipynb
├── effnet-2-3 (2).ipynb
├── effnetv2-s-0-1 (1).ipynb
├── effnetv2-s-0-1 (2).ipynb
│
├── rad-inception (1).ipynb
├── densenet-submission.ipynb
│
└── README.md
```

### Notebook roles

| Notebook group | Purpose |
|---|---|
| `01-eda...` | Exploratory data analysis and dataset inspection |
| `cache-builder.ipynb` | Builds reusable image/cache resources |
| `knee-store-v7-*` | Preprocesses DICOM studies and creates the partitioned image store |
| `convnet...`, `convnext...`, `training...`, `v7...` | Model training and ConvNeXt-based experiments |
| `effnet...`, `effnetv2...` | EfficientNetV2 experiments |
| `rad-inception...` | Experiments with medical-image-pretrained backbones |
| `densenet-submission.ipynb` | DenseNet-based experiment/submission |

The notebooks may depend on Kaggle competition files, generated image-store datasets, label tables and trained checkpoints. These assets are not included in this repository.

---

## Running the Project

The complete workflow was developed and evaluated on Kaggle because the original DICOM collection is large and the competition imposes specific compute and offline-inference constraints.

### 1. Obtain the competition data

1. Open the [RSNA Knee Abnormality Detection competition](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection).
2. Sign in to Kaggle and accept the competition rules.
3. Download or attach the competition data through Kaggle as permitted by the competition.

**The competition data are not redistributed in this repository.** Access them directly through Kaggle and follow the competition's terms.

### 2. Prepare the image store

Run the image-store preparation notebooks to decode the DICOM files, preprocess the slices and save the partitioned image store. The four store-building notebooks correspond to the four image-store parts.

### 3. Construct and validate labels

Attach the report-label resources and run the label construction/checking workflow used by the training notebooks. Keep the expert-labelled studies out of the training split.

### 4. Train the model families

Run the relevant training notebook with the required image store, label configuration and pretrained checkpoint. Training is performed using Kaggle GPU sessions. The final pipeline uses five-fold grouped validation.

### 5. Run offline inference

Attach the trained checkpoints, configuration files, image-store resources and offline DICOM decoder packages to the Kaggle inference notebook. Run the submission notebook in the competition's offline environment and verify the generated `submission.csv`.

> **Reproducibility note:** This repository is a collection of experiment notebooks, not a one-command packaged application. Exact execution requires the matching Kaggle datasets, label resources, model checkpoints and notebook configuration used for each experiment.

---

## Important Implementation Notes

- **Do not train on the 58 expert-labelled studies.** They are reserved for expert evaluation.
- **Group by report text during cross-validation.** This reduces leakage between studies with identical reports.
- **Use out-of-fold teacher predictions.** A study must not receive a teacher label from a model that trained on that same study.
- **Preserve laterality semantics.** When mirroring a knee, medial/lateral targets must be handled consistently; MCL is treated separately.
- **Match preprocessing between training and inference.** Slice ordering, cropping, intensity handling, laterality and image resolution must remain consistent.
- **Do not assume all DICOM files are readable by the default decoder.** The offline environment needs the additional decoder packages.
- **Do not interpret AUC as probability calibration.** A high AUC measures ranking quality, not whether a score such as 0.8 is a calibrated 80% probability.

---

## Limitations and Future Work

### Current limitations

1. **Limited expert annotations:** only 58 studies have expert image-based labels.
2. **Noisy report supervision:** reports may omit image-visible findings or express uncertainty.
3. **Weak performance on selected findings:** lateral meniscus, lateral OA, PF OA and synovitis remain difficult.
4. **Small positive counts:** rare findings produce uncertain expert AUC estimates.
5. **Similar model errors:** the model families are related and therefore do not provide fully independent predictions.
6. **No external validation:** the model has not been validated on an independently annotated dataset from another institution.

### Proposed future directions

- Improve report-label handling, especially uncertainty and “not mentioned” cases.
- Select teacher-label mixing weights on held-out training data, leaving the expert set untouched.
- Explore anatomy-centred, higher-resolution crops for weak findings.
- Run controlled ablations of view embeddings, positional embeddings, transformer layers and attention heads.
- Visualise finding-specific attention to understand which slices influence predictions.
- Complete and evaluate missing model-family folds where applicable.
- Validate on a larger, independently annotated dataset and assess the system using appropriate medical-AI reporting standards.

---

## Team and Contributions

**Group 28 — Minor Project (DCC)**  
Department of Computer Science and Engineering  
Punjab Engineering College (Deemed to be University), Chandigarh  
Academic Session: 2026–27

| Team member | Primary contribution |
|---|---|
| Harshdeep Singh | Dataset understanding, DICOM processing and image preparation |
| Archit Chaudhary | Literature review, report-derived labels, teacher-label refinement and fair validation |
| Vishupal Goyal | Model architecture, backbone experiments and training pipeline |
| Tanisha Keshav | Model ensembling, inference/submission pipeline, results analysis and future work |

**Project Mentor:** Dr. Sudesh Rani  
**Project Title:** *A Teacher-Assisted Multi-Label Deep Learning Framework for Automated Detection of Knee Abnormalities from MRI Scans*

---

## Acknowledgements and Data Attribution

- The competition and dataset are provided by the **Radiological Society of North America (RSNA)** through Kaggle: [RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection).
- We acknowledge the competition participants who publicly released report-label tables and prediction resources used in our label experiments. Their resources are credited in the project report.
- Pretrained model weights are obtained from publicly available ImageNet, RadImageNet and DINOv3 resources, as applicable to the experiments.
- The project code, model configurations, label-screening logic, teacher-label experiments and trained model families were developed and evaluated by the team.

Please consult the competition page and the cited resources in the project report for the applicable data and attribution terms.

---

## AI Tool Disclosure

Claude (Anthropic) and ChatGPT (OpenAI) were used for assistance with code explanations, implementation support, debugging, literature exploration and documentation. Claude was also used to help read radiology reports and produce one report-label table. All experiments were executed by the team, and the reported results were checked against the team's Kaggle runs, logs and result files.

---

## Disclaimer

This repository presents an academic machine-learning research project developed for a Kaggle competition. It is **not a medical device**, does not provide a clinical diagnosis and must not be used to make patient-care decisions. The reported results do not establish clinical safety, generalisability or clinical utility. Independent external validation and qualified clinical assessment would be required before any clinical application.
