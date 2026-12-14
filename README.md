# Car Damage Detection – End-to-End ML Pipeline

## Project Overview

This project develops an end-to-end machine learning pipeline
for detecting and localizing vehicle damage in photographs.

The objective is to identify damaged vehicle parts, classify
the type of damage and predict bounding boxes around the
affected regions using pretrained object detection models.

Beyond model development, the project explores the complete
machine learning lifecycle, including data preparation,
experiment tracking, model management, API development,
automated testing and containerized deployment.

## Business Motivation

Automated vehicle damage detection could support insurance
claim processing by reducing manual inspection requirements,
processing time and operational costs.

Identifying the location and type of damage represents an
important step towards automated vehicle damage assessment,
repair recommendations and repair cost estimation.

## Dataset

The project uses the Exam Car Damage Detection dataset
from Kaggle:

https://www.kaggle.com/competitions/exam-car-damage-detection

The dataset contains 6,957 images and 9,712 annotated damage
regions across 14 damage classes.

### Dataset Splits

| Split | Images | Annotations available |
|---|---:|---|
| Training | 5,216 | Yes |
| Validation | 1,043 | Yes |
| Test | 698 | No |
| Total | 6,957 | |

The original test set is unlabelled and will be used for
demonstrating model inference. An independent labelled
test set will be established from the available labelled data.

### Damage Classes

| Class ID | Class Name |
|---:|---|
| 0 | Front-windscreen-damage |
| 1 | Headlight-damage |
| 2 | Rear-windscreen-Damage |
| 3 | Runningboard-Damage |
| 4 | Sidemirror-Damage |
| 5 | Taillight-Damage |
| 6 | bonnet-dent |
| 7 | boot-dent |
| 8 | doorouter-dent |
| 9 | fender-dent |
| 10 | front-bumper-dent |
| 11 | quaterpanel-dent |
| 12 | rear-bumper-dent |
| 13 | roof-dent |

### Annotation Format

Annotations are provided in YOLO format, with one row per
annotated damage region:

```text
class_id x_center y_center width height
```

Bounding box coordinates are normalized relative to the
image dimensions. Individual images may contain multiple
damage regions belonging to different classes.

## Project Objectives

### Phase I – Data Preparation

- [x] Project setup and environment configuration
- [x] Data acquisition and annotation indexing
- [ ] Exploratory data analysis
- [ ] Data cleaning and leakage detection
- [ ] Data preprocessing and augmentation

### Phase II – Machine Learning and Experimentation

- [ ] Object detection fundamentals
- [ ] Baseline object detection model
- [ ] Transfer learning and fine-tuning
- [ ] Model evaluation and error analysis
- [ ] Experiment tracking with MLflow
- [ ] Model comparison and hyperparameter optimization

### Phase III – Model Selection and Deployment

- [ ] Model selection and registration
- [ ] Standalone inference pipeline
- [ ] API development with FastAPI
- [ ] Automated testing with pytest

### Phase IV – Software Engineering and Production

- [ ] Containerization with Docker
- [ ] Continuous integration with GitHub Actions
- [ ] Final documentation and reproducibility

## Model Evaluation

Model performance will be assessed using standard object
detection metrics, including:

- Intersection over Union (IoU)
- Mean Average Precision at IoU 0.5 (mAP@50)
- Mean Average Precision across IoU thresholds (mAP@50-95)
- Per-class precision and recall
- Precision-recall curves
- Inference latency

Particular attention will be paid to class imbalance,
missed detections, incorrect classifications and inaccurate
bounding box localization.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| Conda | Environment management |
| Git and GitHub | Version control and collaboration |
| NumPy and Pandas | Data manipulation and analysis |
| Pillow | Image processing |
| Matplotlib | Data and results visualization |
| PyYAML | Configuration and metadata parsing |
| scikit-learn | Data analysis and evaluation |
| PyTorch | Deep learning |
| Ultralytics YOLO | Object detection |
| MLflow | Experiment tracking and model management |
| FastAPI | Model serving |
| pytest | Automated testing |
| Docker | Containerized deployment |
| GitHub Actions | Continuous integration |

## Environment Setup

Create the Conda environment:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate car-damage
```

## Data Setup

Download the dataset from Kaggle and extract it into
`data/raw/`.

The original dataset should remain unmodified. Processed
data and derived metadata should be stored in
`data/processed/`.

The dataset is excluded from version control and must be
downloaded independently by each collaborator.

## Project Structure

```text
car-damage-mlops/
├── data/
│   ├── raw/
│   │   ├── train/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   ├── valid/
│   │   │   ├── images/
│   │   │   └── labels/
│   │   ├── test/
│   │   │   └── images/
│   │   ├── data.yaml
│   │   └── sample_submission.csv
│   └── processed/
├── notebooks/
├── src/
│   └── car_damage/
│       ├── __init__.py
│       ├── data.py
│       └── plots.py
├── configs/
├── tests/
├── .gitignore
├── README.md
└── environment.yml
```

The project structure will be extended as additional
components are implemented.

## Known Challenges

- Class imbalance across damage categories
- Multiple damage regions within individual images
- Potential annotation errors and inconsistencies
- Potential data leakage through duplicate images
- Variation in image quality, lighting and viewing angles
- Generalization to real-world insurance claim photographs
- Absence of ground-truth annotations for the original test set
- Absence of undamaged vehicles in the labelled dataset

## Potential Extensions

- Comparison of different object detection architectures
- Hyperparameter optimization
- Model confidence calibration
- Damage segmentation
- Damage severity estimation
- Aggregation of predictions from multiple vehicle photographs
- Model monitoring and automated retraining

## Project Status

Under active development as a collaborative learning project
focused on practical machine learning, computer vision,
software engineering and MLOps.