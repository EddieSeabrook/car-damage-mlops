# Car Damage Classification – End-to-End ML Pipeline

## Project Overview

This project develops an end-to-end machine learning pipeline
for detecting vehicle damage from photographs.

The initial objective is to perform binary image classification,
distinguishing between damaged and undamaged vehicles.

Beyond model development, the project explores experiment
tracking, model management, API development, automated testing
and containerized deployment.

## Business Motivation

Automated vehicle damage classification could support insurance
claim processing by reducing manual inspection requirements,
processing time and operational costs.

Particular emphasis is placed on minimizing false negatives,
where damaged vehicles are incorrectly classified as undamaged.

## Dataset

The project uses the Car Damage Detection dataset from Kaggle:

https://www.kaggle.com/datasets/anujms/car-damage-detection

The initial classification task uses the `data1a` subset,
which contains two classes:

- Damaged vehicles
- Undamaged vehicles

Download and extract the dataset into `data/raw/`.

## Project Objectives

- [ ] Exploratory data analysis
- [ ] Data cleaning and preprocessing
- [ ] Baseline model development
- [ ] Transfer learning with ResNet18
- [ ] Model comparison with EfficientNet-B0
- [ ] Model evaluation and error analysis
- [ ] Experiment tracking with MLflow
- [ ] Model registration and selection
- [ ] API development with FastAPI
- [ ] Automated testing with pytest
- [ ] Containerization with Docker
- [ ] Continuous integration with GitHub Actions

## Technologies

- Python
- NumPy and Pandas
- Matplotlib
- scikit-learn
- PyTorch and Torchvision
- MLflow
- FastAPI
- pytest
- Docker
- Git and GitHub

## Environment Setup

Create the Conda environment:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate car-damage
```

## Project Structure

```text
car-damage-mlops/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   └── car_damage/
├── configs/
├── tests/
├── .gitignore
├── README.md
└── environment.yml
```

## Project Status

Under development.