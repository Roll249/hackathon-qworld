# Quantum-Augmented Spatio-Temporal Point Process for Dengue Forecasting in Southeast Asia

**Quantum-Enhanced Data Augmentation for Dengue Fever Prediction in Southeast Asia using Spatio-Temporal Point Process Models**

## Overview

This project investigates whether quantum generative models can produce more diverse and realistic synthetic dengue fever event sequences than classical augmentation methods, thereby improving the accuracy of spatio-temporal point process (STPP) forecasting models.

## Research Question

> Can quantum generative models produce more diverse and realistic synthetic dengue fever data that better preserves spatio-temporal structure compared to classical augmentation methods, thereby improving outbreak prediction accuracy?

## Architecture

```mermaid
flowchart LR
    A["Dengue Surveillance Data<br/>8 countries, 1993-2022"] --> B[Data Pipeline]
    B --> C["STPP Events<br/>(lat, lon, time, cases)"]
    C --> D[Train/Val/Test Split]
    D --> E1[No Augmentation]
    D --> E2[SOP Augmentation]
    D --> E3[Quantum Augmentation]
    E1 --> F[CNN-LSTM]
    E1 --> G[Hawkes Process]
    E1 --> H[NEST Model]
    E2 --> F & G & H
    E3 --> F & G & H
    F & G & H --> I[Evaluation & Comparison]
    I --> J[RMSE, MAE, K-function, L-function]
```

## Pipeline

### Stage 1: Extended EDA
- Spatial autocorrelation (Moran's I)
- K-function and L-function analysis
- Seasonal decomposition
- Outbreak detection

### Stage 2: Data Pipeline
- Convert admin1-month aggregates to point events
- Geocode centroids for each region
- Create spatial grid for CNN input

### Stage 3: Baseline Models
- CNN-LSTM with spatial attention
- Multi-dimensional Hawkes Process
- Neural Spatio-Temporal Point Process (NEST-style)

### Stage 4: SOP Augmentation
- Second-Order Preserving permutations
- Validates K/L function preservation
- Baseline augmentation method

### Stage 5: Quantum Augmentation
- Quantum Born Machine (QBM)
- Variational Quantum Circuit Generator
- Hybrid Latent Style-Based QGAN
- Statistical validation (K/L function)

### Stage 6: Integrated Training
- Retrain all models with augmented data
- Compare: no aug vs SOP vs quantum
- Hyperparameter optimization (Optuna)

### Stage 7: Evaluation
- Forecasting metrics (RMSE, MAE, MAPE, R2)
- Point process quality (K-function, L-function, g(r))
- Statistical significance tests

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Run full pipeline
cd notebooks
jupyter notebook

# Or run scripts directly
python src/models/train_cnn_lstm.py --config configs/config.yaml
python src/augmentation/quantum_augment.py --config configs/config.yaml
```

## Data

- Source: TYCHO (Treating Infectious Diseases in the Changing World) dataset
- Coverage: 8 Southeast Asian countries
- Temporal: 1993-2022 (monthly)
- Spatial: Admin1 level (~233 provinces)
- Total cases: ~20.7 million

## Key Results

See `docs/SYNTHESIS.md` for complete results and analysis.
