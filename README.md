# Variable GAN 

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Model-GAN-0A66C2)
![Domain](https://img.shields.io/badge/Domain-Meteorological%20%26%20Climate%20ML-2E8B57)

A **PyTorch Generative Adversarial Network (GAN)** project designed for modeling and generating atmospheric/meteorological variables across spatial or feature grids.

## Overview
Multi-variable meteorological data involves complex relationships across atmospheric fields and spatial dimensions. This repository implements a GAN workflow in PyTorch to train generator and discriminator networks, evaluate generated outputs, and visualize variable behavior.

## Key Features
- **Adversarial Training Pipeline:** Trains Generator and Discriminator networks in PyTorch to model target variable distributions and spatial patterns.
- **Configurable Experiment Setup:** Supports adjusting training hyperparameters, loss terms, and input/output paths cleanly.
- **Evaluation & Visualization:** Generates comparison plots and diagnostic outputs to inspect convergence and variable fidelity.

## Tech Stack
- **Language:** Python
- **Deep Learning:** PyTorch
- **Data & Scientific Computing:** NumPy, Pandas, SciPy *(as applicable)*
- **Visualization:** Matplotlib

## Dataset & Weights Notes
Large raw datasets and trained model checkpoints are excluded when exceeding GitHub's 25 MB file size limit. Place required data files locally and update paths in your configuration or script before running.

## Quick Start

1. **Clone the repository**
   git clone [https://github.com/Arishta06/variable-gan.git](https://github.com/Arishta06/variable-gan.git)
   cd variable-gan
   
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt

3. **Prepare data and train**
   ```bash
    python check_variables.py
    python prepare_data.py
    python train_gan.py

4. **For multivariate experiments:**
   ```bash
    python prepare_multivariate.py
    python train_multivariate_gan.py
    python evaluate_gan.py
    python test_multivariate_gan.py

   
Developed by Arishta Jaiswal (Arishta06) as part of a Python and PyTorch machine learning portfolio.
