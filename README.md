# Winstars AI DS Internship Test
This repository contains solutions for the Winstars AI Data Science internship test taska

The project covers:
- Machine Learning
- Computer Vision
- NLP
- OOP
- pipeline design

The main problem was time limitation(~ 13 hours for both tasks), therefore the priority was:
- Clean OOP
- Working models
- Nice & clean notebook
- 
# Project Overview

## Task 1 — Image Classification (MNIST + OOP)
- Build 3 classification models:
    - Random Forest
    - Feed-forward Neural Network
    - Convolutional Neural Network
- Implement a unified interface + OOP design
- Compare model performance

**Architecture**
- MnistClassifierInterface -> common API
- 3 model classes (RF, NN, CNN)
- MnistClassifier -> wrapper (single entry point)

## Task 2 — Multimodal Pipeline (NER + CV)
- Build:
    - NER model -> extract animal from text
    - Image classifier -> detect animal in image
- Combine both into a pipeline:
    - text + image -> True / False
    - "There is a dog" + dog image -> True

**Architecture**

Models
    - NER: DistilBERT (transformer-based)
    - Image classifier: ResNet18 (PyTorch)

Pipeline Logic
1. Extract animal from text
2. Predict animal from image
3. Compare results


# Datasets
- Task 1: [OpenML MNIST dataset](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)
- Task 2: [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10):
MNIST (Task 1)

*Datasets are not included due to size limitations in GitHub*

# Limitations
- Synthetic dataset for NER
- Single-entity extraction (one animal)
- Simple comparison logic (exact match)
- No confidence thresholds
- **Time constraint**. The entire project was completed in approximately 13 hours, which affected:
    - depth of hyperparameter tuning
    - dataset size and quality (especially for NER)
    - overall model optimization
- **Hardware limitations**. Training was performed on a local machine without strong GPU support, which means:
    - limited ability to train large models
    - reduced number of training epochs(only 2)
    - Task 2 models (NER + CV) could not be fully trained and optimized together