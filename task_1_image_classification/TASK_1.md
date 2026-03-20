# Task 1 (MNIST + OOP)

- 3 models: RF, NN, CNN
- Interface + OOP structure
- Wrapper class

## Time breakdown
Due to time constraints, having a plan is essential:
- [x] prep folders, docs and structure - 10-30 mins
- [x] get dataset MNIST + preprocessing - 30 mins
- [x] RF - 30–60 min
- [x] NN - 1–2h
- [x] CNN - 1.5–2h
- [x] OOP structure - 1–2h
- [x] Move to seperate py files - 30 mins
- [x] Write clean README

*Time spend: ~3 hours*

## Overview
Dataset:
- [OpenML MNIST dataset](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)

*GitHub does not allow normal Git pushes with files over 100 MB, so the repo doesn't contain original dataset*

Models:
- scikit-learn for Random Forest
- tensorflow / keras for NN and CNN

## Key Ideas
All models:
- implement the same interface (train, predict)
- are hidden behind a single wrapper (MnistClassifier)
- can be used interchangeably

## Project Structure
task_1_image_classification
- data
    - mnist_train.csv
    - mnist_test.csv
- mnist_classifier
    - interface.py
    - mnist_classifier.py
- models
    - rf_model.py
    - nn_model.py
    - cnn_model.py
- utils
    - preprocessing.py
    - train_evaluation.py
    - ModelPersistence.py
- main.py
- task_1.ipynb

### Utilities
- preprocessing.py:
    - normalization [0,1]
    - flattening for RF/NN
    - reshape for CNN
- train_evaluation.py:
    - training
    - prediction
    - accuracy calculation
    - model saving
- ModelPersistence.py
    - saving/loading models

## Output
- console comparison table
- model_comparison.csv
- saved models in saved_models
    - rf_model.pkl
    - nn_model.keras
    - cnn_model.keras

Results after learning:

| algorithm | accuracy |
| --------- | -------- |
| cnn       | 0.98     |
| nn        | 0.95     |
| rf        | 0.92     |


### Architecture
- `MnistClassifierInterface` - Abstract interface with:
    - train(X_train, y_train)
    - predict(X)
- `RandomForestMnistClassifier` scikit-learn - implements the interface
- `FeedForwardMnistClassifier` tensorflow / keras- implements the interface
- `CnnMnistClassifier` tensorflow / keras- implements the interface
- `MnistClassifier` -a wrapper/facade class that accepts algorithm in {'rf', 'nn', 'cnn'} and internally creates the correct model, while exposing the same public API for all algorithms
- `task_1.ipynb` - notebook with explorations

## Original text
In this task, you need to use a publicly available simple MNIST dataset and build 3 classification models around it. It should be the following models:

1) Random Forest;
2) Feed-Forward Neural Network;
3) Convolutional Neural Network;

Each model should be a separate class that implements MnistClassifierInterface with 2 abstract methods - train and predict. Finally, each of your three models should be hidden under another MnistClassifier class. MnistClassifer takes an algorithm as an input parameter. Possible values for the algorithm are: cnn, rf, and nn for the three models described above.

The solution should contain:
- Interface for models called MnistClassifierInterface.
- 3 classes (1 for each model) that implement MnistClassifierInterface.
- MnistClassifier, which takes as an input parameter the name of the algorithm and provides predictions with exactly the same structure (inputs and outputs) not depending on the selected algorithm.