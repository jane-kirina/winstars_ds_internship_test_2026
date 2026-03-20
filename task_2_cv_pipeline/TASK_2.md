# Task 1 (MNIST + OOP)

- Find dataset (animals, 10+ classes):
  - extracts animal from text (NER)
- predicts animal from image (CV)
- train:
  - NER (transformer-based)
  - Image classifier
- Build pipeline (text + image -> boolean)

## Time breakdown

Due to time constraints, having a plan is essential:
- [x] prep folders, docs and structure - 10-30 mins
- [x] find dataset - 30-60 mins
- [x] Train image model - 2–4 hr
- [x] NER model (transformer) - 2–4h
- [x] Pipeline logic - 1–2h
- [x] Move to seperate py files - 30 mins
- [ ] Debugging - 1–2h

## Overview
Dataset options:
- Kaggle (easy)
- Custom dataset (cool but time-consuming task)

Due to time limitation, a ready-made database has been selected for the task - [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10):
- 10 classes
- Already labeled
- Clean structure
- No annotation needed

*GitHub does not allow normal Git pushes with files over 100 MB, so the repo doesn't contain original dataset*

## Original text
In this task, you will work on building your ML pipeline that consists of 2 models responsible for totally different tasks. The main goal is to understand what the user is asking (NLP) and check if he is correct or not (Computer Vision).

You will need to:
- find or collect an animal classification/detection dataset that contains at least 10 classes of animals.
- train NER model for extracting animal titles from the text. Please use some transformer-based model (not LLM).
- Train the animal classification model on your dataset.
- Build a pipeline that takes as inputs the text message and the image.

In general, the flow should be the following:
1. The user provides a text similar to “There is a cow in the picture.” and an image that contains any animal.
1. Your pipeline should decide if it is true or not and provide a boolean value as the output. You should take care that the text input will not be the same as in the example, and the user can ask it in a different way.