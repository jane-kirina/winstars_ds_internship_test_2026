# Task 1 (MNIST + OOP)

- Find dataset (animals, 10+ classes)
- train:
  - NER (transformer-based)
  - Image classifier
- Build pipeline (text + image -> boolean)

## Time breakdown

Due to time constraints, having a plan is essential:
- [ ] prep folders, docs and structure - 10-30 mins
- [ ] find dataset - 30-60 mins
- [ ] Train image model - 2–4 hr
- [ ] NER model (transformer) - 2–4h
- [ ] Pipeline logic - 1–2h
- [ ] Move to seperate py files - 30 mins
- [ ] Debugging - 1–2h

## Overview
Dataset:
- In progress


## Original text
In this task, you will work on building your ML pipeline that consists of 2 models responsible for totally different tasks. The main goal is to understand what the user is asking (NLP) and check if he is correct or not (Computer Vision).

You will need to:
- find or collect an animal classification/detection dataset that contains at least 10
classes of animals.
- train NER model for extracting animal titles from the text. Please use some transformer-based model (not LLM).
- Train the animal classification model on your dataset.
- Build a pipeline that takes as inputs the text message and the image.

In general, the flow should be the following:
1. The user provides a text similar to “There is a cow in the picture.” and an image that contains any animal.
1. Your pipeline should decide if it is true or not and provide a boolean value as the output. You should take care that the text input will not be the same as in the example, and the user can ask it in a different way.