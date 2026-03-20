import argparse
import json

from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms


def load_class_map(class_map_path):
    with open(class_map_path, 'r', encoding='utf-8') as f:
        id2class = json.load(f)

    return {int(k): v for k, v in id2class.items()}


def load_image_model(model_path, class_map_path, device):
    id2class = load_class_map(class_map_path)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(id2class))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    valid_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    return model, valid_transform, id2class


def predict_image(image_path, model, transform, id2class, device):
    '''
    - accept image path
    - open image
    - apply transform
    - run through model
    - return predicted class name
    '''
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)

    pred_idx = outputs.argmax(dim=1).item()

    return id2class[pred_idx]


def parse_args():
    parser = argparse.ArgumentParser(description='Run image classifier inference for animal prediction')
    parser.add_argument('--model_path', type=str, default='artifacts/image_classifier/resnet18_animal_classifier.pth')
    parser.add_argument('--class_map_path', type=str, default='artifacts/image_classifier/id2class.json')
    parser.add_argument('--image_path', type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model, transform, id2class = load_image_model(
        model_path=args.model_path,
        class_map_path=args.class_map_path,
        device=device
    )

    pred_class = predict_image(
        image_path=args.image_path,
        model=model,
        transform=transform,
        id2class=id2class,
        device=device
    )

    print(pred_class)


if __name__ == '__main__':
    main()
