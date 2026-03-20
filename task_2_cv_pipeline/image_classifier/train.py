import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


def create_image_dataframe(data_dir):
    records = []

    for class_dir in Path(data_dir).iterdir():
        if class_dir.is_dir():
            label = class_dir.name

            for img_path in class_dir.iterdir():
                if img_path.is_file():
                    records.append({
                        'label': label,
                        'image_path': str(img_path)
                    })

    df = pd.DataFrame(records)
    return df


class AnimalImageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True).copy()
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def _load_sample(self, idx):
        row = self.df.iloc[int(idx)]

        image_path = str(row['image_path'])
        label_id = int(row['label_id'])

        image = Image.open(image_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label_id

    def __getitem__(self, idx):
        if isinstance(idx, (list, tuple, np.ndarray)):
            return [self._load_sample(i) for i in idx]
        return self._load_sample(idx)

    def __getitems__(self, indices):
        return [self._load_sample(i) for i in indices]


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(dataloader), correct / total


def validate_one_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(dataloader), correct / total


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    image_df = create_image_dataframe(args.data_img_dir)

    train_img_df, valid_img_df = train_test_split(
        image_df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=image_df['label']
    )

    class_names = sorted(image_df['label'].unique().tolist())

    class2id = {label: idx for idx, label in enumerate(class_names)}
    id2class = {idx: label for label, idx in class2id.items()}

    train_img_df['label_id'] = train_img_df['label'].map(class2id)
    valid_img_df['label_id'] = valid_img_df['label'].map(class2id)

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ])

    valid_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    train_dataset_img = AnimalImageDataset(train_img_df, transform=train_transform)
    valid_dataset_img = AnimalImageDataset(valid_img_df, transform=valid_transform)

    train_loader = DataLoader(train_dataset_img, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset_img, batch_size=args.batch_size, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = models.resnet18(weights='DEFAULT')
    model.fc = nn.Linear(model.fc.in_features, len(class2id))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    for epoch in range(args.num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        valid_loss, valid_acc = validate_one_epoch(model, valid_loader, criterion, device)

        print(f'Epoch {epoch + 1}/{args.num_epochs}')
        print(f'Train loss: {train_loss:.4f}, Train acc: {train_acc:.4f}')
        print(f'Valid loss: {valid_loss:.4f}, Valid acc: {valid_acc:.4f}')
        print('-' * 50)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    weights_path = output_dir / 'resnet18_animal_classifier.pth'
    class_map_path = output_dir / 'id2class.json'

    torch.save(model.state_dict(), weights_path)
    with open(class_map_path, 'w', encoding='utf-8') as f:
        json.dump(id2class, f, ensure_ascii=False, indent=2)

    print(f'Model saved to: {weights_path}')
    print(f'Class mapping saved to: {class_map_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train image classification model for animal prediction')
    parser.add_argument('--data_img_dir', type=str, default='data/raw-img')
    parser.add_argument('--output_dir', type=str, default='artifacts/image_classifier')
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    main(parser.parse_args())
