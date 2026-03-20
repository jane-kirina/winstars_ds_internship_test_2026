import argparse
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import torch

from inference import load_ner_model
from image_classifier.inference import load_image_model
from pipeline import run_pipeline


def import_optional(module_name):
    try:
        return import_module(module_name)
    except ModuleNotFoundError:
        return None


def resolve_train_modules():
    ner_train_module = import_optional('ner.train')
    image_train_module = import_optional('image_classifier.train')

    if image_train_module is None:
        image_train_module = import_optional('train')

    return ner_train_module, image_train_module


def train_ner_if_needed(args, ner_train_module):
    ner_model_dir = Path(args.ner_output_dir) / 'final_model'

    if ner_model_dir.exists() and not args.run_training:
        return ner_model_dir

    if not ner_model_dir.exists() and not args.run_training:
        raise FileNotFoundError(
            f'NER model was not found: {ner_model_dir}. '
            'Train it first or run main.py with --run_training.'
        )

    if ner_train_module is None:
        raise ModuleNotFoundError(
            'NER training module was not found. Expected ner/train.py in the project.'
        )

    print('Training NER model...')
    ner_train_args = SimpleNamespace(
        data_img_dir=args.data_img_dir,
        output_dir=args.ner_output_dir,
        n_samples=args.n_samples,
        test_size=args.test_size,
        seed=args.seed,
        model_name=args.ner_model_name,
        learning_rate=args.ner_learning_rate,
        batch_size=args.ner_batch_size,
        num_epochs=args.ner_num_epochs
    )
    ner_train_module.main(ner_train_args)

    return ner_model_dir


def train_image_model_if_needed(args, image_train_module):
    image_model_path = Path(args.image_output_dir) / 'resnet18_animal_classifier.pth'
    class_map_path = Path(args.image_output_dir) / 'id2class.json'

    if image_model_path.exists() and class_map_path.exists() and not args.run_training:
        return image_model_path, class_map_path

    if (not image_model_path.exists() or not class_map_path.exists()) and not args.run_training:
        raise FileNotFoundError(
            f'Image model files were not found: {image_model_path} and/or {class_map_path}. '
            'Train them first or run main.py with --run_training.'
        )

    if image_train_module is None:
        raise ModuleNotFoundError(
            'Image training module was not found. Expected image_classifier/train.py or train.py in the project.'
        )

    print('Training Image Classification model...')
    image_train_args = SimpleNamespace(
        data_img_dir=args.data_img_dir,
        output_dir=args.image_output_dir,
        test_size=args.test_size,
        seed=args.seed,
        num_epochs=args.image_num_epochs,
        batch_size=args.image_batch_size,
        learning_rate=args.image_learning_rate
    )
    image_train_module.main(image_train_args)

    return image_model_path, class_map_path


def parse_args():
    parser = argparse.ArgumentParser(
        description='Main script for full task flow: optional training + pipeline inference'
    )

    parser.add_argument('--text', type=str, required=True)
    parser.add_argument('--image_path', type=str, required=True)
    parser.add_argument('--data_img_dir', type=str, default='data/raw-img')

    parser.add_argument('--run_training', action='store_true')

    parser.add_argument('--ner_output_dir', type=str, default='artifacts/ner')
    parser.add_argument('--image_output_dir', type=str, default='artifacts/image_classifier')

    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--n_samples', type=int, default=1000)
    parser.add_argument('--ner_model_name', type=str, default='distilbert-base-uncased')
    parser.add_argument('--ner_learning_rate', type=float, default=2e-5)
    parser.add_argument('--ner_batch_size', type=int, default=16)
    parser.add_argument('--ner_num_epochs', type=int, default=3)

    parser.add_argument('--image_learning_rate', type=float, default=1e-3)
    parser.add_argument('--image_batch_size', type=int, default=32)
    parser.add_argument('--image_num_epochs', type=int, default=3)

    return parser.parse_args()


def main(args=None):
    if args is None:
        args = parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ner_train_module, image_train_module = resolve_train_modules()

    ner_model_dir = train_ner_if_needed(args, ner_train_module)
    image_model_path, class_map_path = train_image_model_if_needed(args, image_train_module)

    print('Loading trained models...')
    ner_model, ner_tokenizer, ner_id2label = load_ner_model(str(ner_model_dir))
    image_model, image_transform, id2class = load_image_model(
        str(image_model_path),
        str(class_map_path),
        device
    )

    print('Running full pipeline...')
    result = run_pipeline(
        text=args.text,
        image_path=args.image_path,
        ner_model=ner_model,
        ner_tokenizer=ner_tokenizer,
        ner_id2label=ner_id2label,
        image_model=image_model,
        image_transform=image_transform,
        id2class=id2class,
        device=device
    )

    print('-' * 50)
    print(f'Text: {args.text}')
    print(f'Image path: {args.image_path}')
    print(f"Text animal: {result['text_animal']}")
    print(f"Image animal: {result['image_animal']}")
    print(f"Final result: {result['match']}")
    print('-' * 50)


if __name__ == '__main__':
    main()
