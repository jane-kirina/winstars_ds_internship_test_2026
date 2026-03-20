import argparse

import torch

from inference import extract_animal, load_ner_model
from image_classifier.inference import load_image_model, predict_image


def run_pipeline(text, image_path, ner_model, ner_tokenizer, ner_id2label,
                 image_model, image_transform, id2class, device):
    pred_animal_text = extract_animal(text, ner_model, ner_tokenizer, ner_id2label)
    pred_animal_image = predict_image(image_path, image_model, image_transform, id2class, device)

    result = pred_animal_text == pred_animal_image

    return {
        'text_animal': pred_animal_text,
        'image_animal': pred_animal_image,
        'match': result
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Run full pipeline: text + image -> boolean match')
    parser.add_argument('--text', type=str, required=True)
    parser.add_argument('--image_path', type=str, required=True)
    parser.add_argument('--ner_model_dir', type=str, default='artifacts/ner/final_model')
    parser.add_argument('--image_model_path', type=str, default='artifacts/image_classifier/resnet18_animal_classifier.pth')
    parser.add_argument('--class_map_path', type=str, default='artifacts/image_classifier/id2class.json')
    return parser.parse_args()


def main(args=None):
    if args is None:
        args = parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ner_model, ner_tokenizer, ner_id2label = load_ner_model(args.ner_model_dir)
    image_model, image_transform, id2class = load_image_model(
        args.image_model_path,
        args.class_map_path,
        device
    )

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

    print(f"Text animal: {result['text_animal']}")
    print(f"Image animal: {result['image_animal']}")
    print(f"Match: {result['match']}")


if __name__ == '__main__':
    main()
