import argparse

import torch
from transformers import AutoModelForTokenClassification
from transformers import AutoTokenizer


def normalize_id2label(id2label):
    first_key = next(iter(id2label.keys()))

    if isinstance(first_key, str):
        return {int(k): v for k, v in id2label.items()}

    return id2label


def load_ner_model(model_dir):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    model.eval()

    id2label = normalize_id2label(model.config.id2label)

    return model, tokenizer, id2label


def extract_animal(text, model, tokenizer, id2label):
    '''
    - accept text
    - tokenize
    - run through model
    - take the predicted labels
    - return animal string or None
    '''
    inputs = tokenizer(text, return_tensors='pt', truncation=True)

    with torch.no_grad():
        outputs = model(**inputs)

    preds = outputs.logits.argmax(dim=-1)[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    animal_tokens = []

    for token, pred in zip(tokens, preds):
        label = id2label[pred]

        if label == 'B-ANIMAL':
            if token not in ['[CLS]', '[SEP]', '[PAD]'] and not token.startswith('##'):
                animal_tokens.append(token)

    return animal_tokens[0] if animal_tokens else None


def parse_args():
    parser = argparse.ArgumentParser(description='Run NER inference for animal extraction')
    parser.add_argument('--model_dir', type=str, default='artifacts/ner/final_model')
    parser.add_argument('--text', type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()

    model, tokenizer, id2label = load_ner_model(args.model_dir)

    animal = extract_animal(
        text=args.text,
        model=model,
        tokenizer=tokenizer,
        id2label=id2label
    )

    print(animal)


if __name__ == '__main__':
    main()
