import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoModelForTokenClassification
from transformers import AutoTokenizer
from transformers import DataCollatorForTokenClassification
from transformers import Trainer
from transformers import TrainingArguments

LABEL2ID = {
    'O': 0,
    'B-ANIMAL': 1
}

ID2LABEL = {v: k for k, v in LABEL2ID.items()}


TEMPLATES = [
    'There is a {} in the picture',
    'I see a {}',
    'This looks like a {}',
    'The image shows a {}',
    'It is a {}'
]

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

# generate sythetic daat

def generate_data(animals, templates, n=1000):
    data = []

    for _ in range(n):
        animal = random.choice(animals)
        template = random.choice(templates)

        text = template.format(animal)

        tokens = text.split()
        labels = ['O'] * len(tokens)

        for i, token in enumerate(tokens):
            if token.lower() == animal:
                labels[i] = 'B-ANIMAL'

        data.append({
            'text': text,
            'tokens': tokens,
            'labels': labels
        })

    return data

def build_ner_dataframe(data_img_dir, templates, n_samples):
    image_df = create_image_dataframe(data_img_dir)
    animals = sorted(image_df['label'].unique().tolist())

    ner_data = generate_data(animals, templates, n=n_samples)
    ner_df = pd.DataFrame(ner_data)

    ner_df['label_ids'] = ner_df['labels'].apply(
        lambda labels: [LABEL2ID[label] for label in labels]
    )

    return ner_df

def tokenize_and_align_labels(examples, tokenizer):
    tokenized_inputs = tokenizer(
        examples['tokens'],
        truncation=True,
        is_split_into_words=True
    )

    all_labels = []

    for i, labels in enumerate(examples['label_ids']):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        aligned_labels = []
        previous_word_id = None

        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(-100)
            elif word_id != previous_word_id:
                aligned_labels.append(labels[word_id])
            else:
                aligned_labels.append(-100)

            previous_word_id = word_id

        all_labels.append(aligned_labels)

    tokenized_inputs['labels'] = all_labels
    return tokenized_inputs

def prepare_dataset_split(ner_df, tokenizer, test_size=0.2, random_state=42):
    train_df, valid_df = train_test_split(
        ner_df,
        test_size=test_size,
        random_state=random_state
    )

    train_dataset = Dataset.from_pandas(train_df[['tokens', 'label_ids']])
    valid_dataset = Dataset.from_pandas(valid_df[['tokens', 'label_ids']])

    train_dataset = train_dataset.map(
        lambda examples: tokenize_and_align_labels(examples, tokenizer),
        batched=True
    )
    valid_dataset = valid_dataset.map(
        lambda examples: tokenize_and_align_labels(examples, tokenizer),
        batched=True
    )

    train_dataset = train_dataset.remove_columns(
        [c for c in train_dataset.column_names if c in ['tokens', 'label_ids', '__index_level_0__']]
    )

    valid_dataset = valid_dataset.remove_columns(
        [c for c in valid_dataset.column_names if c in ['tokens', 'label_ids', '__index_level_0__']]
    )

    return train_dataset, valid_dataset

def compute_token_accuracy(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=2)

    valid_preds = []
    valid_labels = []

    for pred_row, label_row in zip(predictions, labels):
        for pred_id, label_id in zip(pred_row, label_row):
            if label_id != -100:
                valid_preds.append(pred_id)
                valid_labels.append(label_id)

    accuracy = np.mean(np.array(valid_preds) == np.array(valid_labels))
    return {'token_accuracy': float(accuracy)}

def parse_args():
    parser = argparse.ArgumentParser(description='Train NER model for animal extraction')
    parser.add_argument('--data_img_dir', type=str, default='data/raw-img')
    parser.add_argument('--model_name', type=str, default='distilbert-base-uncased')
    parser.add_argument('--output_dir', type=str, default='artifacts/ner')
    parser.add_argument('--n_samples', type=int, default=1000)
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--random_state', type=int, default=42)
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--train_batch_size', type=int, default=16)
    parser.add_argument('--eval_batch_size', type=int, default=16)
    parser.add_argument('--num_train_epochs', type=int, default=3)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    return parser.parse_args()

def main():
    args = parse_args()

    random.seed(args.random_state)
    np.random.seed(args.random_state)

    output_dir = Path(args.output_dir)
    checkpoints_dir = output_dir / 'checkpoints'
    final_model_dir = output_dir / 'final_model'

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    final_model_dir.mkdir(parents=True, exist_ok=True)

    ner_df = build_ner_dataframe(
        data_img_dir=args.data_img_dir,
        templates=TEMPLATES,
        n_samples=args.n_samples
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_dataset, valid_dataset = prepare_dataset_split(
        ner_df=ner_df,
        tokenizer=tokenizer,
        test_size=args.test_size,
        random_state=args.random_state
    )

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        evaluation_strategy='epoch',
        save_strategy='epoch',
        logging_strategy='epoch',
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model='token_accuracy',
        greater_is_better=True,
        report_to='none'
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_token_accuracy
    )

    trainer.train()

    metrics = trainer.evaluate()
    print(metrics)

    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    print(f'Model saved to: {final_model_dir}')


if __name__ == '__main__':
    main()
