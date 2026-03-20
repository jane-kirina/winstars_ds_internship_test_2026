# # Random Forest
# clf = MnistClassifier('rf')

# clf.train(X_train_flat, y_train)
# rf_preds = clf.predict(X_test_flat)
# print(f'MnistClassifier Random Forest - Accuracy: {accuracy_score(y_test, rf_preds)}')

# # Neural Network
# clf = MnistClassifier('nn')

# clf.train(X_train_flat, y_train)
# nn_preds = clf.predict(X_test_flat)
# print(f'MnistClassifier Neural Network - Accuracy: {accuracy_score(y_test, nn_preds)}')

# # CNN
# clf = MnistClassifier('cnn')

# clf.train(X_train_flat, y_train, X_cnn=X_train_cnn)
# cnn_preds = clf.predict(X_test_flat, X_cnn=X_test_cnn)
# print(f'MnistClassifier CNN - Accuracy: {accuracy_score(y_test, cnn_preds)}')

from pathlib import Path

import numpy as np
import pandas as pd
import utils.preprocessing as prep
import utils.train_evaluation as eval


def main():
    '''
    Main entry point for training and comparing all models
    '''
    np.random.seed(42)

    # Get data
    BASE_DIR = Path(__file__).resolve().parent
    DATA_DIR = BASE_DIR / 'data'
    MODELS_DIR = BASE_DIR / 'saved_models'
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / 'mnist_train.csv')
    test_df = pd.read_csv(DATA_DIR  / 'mnist_test.csv')

    data = prep.preprocess_mnist_from_df(train_df, test_df)

    # Train models
    model_paths = prep.get_model_paths(MODELS_DIR)

    results = [
        eval.train_and_evaluate(data, algorithm, model_paths[algorithm])
        for algorithm in ['rf', 'nn', 'cnn']
    ]
    
    results_df = pd.DataFrame(results).sort_values(by='accuracy', ascending=False)

    # Model comparison
    print(f'\n{'=' * 70}')
    print('Model comparison:')
    print(results_df.to_string(index=False))

    results_df.to_csv('task_1_image_classification/model_comparison.csv', index=False)
    print('Saved comparison table to model_comparison.csv')


if __name__ == '__main__':
    main()