from mnist_classifier.mnist_classifier import MnistClassifier
from sklearn.metrics import accuracy_score
import utils.preprocessing as prep

def train_and_evaluate(data, algorithm, model_path):
    clf = MnistClassifier(algorithm, **prep.get_model_kwargs(algorithm))

    clf.train(
        X_flat=data['X_train_flat'],
        y_train=data['y_train'],
        X_cnn=data['X_train_cnn']
    )

    preds = clf.predict(
        X_flat=data['X_test_flat'],
        X_cnn=data['X_test_cnn']
    )

    accuracy = accuracy_score(data['y_test'], preds)

    clf.save(model_path)

    return {
        'algorithm': algorithm,
        'accuracy': round(accuracy, 4),
        'model_path': str(model_path.name)
    }