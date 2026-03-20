
from sklearn.ensemble import RandomForestClassifier
from mnist_classifier.interface import MnistClassifierInterface
from utils.ModelPersistence import ModelPersistence

class RandomForestMnistClassifier(MnistClassifierInterface, ModelPersistence):
    def __init__(self, n_estimators=100, random_state=42):
        '''
        Random Forest classifier for MNIST
        Uses flattened input of shape (784,)
        '''
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        )

    def train(self, X_train, y_train):
        print('Training Random Forest')
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)