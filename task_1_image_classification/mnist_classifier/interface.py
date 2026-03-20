from abc import ABC, abstractmethod

class MnistClassifierInterface(ABC):
    '''
    Common interface for MNIST classifiers. All models must implement train and predict methods
    '''
    @abstractmethod
    def train(self, X_train, y_train):
        pass

    @abstractmethod
    def predict(self, X):
        pass
