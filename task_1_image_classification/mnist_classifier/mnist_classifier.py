from models.rf_model import RandomForestMnistClassifier
from models.nn_model import FeedForwardMnistClassifier
from models.cnn_model import CnnMnistClassifier

# wrapper class
class MnistClassifier:
    '''
    Wrapper class that provides a unified interface
    for different MNIST classification algorithms.
    
    Available algorithms:
    - 'rf': Random Forest
    - 'nn': FeedForward Neural Network
    - 'cnn': Convolutional Neural Network

    '''

    MODEL_CLASSES = {
        'rf': RandomForestMnistClassifier,
        'nn': FeedForwardMnistClassifier,
        'cnn': CnnMnistClassifier,
    }

    def __init__(self, algorithm: str, MODEL_CLASSES=MODEL_CLASSES, **kwargs):
        if algorithm not in self.MODEL_CLASSES:
            raise ValueError("algorithm must be one of: 'rf', 'nn', 'cnn'")
        self.algorithm = algorithm
        self.model = self.MODEL_CLASSES[algorithm](**kwargs)

    def _select_input(self, X_flat, X_cnn=None):
        '''
        Select correct input format depending on algorithm.
        '''
        if self.algorithm == 'cnn':
            if X_cnn is None:
                raise ValueError('X_cnn must be provided for CNN')
            return X_cnn
        return X_flat

    def train(self, X_flat, y_train, X_cnn=None):
        '''Train selected classifier using preprocessed dataset'''
        X = self._select_input(X_flat, X_cnn)
        self.model.train(X, y_train)

    def predict(self, X_flat, X_cnn=None):
        '''Predict labels using the correct input format'''
        X = self._select_input(X_flat, X_cnn)
        return self.model.predict(X)

    def save(self, path):
        self.model.save(path)

    def load(self, path):
        self.model.load(path)