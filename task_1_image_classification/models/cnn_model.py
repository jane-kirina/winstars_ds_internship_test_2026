import os
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout, Input
from mnist_classifier.interface import MnistClassifierInterface
from utils.ModelPersistence import ModelPersistence


class CnnMnistClassifier(MnistClassifierInterface, ModelPersistence):
    '''
    Convolutional Neural Network for MNIST classification
    Uses image input (28, 28, 1)
    '''

    def __init__(self, epochs=10, batch_size=128, activation='relu', exit_activation='softmax'):
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation = activation
        self.exit_activation = exit_activation
        self.model = self._build_model()

    # Build and compile CNN architecture
    def _build_model(self):
        model = Sequential([
            Conv2D(32, (3, 3), activation=self.activation),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation=self.activation),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(128, activation=self.activation),
            Dropout(0.3),
            Dense(10, activation=self.exit_activation)
        ])

        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train(self, X_train, y_train):
        print('Training CNN')
        self.model.fit(
            X_train,
            y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            verbose=1
        )

    def predict(self, X):
        probs = self.model.predict(X, verbose=0)
        return probs.argmax(axis=1)

    def save(self, path: str):
        '''Save Keras model'''
        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        self.model.save(path)

    def load(self, path: str):
        '''Load Keras model'''
        self.model = tf.keras.models.load_model(path)