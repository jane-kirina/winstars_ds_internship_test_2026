import joblib
import os

class ModelPersistence:
    '''
    A separate ModelPersistence class was created to handle model saving and loading
    '''

    '''Save trained model to disk'''
    def save(self, path):
        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        joblib.dump(self.model, path)

    '''Load trained model from disk'''
    def load(self, path):
        self.model = joblib.load(path)