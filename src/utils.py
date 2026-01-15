import numpy as np

def load_data(path):
    X_train = np.random.rand(100, 30, 64, 64, 3)
    y_train = np.random.randint(0, 10, 100)
    X_val = np.random.rand(20, 30, 64, 64, 3)
    y_val = np.random.randint(0, 10, 20)
    return X_train, y_train, X_val, y_val
