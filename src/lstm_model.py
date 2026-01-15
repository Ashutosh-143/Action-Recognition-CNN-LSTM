from tensorflow.keras import layers, models

def build_lstm(time_steps=30, feature_dim=128, num_classes=10):
    model = models.Sequential([
        layers.LSTM(64, return_sequences=True, input_shape=(time_steps, feature_dim)),
        layers.LSTM(64),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model
