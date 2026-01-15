import tensorflow as tf
from cnn_model import build_cnn
from lstm_model import build_lstm
from utils import load_data

X_train, y_train, X_val, y_val = load_data('data/processed')
cnn = build_cnn()
lstm = build_lstm()
cnn_features = tf.reshape(X_train, (-1, 64, 64, 3))
cnn_output = cnn(cnn_features)
lstm_input = tf.reshape(cnn_output, (-1, 30, 128))
lstm_model = build_lstm()
lstm_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
lstm_model.fit(lstm_input, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=16)
