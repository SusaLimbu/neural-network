# models/autoencoder.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_autoencoder(input_dim):
    input_layer = keras.Input(shape=(input_dim,))
    encoded = layers.Dense(64, activation="relu")(input_layer)
    encoded = layers.Dense(32, activation="relu")(encoded)
    decoded = layers.Dense(64, activation="relu")(encoded)
    output_layer = layers.Dense(input_dim, activation="linear")(decoded)

    model = keras.Model(input_layer, output_layer)
    model.compile(optimizer="adam", loss="mse")
    return model
