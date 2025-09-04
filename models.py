import tensorflow as tf
from tensorflow.keras import layers, Model

def create_unet_model(input_shape=(256, 256, 6), num_classes=1):
    inputs = layers.Input(shape=input_shape)
    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p1)
    u1 = layers.UpSampling2D()(c2)
    outputs = layers.Conv2D(num_classes, (1, 1), activation='sigmoid')(u1)
    return Model(inputs, outputs)

def create_resnet_change_detector(input_shape=(256, 256, 6), num_classes=1):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    outputs = layers.Conv2D(num_classes, (1, 1), activation="sigmoid")(x)
    return Model(inputs, outputs)

def create_simple_cnn_model(input_shape=(256, 256, 6), num_classes=1):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(16, (3, 3), activation="relu")(inputs)
    outputs = layers.Conv2D(num_classes, (1, 1), activation="sigmoid")(x)
    return Model(inputs, outputs)

def get_model_by_name(model_name, input_shape=(256, 256, 6), num_classes=1):
    models = {
        'UNet': create_unet_model,
        'ResNet-Change': create_resnet_change_detector,
        'Simple CNN': create_simple_cnn_model
    }
    return models[model_name](input_shape, num_classes)
