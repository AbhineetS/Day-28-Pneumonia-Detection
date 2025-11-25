# src/model.py
import tensorflow as tf

def _build_efficientnetb0(input_shape, pretrained=True, base_trainable=False):
    weights = "imagenet" if pretrained else None
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
        pooling=None,
    )
    base.trainable = bool(base_trainable)
    return base

def build_model(input_shape=(224, 224, 3), num_classes=2, backbone="efficientnetb0", base_trainable=False):
    inp = tf.keras.Input(shape=input_shape, name="input_image")

    if backbone.lower() == "efficientnetb0":
        base = _build_efficientnetb0(input_shape, pretrained=True, base_trainable=base_trainable)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    x = base(inp, training=base_trainable)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="pred")(x)

    model = tf.keras.Model(inputs=inp, outputs=out)
    return model