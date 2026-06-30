import tensorflow as tf
from tensorflow.keras import layers, models

def create_custom_cnn(input_shape=(224, 224, 3), num_classes=6):
    """
    Defines a custom Convolutional Neural Network (CNN) architecture.
    """
    model = models.Sequential([
        # Block 1
        layers.Conv2D(16, (3, 3), padding='same', activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.1),

        # Block 2
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        # Block 3
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 4
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # Dense Classifier
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ], name="FruitVision_Custom_CNN")
    
    return model

def create_mobilenetv2_transfer(input_shape=(224, 224, 3), num_classes=6, freeze_base=True):
    """
    Defines a Transfer Learning model using MobileNetV2 as the feature extractor.
    Loads pre-trained ImageNet weights.
    """
    # Load base model pre-trained on ImageNet
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze or unfreeze layers
    if freeze_base:
        base_model.trainable = False
        print("[*] Frozen MobileNetV2 base layers.")
    else:
        base_model.trainable = True
        print("[*] MobileNetV2 base layers set to TRAINABLE.")
        
    # Append custom classification head
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ], name="FruitVision_MobileNetV2_Transfer")
    
    return model

if __name__ == "__main__":
    # Print summaries for checking
    print("=== Custom CNN Summary ===")
    cnn = create_custom_cnn()
    cnn.summary()
    
    print("\n=== MobileNetV2 Transfer Learning Summary ===")
    tl = create_mobilenetv2_transfer()
    tl.summary()
