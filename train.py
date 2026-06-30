import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless plotting
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from model import create_custom_cnn, create_mobilenetv2_transfer
from utils import download_dataset, generate_synthetic_dataset
import config

# Dataset Source URL (Zenodo record zip)
DATASET_URL = "https://zenodo.org/records/10656094/files/dataset.zip?download=1"

def parse_args():
    """Parses command line arguments for the training pipeline."""
    parser = argparse.ArgumentParser(description="FruitVision AI v2.0 Training Pipeline")
    parser.add_argument('--model', type=str, choices=['custom', 'mobilenetv2'], default='mobilenetv2',
                        help='Choose training architecture: custom CNN or MobilenetV2 Transfer Learning (default: mobilenetv2)')
    parser.add_argument('--epochs', type=int, default=config.EPOCHS,
                        help=f'Number of training epochs (default: {config.EPOCHS})')
    parser.add_argument('--dataset_path', type=str, default=None,
                        help='Provide path to a custom dataset folder. If not provided, fallback downloads/generates.')
    parser.add_argument('--force_synthetic', action='store_true',
                        help='Force the generation of the synthetic/procedural dataset.')
    parser.add_argument('--images_per_class', type=int, default=100,
                        help='Number of synthetic images to generate per class if fallback is active (default: 100)')
    return parser.parse_args()

def evaluate_predictions(y_true, y_pred, class_names, output_dir):
    """
    Computes confusion matrix, precision, recall, F1-score, and accuracy.
    Generates a visual Confusion Matrix heatmap.
    """
    num_classes = len(class_names)
    
    # 1. Confusion Matrix calculation
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
        
    print("\n" + "="*50)
    print("                EVALUATION REPORT")
    print("="*50)
    
    # 2. Compute metrics per class
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    print(f"{'Class Name':<20} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-"*60)
    
    total_tp = 0
    for i in range(num_classes):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        total_tp += tp
        
        print(f"{class_names[i]:<20} | {precision:.4f}     | {recall:.4f}     | {f1:.4f}")
        
    macro_precision = np.mean(precisions)
    macro_recall = np.mean(recalls)
    macro_f1 = np.mean(f1_scores)
    accuracy = total_tp / len(y_true) if len(y_true) > 0 else 0.0
    
    print("-"*60)
    print(f"{'Macro Average':<20} | {macro_precision:.4f}     | {macro_recall:.4f}     | {macro_f1:.4f}")
    print(f"{'Overall Accuracy':<20} | {accuracy:.4f}")
    print("="*50)
    
    # 3. Plot Confusion Matrix Heatmap
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix Heatmap - FruitVision AI')
    plt.colorbar()
    
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, [c.replace('_', ' ').title() for c in class_names], rotation=45, ha='right')
    plt.yticks(tick_marks, [c.replace('_', ' ').title() for c in class_names])
    
    # Draw values in the cells
    thresh = cm.max() / 2.
    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontweight='bold')
                     
    plt.ylabel('True Quality Class')
    plt.xlabel('Predicted Quality Class')
    plt.tight_layout()
    
    cm_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[+] Confusion matrix plot saved to {cm_path}")

def main():
    args = parse_args()
    
    # Configure dataset path
    dataset_dir = args.dataset_path if args.dataset_path else config.DATASET_DIR
    
    # Output paths
    vis_output_dir = os.path.join(config.STATIC_DIR, 'images')
    os.makedirs(vis_output_dir, exist_ok=True)
    
    # 1. Dataset Pre-check and Generation Fallback
    need_dataset = not os.path.exists(dataset_dir) or len(os.listdir(dataset_dir)) == 0
    if args.force_synthetic or (need_dataset and not args.dataset_path):
        print("[!] Generating synthetic fruit quality dataset programmatically...")
        generate_synthetic_dataset(dataset_dir, images_per_class=args.images_per_class)
    elif need_dataset and args.dataset_path:
        print(f"[-] Provided dataset path '{args.dataset_path}' is empty or invalid. Attempting Zenodo download...")
        download_success = download_dataset(DATASET_URL, dataset_dir)
        if not download_success:
            print("[!] Download failed. Generating synthetic dataset instead...")
            generate_synthetic_dataset(dataset_dir, images_per_class=args.images_per_class)

    # Setup directories
    train_dir = os.path.join(dataset_dir, 'train')
    val_dir = os.path.join(dataset_dir, 'validation')
    test_dir = os.path.join(dataset_dir, 'test')

    # Verify train folders exist
    if not os.path.exists(train_dir):
        # If dataset structure is flat or doesn't have splits, raise error
        raise FileNotFoundError(f"Missing train split directory: {train_dir}")

    # 2. Data Generators with Augmentations
    print("[*] Configuring advanced ImageDataGenerators...")
    
    # Training Generator with rotations, shifts, zooms, flips, and brightness adjustments
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.25,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )

    # Val & Test Generators (only rescale pixel values, no augmentations)
    val_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Flowing batches
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode='categorical'
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode='categorical'
    )

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    # Class mappings
    class_indices = train_generator.class_indices
    class_names = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]
    print(f"[+] Loaded classes: {class_names}")

    # Save classes mapping file
    classes_path = os.path.join(config.SAVED_MODELS_DIR, 'classes.txt')
    with open(classes_path, 'w') as f:
        for name in class_names:
            f.write(f"{name}\n")
    print(f"[+] Class mappings saved to {classes_path}")

    num_classes = len(class_names)

    # 3. Build selected model architecture
    if args.model == 'mobilenetv2':
        print("[*] Instantiating Transfer Learning Model (MobileNetV2)...")
        model = create_mobilenetv2_transfer(
            input_shape=(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1], 3),
            num_classes=num_classes,
            freeze_base=True
        )
    else:
        print("[*] Instantiating Custom CNN Architecture...")
        model = create_custom_cnn(
            input_shape=(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1], 3),
            num_classes=num_classes
        )

    # Compile Model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005 if args.model == 'mobilenetv2' else 0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()

    # 4. Callbacks & Training Setup
    model_save_path = os.path.join(config.SAVED_MODELS_DIR, 'fruit_quality_model.keras')
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=model_save_path, monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    # Run Model Training
    print(f"[*] Training started. Model type: {args.model} | Epochs: {args.epochs}")
    history = model.fit(
        train_generator,
        epochs=args.epochs,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )

    # Ensure model is saved
    if not os.path.exists(model_save_path):
        model.save(model_save_path)
        print(f"[+] Final model saved to {model_save_path}")

    # 5. Evaluate on Test set & compute metrics
    print("\n[*] Evaluating on the test set...")
    test_loss, test_acc = model.evaluate(test_generator, verbose=0)
    print(f"[+] Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")

    # Run predictions on test set to compute confusion matrix and detailed report
    predictions = model.predict(test_generator, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes

    evaluate_predictions(y_true, y_pred, class_names, vis_output_dir)

    # 6. Plot Training Curves
    print("[*] Plotting training accuracy and loss curves...")
    plt.figure(figsize=(12, 5))
    
    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy', color='#3b82f6', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='Val Accuracy', color='#ef4444', linewidth=2)
    plt.title('Training & Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    
    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss', color='#3b82f6', linewidth=2)
    plt.plot(history.history['val_loss'], label='Val Loss', color='#ef4444', linewidth=2)
    plt.title('Training & Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    
    plt.tight_layout()
    curves_path = os.path.join(vis_output_dir, 'training_history.png')
    plt.savefig(curves_path, dpi=150)
    plt.close()
    print(f"[+] Training history curves saved to {curves_path}")
    print("[+] Training pipeline successfully executed.")

if __name__ == '__main__':
    main()
