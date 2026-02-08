  """
REAL-WORLD IMPLEMENTATION: Emotion Detection with TensorFlow & Keras
=====================================================================

This is a complete, production-ready implementation using actual Keras/TensorFlow.
Use this code when you have TensorFlow installed and access to real datasets.

Dataset: FER2013 (Facial Expression Recognition 2013)
- 35,887 grayscale images (48x48 pixels)
- 7 emotion categories: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- Available on Kaggle: https://www.kaggle.com/datasets/msambare/fer2013

"""

# ============================================================================
# IMPORTS
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# TensorFlow & Keras imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {tf.config.list_physical_devices('GPU')}")


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    # Data parameters
    IMG_SIZE = 48
    CHANNELS = 1
    NUM_CLASSES = 7
    EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    # Training parameters
    BATCH_SIZE = 64
    EPOCHS = 50
    LEARNING_RATE = 0.001
    
    # Paths
    DATA_PATH = 'fer2013.csv'  # Update with your path
    MODEL_SAVE_PATH = 'emotion_model.h5'
    
    # Random seed for reproducibility
    RANDOM_SEED = 42

config = Config()


# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================

def load_fer2013_data(file_path):
    """
    Load FER2013 dataset from CSV file.
    
    FER2013 format:
    - emotion: emotion label (0-6)
    - pixels: space-separated pixel values
    - Usage: Training/PublicTest/PrivateTest
    """
    print("Loading FER2013 dataset...")
    
    df = pd.read_csv(file_path)
    
    # Convert pixel strings to arrays
    pixels = df['pixels'].tolist()
    X = np.array([np.fromstring(pixel, dtype=int, sep=' ') for pixel in pixels])
    X = X.reshape(-1, config.IMG_SIZE, config.IMG_SIZE, config.CHANNELS)
    
    # Normalize pixel values
    X = X.astype('float32') / 255.0
    
    # Get labels
    y = df['emotion'].values
    
    print(f"Loaded {len(X)} images")
    print(f"Image shape: {X.shape}")
    
    return X, y


def augment_data():
    """
    Create data augmentation generator for training.
    Helps prevent overfitting and improves generalization.
    """
    datagen = ImageDataGenerator(
        rotation_range=15,           # Randomly rotate images by 15 degrees
        width_shift_range=0.1,       # Randomly shift images horizontally
        height_shift_range=0.1,      # Randomly shift images vertically
        horizontal_flip=True,        # Randomly flip images
        zoom_range=0.1,              # Randomly zoom in/out
        fill_mode='nearest'          # Fill strategy for new pixels
    )
    
    return datagen


# ============================================================================
# MODEL ARCHITECTURE: CNN WITH RESIDUAL BLOCKS
# ============================================================================

def residual_block(x, filters, kernel_size=3, stride=1, name=None):
    """
    Residual block with skip connection.
    
    Architecture:
    - Conv2D -> BatchNorm -> ReLU
    - Conv2D -> BatchNorm
    - Add skip connection
    - ReLU activation
    """
    # Shortcut connection
    shortcut = x
    
    # Main path
    x = layers.Conv2D(filters, kernel_size, strides=stride, padding='same', 
                      name=f'{name}_conv1')(x)
    x = layers.BatchNormalization(name=f'{name}_bn1')(x)
    x = layers.Activation('relu', name=f'{name}_relu1')(x)
    
    x = layers.Conv2D(filters, kernel_size, strides=1, padding='same', 
                      name=f'{name}_conv2')(x)
    x = layers.BatchNormalization(name=f'{name}_bn2')(x)
    
    # Adjust shortcut if dimensions changed
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding='same',
                                 name=f'{name}_shortcut')(shortcut)
        shortcut = layers.BatchNormalization(name=f'{name}_shortcut_bn')(shortcut)
    
    # Add shortcut to main path
    x = layers.Add(name=f'{name}_add')([x, shortcut])
    x = layers.Activation('relu', name=f'{name}_relu2')(x)
    
    return x


def build_emotion_cnn(input_shape=(48, 48, 1), num_classes=7):
    """
    Build CNN with Residual Blocks for emotion detection.
    
    Architecture:
    1. Initial Conv block
    2. Three Residual blocks with increasing filters
    3. Global Average Pooling
    4. Dense layers with dropout
    5. Output layer with softmax
    """
    inputs = layers.Input(shape=input_shape, name='input')
    
    # Initial convolution block
    x = layers.Conv2D(32, 3, padding='same', name='init_conv')(inputs)
    x = layers.BatchNormalization(name='init_bn')(x)
    x = layers.Activation('relu', name='init_relu')(x)
    x = layers.MaxPooling2D(2, name='init_pool')(x)
    x = layers.Dropout(0.25, name='init_dropout')(x)
    
    # Residual Block 1: 32 filters
    x = residual_block(x, filters=32, name='res_block1')
    x = layers.MaxPooling2D(2, name='pool1')(x)
    x = layers.Dropout(0.25, name='dropout1')(x)
    
    # Residual Block 2: 64 filters
    x = residual_block(x, filters=64, name='res_block2')
    x = layers.MaxPooling2D(2, name='pool2')(x)
    x = layers.Dropout(0.3, name='dropout2')(x)
    
    # Residual Block 3: 128 filters
    x = residual_block(x, filters=128, name='res_block3')
    x = layers.MaxPooling2D(2, name='pool3')(x)
    x = layers.Dropout(0.4, name='dropout3')(x)
    
    # Global Average Pooling (alternative to Flatten)
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    
    # Dense layers
    x = layers.Dense(256, activation='relu', name='dense1')(x)
    x = layers.BatchNormalization(name='dense1_bn')(x)
    x = layers.Dropout(0.5, name='dropout4')(x)
    
    x = layers.Dense(128, activation='relu', name='dense2')(x)
    x = layers.BatchNormalization(name='dense2_bn')(x)
    x = layers.Dropout(0.5, name='dropout5')(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    # Create model
    model = models.Model(inputs=inputs, outputs=outputs, name='EmotionCNN')
    
    return model


# ============================================================================
# TRAINING
# ============================================================================

def train_model(X_train, y_train, X_val, y_val):
    """
    Train the emotion detection model.
    """
    print("\nBuilding model...")
    model = build_emotion_cnn(
        input_shape=(config.IMG_SIZE, config.IMG_SIZE, config.CHANNELS),
        num_classes=config.NUM_CLASSES
    )
    
    # Print model summary
    model.summary()
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=config.LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    callbacks = [
        # Save best model
        ModelCheckpoint(
            config.MODEL_SAVE_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        
        # Early stopping
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate on plateau
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Data augmentation
    train_datagen = augment_data()
    
    print("\nTraining model...")
    history = model.fit(
        train_datagen.flow(X_train, y_train, batch_size=config.BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=config.EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance on test set.
    """
    print("\nEvaluating model on test set...")
    
    # Predictions
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Metrics
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=config.EMOTIONS))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    return y_pred, y_pred_probs, cm


def plot_training_history(history):
    """
    Plot training and validation metrics.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Model Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.show()


def plot_confusion_matrix(cm):
    """
    Plot confusion matrix.
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=config.EMOTIONS,
                yticklabels=config.EMOTIONS)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()


# ============================================================================
# REAL-TIME PREDICTION (WEBCAM)
# ============================================================================

def predict_emotion_realtime():
    """
    Real-time emotion detection using webcam.
    Requires OpenCV (cv2) and a trained model.
    """
    import cv2
    
    # Load trained model
    model = keras.models.load_model(config.MODEL_SAVE_PATH)
    
    # Load face detector
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    # Start webcam
    cap = cv2.VideoCapture(0)
    
    print("Starting real-time emotion detection...")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (config.IMG_SIZE, config.IMG_SIZE))
            face_roi = face_roi.astype('float32') / 255.0
            face_roi = face_roi.reshape(1, config.IMG_SIZE, config.IMG_SIZE, 1)
            
            # Predict emotion
            predictions = model.predict(face_roi, verbose=0)
            emotion_idx = np.argmax(predictions)
            emotion = config.EMOTIONS[emotion_idx]
            confidence = predictions[0][emotion_idx] * 100
            
            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            label = f"{emotion}: {confidence:.1f}%"
            cv2.putText(frame, label, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # Display frame
        cv2.imshow('Emotion Detection', frame)
        
        # Quit on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution pipeline.
    """
    # Set random seeds for reproducibility
    np.random.seed(config.RANDOM_SEED)
    tf.random.set_seed(config.RANDOM_SEED)
    
    # Load data
    X, y = load_fer2013_data(config.DATA_PATH)
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=config.RANDOM_SEED, stratify=y_temp
    )
    
    print(f"\nDataset split:")
    print(f"Training: {len(X_train)} samples")
    print(f"Validation: {len(X_val)} samples")
    print(f"Test: {len(X_test)} samples")
    
    # Train model
    model, history = train_model(X_train, y_train, X_val, y_val)
    
    # Plot training history
    plot_training_history(history)
    
    # Evaluate model
    y_pred, y_pred_probs, cm = evaluate_model(model, X_test, y_test)
    
    # Plot confusion matrix
    plot_confusion_matrix(cm)
    
    print(f"\nModel saved to: {config.MODEL_SAVE_PATH}")
    print("\nTo use real-time emotion detection, run:")
    print("predict_emotion_realtime()")


if __name__ == "__main__":
    main()


# ============================================================================
# ADDITIONAL UTILITIES
# ============================================================================

def predict_single_image(image_path, model_path=None):
    """
    Predict emotion from a single image file.
    
    Args:
        image_path: Path to image file
        model_path: Path to saved model (default: config.MODEL_SAVE_PATH)
    """
    import cv2
    
    if model_path is None:
        model_path = config.MODEL_SAVE_PATH
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Load and preprocess image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (config.IMG_SIZE, config.IMG_SIZE))
    img = img.astype('float32') / 255.0
    img = img.reshape(1, config.IMG_SIZE, config.IMG_SIZE, 1)
    
    # Predict
    predictions = model.predict(img)
    emotion_idx = np.argmax(predictions)
    emotion = config.EMOTIONS[emotion_idx]
    confidence = predictions[0][emotion_idx] * 100
    
    print(f"\nPredicted Emotion: {emotion}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"\nAll probabilities:")
    for i, prob in enumerate(predictions[0]):
        print(f"  {config.EMOTIONS[i]}: {prob*100:.2f}%")
    
    return emotion, predictions[0]
