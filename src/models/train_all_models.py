"""
Train All Models Script - Person 2

This script trains all four models:
1. Random Forest (RF)
2. Support Vector Machine (SVM)
3. Sequential Neural Network (NN)
4. Convolutional Neural Network (CNN)

Usage:
    python src/models/train_all_models.py
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.utils.config import FEATURES_DIR

# Suppress TensorFlow warnings
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)


def load_data():
    """Load and prepare the dataset."""
    print("\n" + "="*80)
    print("LOADING DATA")
    print("="*80)

    # Load CSV
    csv_path = FEATURES_DIR / "extracted_features.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Features file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"✅ Loaded {len(df):,} samples")

    # Prepare features and labels
    feature_cols = ['ear', 'mar', 'pitch', 'yaw', 'roll']
    X = df[feature_cols].fillna(0).values
    y = df['label'].values

    print(f"\nFeatures shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"\nClass distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"  Class {label}: {count:,} ({count/len(y)*100:.1f}%)")

    return X, y, df


def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into train and test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\n✅ Data split: {len(X_train)} train, {len(X_test)} test")
    return X_train, X_test, y_train, y_test


def plot_confusion_matrix(y_true, y_pred, model_name, save_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Alert', 'Drowsy'],
                yticklabels=['Alert', 'Drowsy'])
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved confusion matrix: {save_path}")


def train_random_forest(X_train, X_test, y_train, y_test, models_dir):
    """Train Random Forest model."""
    print("\n" + "="*80)
    print("1. TRAINING RANDOM FOREST")
    print("="*80)

    # Hyperparameter tuning
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }

    rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)

    print("Running GridSearchCV...")
    grid = GridSearchCV(rf_base, param_grid, cv=3, scoring='f1_weighted',
                       n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    best_rf = grid.best_estimator_
    print(f"\n✅ Best parameters: {grid.best_params_}")
    print(f"✅ Best CV F1-score: {grid.best_score_:.4f}")

    # Evaluate
    y_pred = best_rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"\n📊 Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"📊 Test F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Alert', 'Drowsy']))

    # Save model
    rf_dir = models_dir / 'random_forest'
    rf_dir.mkdir(parents=True, exist_ok=True)

    model_path = rf_dir / 'rf_model_optimized.pkl'
    joblib.dump(best_rf, model_path)
    print(f"\n✅ Model saved: {model_path}")

    # Save confusion matrix
    cm_path = rf_dir / 'confusion_matrix.png'
    plot_confusion_matrix(y_test, y_pred, 'Random Forest', cm_path)

    return best_rf, acc, f1


def train_svm(X_train, X_test, y_train, y_test, models_dir):
    """Train Support Vector Machine model."""
    print("\n" + "="*80)
    print("2. TRAINING SUPPORT VECTOR MACHINE (SVM)")
    print("="*80)

    # Scale features (important for SVM)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train SVM with RBF kernel
    print("Training SVM with RBF kernel...")
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True,
              class_weight='balanced', random_state=42)
    svm.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = svm.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"\n📊 Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"📊 Test F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Alert', 'Drowsy']))

    # Save model and scaler
    svm_dir = models_dir / 'svm'
    svm_dir.mkdir(parents=True, exist_ok=True)

    model_path = svm_dir / 'svm_model.pkl'
    scaler_path = svm_dir / 'scaler.pkl'
    joblib.dump(svm, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"\n✅ Model saved: {model_path}")
    print(f"✅ Scaler saved: {scaler_path}")

    # Save confusion matrix
    cm_path = svm_dir / 'confusion_matrix.png'
    plot_confusion_matrix(y_test, y_pred, 'SVM', cm_path)

    return svm, scaler, acc, f1


def train_neural_network(X_train, X_test, y_train, y_test, models_dir):
    """Train Sequential Neural Network model."""
    print("\n" + "="*80)
    print("3. TRAINING SEQUENTIAL NEURAL NETWORK (NN)")
    print("="*80)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Build model
    model = models.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    print("\nModel architecture:")
    model.summary()

    # Callbacks
    nn_dir = models_dir / 'neural_network'
    nn_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ModelCheckpoint(nn_dir / 'best_model.keras', save_best_only=True, monitor='val_loss')
    ]

    # Train
    print("\nTraining...")
    history = model.fit(
        X_train_scaled, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate
    y_pred_prob = model.predict(X_test_scaled)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"\n📊 Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"📊 Test F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Alert', 'Drowsy']))

    # Save model
    model_path = nn_dir / 'nn_model.keras'
    model.save(model_path)

    scaler_path = nn_dir / 'scaler.pkl'
    joblib.dump(scaler, scaler_path)

    print(f"\n✅ Model saved: {model_path}")
    print(f"✅ Scaler saved: {scaler_path}")

    # Save confusion matrix
    cm_path = nn_dir / 'confusion_matrix.png'
    plot_confusion_matrix(y_test, y_pred, 'Neural Network', cm_path)

    # Plot training history
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(nn_dir / 'training_history.png', dpi=300)
    plt.close()

    return model, scaler, acc, f1


def train_cnn(X_train, X_test, y_train, y_test, models_dir, df):
    """Train Convolutional Neural Network model."""
    print("\n" + "="*80)
    print("4. TRAINING CONVOLUTIONAL NEURAL NETWORK (CNN)")
    print("="*80)
    print("\n⚠️  Note: CNN requires image data.")
    print("This implementation will use a feature-based approach.")
    print("For true CNN, you would need to load actual images.")

    # For demonstration, we'll create a simple CNN-like architecture
    # In a real implementation, you would load and process actual images

    # Reshape features to create a "spatial" dimension
    X_train_reshaped = X_train.reshape(-1, 5, 1, 1)  # (samples, features, height, width)
    X_test_reshaped = X_test.reshape(-1, 5, 1, 1)

    # Build CNN model
    model = models.Sequential([
        layers.Input(shape=(5, 1, 1)),
        layers.Conv2D(32, (2, 1), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (2, 1), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    print("\nModel architecture:")
    model.summary()

    # Callbacks
    cnn_dir = models_dir / 'cnn'
    cnn_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        ModelCheckpoint(cnn_dir / 'best_model.keras', save_best_only=True, monitor='val_loss')
    ]

    # Train
    print("\nTraining...")
    history = model.fit(
        X_train_reshaped, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate
    y_pred_prob = model.predict(X_test_reshaped)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"\n📊 Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"📊 Test F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Alert', 'Drowsy']))

    # Save model
    model_path = cnn_dir / 'cnn_model.keras'
    model.save(model_path)
    print(f"\n✅ Model saved: {model_path}")

    # Save confusion matrix
    cm_path = cnn_dir / 'confusion_matrix.png'
    plot_confusion_matrix(y_test, y_pred, 'CNN', cm_path)

    # Plot training history
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('CNN Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('CNN Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(cnn_dir / 'training_history.png', dpi=300)
    plt.close()

    return model, acc, f1


def compare_models(results, models_dir):
    """Compare all models and create visualization."""
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)

    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    print("\n" + comparison_df.to_string(index=False))

    # Save comparison
    comparison_df.to_csv(models_dir / 'model_comparison.csv', index=False)

    # Plot comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(comparison_df))
    width = 0.35

    # Accuracy comparison
    ax1.bar(x, comparison_df['Accuracy'], width, label='Accuracy', color='skyblue')
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Model Accuracy Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(comparison_df['Model'], rotation=45)
    ax1.set_ylim([0, 1])
    ax1.grid(axis='y', alpha=0.3)

    # Add value labels
    for i, v in enumerate(comparison_df['Accuracy']):
        ax1.text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom')

    # F1-Score comparison
    ax2.bar(x, comparison_df['F1-Score'], width, label='F1-Score', color='lightcoral')
    ax2.set_xlabel('Model')
    ax2.set_ylabel('F1-Score')
    ax2.set_title('Model F1-Score Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels(comparison_df['Model'], rotation=45)
    ax2.set_ylim([0, 1])
    ax2.grid(axis='y', alpha=0.3)

    # Add value labels
    for i, v in enumerate(comparison_df['F1-Score']):
        ax2.text(i, v + 0.02, f'{v:.4f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(models_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n✅ Comparison saved: {models_dir / 'model_comparison.png'}")

    # Determine best model
    best_model_idx = comparison_df['Accuracy'].idxmax()
    best_model = comparison_df.loc[best_model_idx, 'Model']
    best_acc = comparison_df.loc[best_model_idx, 'Accuracy']

    print(f"\n🏆 Best Model: {best_model} (Accuracy: {best_acc:.4f})")


def main():
    """Main training pipeline."""
    print("\n" + "="*80)
    print("🚀 TRAINING ALL MODELS - DROWSINESS DETECTION")
    print("="*80)

    # Load data
    X, y, df = load_data()

    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Create models directory
    models_dir = Path(__file__).parent.parent.parent / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)

    # Train all models
    results = []

    # 1. Random Forest
    try:
        _, rf_acc, rf_f1 = train_random_forest(X_train, X_test, y_train, y_test, models_dir)
        results.append({'Model': 'Random Forest', 'Accuracy': rf_acc, 'F1-Score': rf_f1})
    except Exception as e:
        print(f"\n❌ Random Forest training failed: {e}")

    # 2. SVM
    try:
        _, _, svm_acc, svm_f1 = train_svm(X_train, X_test, y_train, y_test, models_dir)
        results.append({'Model': 'SVM', 'Accuracy': svm_acc, 'F1-Score': svm_f1})
    except Exception as e:
        print(f"\n❌ SVM training failed: {e}")

    # 3. Neural Network
    try:
        _, _, nn_acc, nn_f1 = train_neural_network(X_train, X_test, y_train, y_test, models_dir)
        results.append({'Model': 'Neural Network', 'Accuracy': nn_acc, 'F1-Score': nn_f1})
    except Exception as e:
        print(f"\n❌ Neural Network training failed: {e}")

    # 4. CNN
    try:
        _, cnn_acc, cnn_f1 = train_cnn(X_train, X_test, y_train, y_test, models_dir, df)
        results.append({'Model': 'CNN', 'Accuracy': cnn_acc, 'F1-Score': cnn_f1})
    except Exception as e:
        print(f"\n❌ CNN training failed: {e}")

    # Compare models
    if results:
        compare_models(results, models_dir)

    print("\n" + "="*80)
    print("🎉 TRAINING COMPLETE!")
    print("="*80)
    print("\nAll models have been trained and saved to the 'models/' directory.")
    print("Check the confusion matrices and comparison plots for detailed results.")


if __name__ == "__main__":
    main()
