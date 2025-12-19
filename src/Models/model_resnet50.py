"""
Script d'entraînement ResNet50 corrigé - Compatible toutes versions TensorFlow
"""

import os
import sys
import time
import numpy as np

# ========== CONFIGURATION SILENCIEUSE ==========
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import warnings
warnings.filterwarnings('ignore')

# Importer TensorFlow
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau, 
                                      ModelCheckpoint, CSVLogger, TerminateOnNaN)

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# ========== CONFIGURATION ==========
DATASET_PATH = "dataset_augmente"
MODEL_SAVE_PATH = "models"
LOG_DIR = "logs"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16  # Petit batch pour CPU
EPOCHS = 25
LEARNING_RATE = 0.0005
SEED = 42

# Assurer la reproductibilité
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Créer les répertoires
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ========== FONCTIONS UTILITAIRES ==========
def print_header(text):
    """Affiche un en-tête stylisé"""
    print("\n" + "="*60)
    print(f"🎯 {text}")
    print("="*60)

def print_success(text):
    """Affiche un message de succès"""
    print(f"✅ {text}")

def print_info(text):
    """Affiche une information"""
    print(f"📊 {text}")

def print_warning(text):
    """Affiche un avertissement"""
    print(f"⚠️  {text}")

# ========== CHARGEMENT DES DONNÉES SIMPLIFIÉ ==========
def load_data():
    """Charge les données sans générateurs complexes"""
    print_header("CHARGEMENT DES DONNÉES")
    
    # Simple augmentation pour CPU
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=10,
        horizontal_flip=True,
        zoom_range=0.1
    )
    
    val_test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=preprocess_input
    )
    
    # Chargement simple
    train_gen = train_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'train'),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True,
        seed=SEED
    )
    
    val_gen = val_test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'val'),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    test_gen = val_test_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, 'test'),
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    class_names = list(train_gen.class_indices.keys())
    num_classes = len(class_names)
    
    print_success(f"Classes détectées: {len(class_names)} classes")
    print_info(f"Train: {train_gen.samples} images")
    print_info(f"Validation: {val_gen.samples} images")
    print_info(f"Test: {test_gen.samples} images")
    print_info(f"Batch size: {BATCH_SIZE}")
    
    return train_gen, val_gen, test_gen, class_names, num_classes

# ========== MODÈLE RESNET50 SIMPLE ==========
def build_resnet_model(num_classes):
    """Construit un modèle ResNet50 simple"""
    print_header("CONSTRUCTION DU MODÈLE")
    
    # Charger ResNet50 pré-entraîné
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=IMAGE_SIZE + (3,),
        pooling='avg'
    )
    
    # Geler le modèle de base
    base_model.trainable = False
    
    # Modèle simple
    model = Sequential([
        base_model,
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    # Optimiseur
    optimizer = Adam(learning_rate=LEARNING_RATE)
    
    # Compilation
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Afficher le résumé
    model.summary()
    
    print_success("Modèle construit avec succès")
    print_info(f"Total paramètres: {model.count_params():,}")
    print_info(f"Learning rate: {LEARNING_RATE}")
    
    return model

# ========== CALLBACKS ==========
def create_callbacks():
    """Crée les callbacks d'entraînement"""
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1,
            mode='max'
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(MODEL_SAVE_PATH, 'resnet50_best.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        CSVLogger(
            filename=os.path.join(LOG_DIR, 'training_history.csv'),
            separator=',',
            append=False
        ),
        TerminateOnNaN()
    ]
    
    return callbacks

# ========== ENTRAÎNEMENT ==========
def train_model(model, train_gen, val_gen):
    """Entraîne le modèle"""
    print_header("DÉBUT DE L'ENTRAÎNEMENT")
    
    start_time = time.time()
    
    # Calculer les steps par epoch
    steps_per_epoch = max(1, train_gen.samples // BATCH_SIZE)
    validation_steps = max(1, val_gen.samples // BATCH_SIZE)
    
    print_info(f"Epochs: {EPOCHS}")
    print_info(f"Batch size: {BATCH_SIZE}")
    print_info(f"Steps par epoch: {steps_per_epoch}")
    print_info(f"Validation steps: {validation_steps}")
    print("="*60)
    
    # Callbacks
    callbacks = create_callbacks()
    
    # Entraînement SIMPLIFIÉ - sans workers/use_multiprocessing
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=EPOCHS,
        validation_data=val_gen,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1  # 1 = barre de progression
    )
    
    # Calcul du temps
    end_time = time.time()
    total_time = end_time - start_time
    
    print_success(f"Entraînement terminé en {total_time/60:.1f} minutes")
    print_info(f"Temps moyen par epoch: {total_time/len(history.history['loss']):.1f}s")
    
    return history

# ========== VISUALISATION ==========
def plot_results(history):
    """Visualise les résultats d'entraînement"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    axes[0].set_title('Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Train', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2)
    axes[1].set_title('Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(LOG_DIR, 'training_results.png'), 
                dpi=100, bbox_inches='tight')
    plt.show()

# ========== ÉVALUATION ==========
def evaluate_model(model, test_gen, class_names):
    """Évalue le modèle sur l'ensemble de test"""
    print_header("ÉVALUATION")
    
    # Calculer les steps pour le test
    test_steps = max(1, test_gen.samples // BATCH_SIZE)
    
    # Évaluation
    test_loss, test_accuracy = model.evaluate(
        test_gen,
        steps=test_steps,
        verbose=0
    )
    
    print_success(f"Accuracy test: {test_accuracy:.2%}")
    print_info(f"Loss test: {test_loss:.4f}")
    
    # Prédictions sur un batch
    print("\n🔍 Analyse d'un batch de test:")
    test_images, test_labels = next(test_gen)
    predictions = model.predict(test_images, verbose=0)
    
    # Afficher quelques résultats
    correct = 0
    total_to_show = min(5, len(test_images))
    
    for i in range(total_to_show):
        true_idx = np.argmax(test_labels[i])
        pred_idx = np.argmax(predictions[i])
        confidence = np.max(predictions[i])
        
        if true_idx == pred_idx:
            correct += 1
            print(f"  ✅ Image {i+1}: {class_names[true_idx]} ({confidence:.1%})")
        else:
            print(f"  ❌ Image {i+1}: Vrai={class_names[true_idx]}, Prédit={class_names[pred_idx]} ({confidence:.1%})")
    
    print(f"\n📊 Précision sur ce batch: {correct}/{total_to_show} ({correct/total_to_show:.0%})")
    
    return test_accuracy

# ========== PRÉDICTION ==========
def predict_image(model, image_path, class_names):
    """Prédit la classe d'une image"""
    from tensorflow.keras.preprocessing import image
    
    if not os.path.exists(image_path):
        print(f"❌ Fichier non trouvé: {image_path}")
        return None, None
    
    # Charger l'image
    img = image.load_img(image_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    
    # Prédiction
    start_time = time.time()
    predictions = model.predict(img_array, verbose=0)
    inference_time = time.time() - start_time
    
    # Résultats
    predicted_idx = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    print(f"\n📊 PRÉDICTION:")
    print(f"  Fichier: {os.path.basename(image_path)}")
    print(f"  Classe: {class_names[predicted_idx]}")
    print(f"  Confiance: {confidence:.2%}")
    print(f"  Temps: {inference_time*1000:.0f}ms")
    
    # Top 3
    top_3_idx = np.argsort(predictions[0])[-3:][::-1]
    print("\n🏆 Top 3 prédictions:")
    for i, idx in enumerate(top_3_idx):
        prob = predictions[0][idx]
        print(f"  {i+1}. {class_names[idx]:20s} {prob:.2%}")
    
    # Visualisation
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title(f'{class_names[predicted_idx]}\n{confidence:.1%}')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    colors = ['green' if i == predicted_idx else 'blue' for i in range(len(class_names))]
    bars = plt.barh(range(len(class_names)), predictions[0], color=colors)
    plt.yticks(range(len(class_names)), class_names)
    plt.xlabel('Probabilité')
    plt.xlim(0, 1)
    
    # Ajouter les valeurs
    for bar, prob in zip(bars, predictions[0]):
        if prob > 0.05:
            plt.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                    f'{prob:.1%}', va='center', fontsize=8)
    
    plt.tight_layout()
    plt.show()
    
    return class_names[predicted_idx], confidence

# ========== SAUVEGARDE ==========
def save_model(model, class_names, test_accuracy):
    """Sauvegarde le modèle et les informations"""
    print_header("SAUVEGARDE")
    
    # Sauvegarde du modèle
    model_path = os.path.join(MODEL_SAVE_PATH, 'resnet50_model.h5')
    model.save(model_path)
    print_success(f"Modèle sauvegardé: {model_path}")
    
    # Sauvegarde des métadonnées
    import json
    metadata = {
        'model': 'ResNet50',
        'classes': class_names,
        'test_accuracy': float(test_accuracy),
        'image_size': IMAGE_SIZE,
        'date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'parameters': {
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'epochs': EPOCHS
        }
    }
    
    metadata_path = os.path.join(MODEL_SAVE_PATH, 'model_info.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print_success(f"Métadonnées sauvegardées: {metadata_path}")
    
    return model_path

# ========== FONCTION PRINCIPALE ==========
def main():
    """Fonction principale d'entraînement"""
    
    print("\n" + "="*60)
    print("🏗️  ENTRAÎNEMENT RESNET50")
    print("="*60)
    print(f"TensorFlow version: {tf.__version__}")
    print("="*60)
    
    # Vérifier le dataset
    if not os.path.exists(DATASET_PATH):
        print(f"\n❌ Dataset non trouvé: {DATASET_PATH}")
        print("\n📂 Créez cette structure:")
        print(f"  {DATASET_PATH}/")
        print("    ├── train/")
        print("    ├── val/")
        print("    └── test/")
        return
    
    try:
        # 1. Charger les données
        train_gen, val_gen, test_gen, class_names, num_classes = load_data()
        
        # 2. Construire le modèle
        model = build_resnet_model(num_classes)
        
        # 3. Entraîner
        history = train_model(model, train_gen, val_gen)
        
        # 4. Visualiser
        plot_results(history)
        
        # 5. Évaluer
        test_accuracy = evaluate_model(model, test_gen, class_names)
        
        # 6. Sauvegarder
        model_path = save_model(model, class_names, test_accuracy)
        
        # 7. Tester une prédiction
        print_header("TEST DE PRÉDICTION")
        
        # Chercher une image de test
        test_dir = os.path.join(DATASET_PATH, 'test')
        sample_image = None
        
        for root, dirs, files in os.walk(test_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    sample_image = os.path.join(root, file)
                    break
            if sample_image:
                break
        
        if sample_image:
            predict_image(model, sample_image, class_names)
        else:
            print_warning("Aucune image test trouvée")
        
        # 8. Résumé final
        print_header("RÉSUMÉ FINAL")
        print_success(f"Accuracy: {test_accuracy:.2%}")
        print_info(f"Classes: {len(class_names)}")
        print_info(f"Modèle: {model_path}")
        print_info(f"Logs: {LOG_DIR}/")
        
        print("\n🎯 POUR UTILISER LE MODÈLE:")
        print("   python predict_simple.py --image votre_image.jpg")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()

# ========== POINT D'ENTRÉE ==========
if __name__ == "__main__":
    print("🔧 Démarrage de l'entraînement ResNet50...")
    
    try:
        # Exécuter l'entraînement
        main()
        
        # Créer le script de prédiction
        create_simple_predict_script()
        
        print("\n" + "="*60)
        print("🎉 ENTRAÎNEMENT RÉUSSI!")
        print("="*60)
        print("\n📋 FICHIERS CRÉÉS:")
        print("   📁 models/resnet50_model.h5")
        print("   📁 models/model_info.json")
        print("   📁 logs/")
        print("   📄 predict_simple.py")
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Entraînement interrompu")
    except Exception as e:
        print(f"\n❌ ERREUR: {str(e)}")