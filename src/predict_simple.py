"""
Script de prédiction simple pour ResNet50
"""
import argparse
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
import json
import matplotlib.pyplot as plt

# Désactiver warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

def load_model_and_info():
    """Charge le modèle et les informations"""
    model_path = "models/resnet50_model.h5"
    info_path = "models/model_info.json"
    
    if not os.path.exists(model_path):
        print("❌ Modèle non trouvé. Exécutez d'abord l'entraînement.")
        return None, None, None
    
    print("📦 Chargement du modèle...")
    model = tf.keras.models.load_model(model_path)
    
    with open(info_path, 'r') as f:
        info = json.load(f)
    
    return model, info['classes'], info['image_size']

def predict(image_path, model, classes, img_size):
    """Fait une prédiction"""
    if not os.path.exists(image_path):
        print(f"❌ Image non trouvée: {image_path}")
        return
    
    # Charger l'image
    img = image.load_img(image_path, target_size=img_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    
    # Prédiction
    predictions = model.predict(img_array, verbose=0)
    
    # Résultats
    pred_idx = np.argmax(predictions[0])
    confidence = predictions[0][pred_idx]
    
    print(f"\n📊 RÉSULTATS:")
    print(f"  Image: {os.path.basename(image_path)}")
    print(f"  Classe: {classes[pred_idx]}")
    print(f"  Confiance: {confidence:.1%}")
    
    # Top 3
    top_3 = np.argsort(predictions[0])[-3:][::-1]
    print("\n🏆 Top 3:")
    for i, idx in enumerate(top_3):
        prob = predictions[0][idx]
        print(f"  {i+1}. {classes[idx]:20s} {prob:.1%}")
    
    # Visualisation
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title(f"{classes[pred_idx]}\n{confidence:.1%}")
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    colors = ['green' if i == pred_idx else 'blue' for i in range(len(classes))]
    plt.barh(range(len(classes)), predictions[0], color=colors)
    plt.yticks(range(len(classes)), classes, fontsize=9)
    plt.xlabel('Probabilité')
    plt.xlim(0, 1)
    
    plt.tight_layout()
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Prédiction ResNet50")
    parser.add_argument('--image', required=True, help="Chemin de l'image")
    args = parser.parse_args()
    
    # Charger modèle
    model, classes, img_size = load_model_and_info()
    if model is None:
        return
    
    # Prédiction
    predict(args.image, model, classes, img_size)

if __name__ == "__main__":
    main()
