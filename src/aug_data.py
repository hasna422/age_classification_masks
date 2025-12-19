"""
🎭 PIPELINE D'AUGMENTATION - VERSION FINALE
Structure de sortie : dataset_augmente/train/, dataset_augmente/val/, dataset_augmente/test/
"""

import os
import cv2
import numpy as np
import pandas as pd
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import random
import shutil
import json
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings('ignore')

# ============================================================
#                      CONFIGURATION
# ============================================================
class Config:
    """Configuration du pipeline"""
    
    # CHEMIN D'ENTRÉE (vos images actuelles)
    DATA_PATH = Path("data/images_organisees")
    
    # CHEMIN DE SORTIE (le nouveau dossier que vous voulez)
    DATASET_PATH = Path("dataset_augmente")  # NOUVEAU NOM
    
    # Dimensions des images
    IMG_SIZE = (224, 224)
    
    # Répartition train/val/test
    TRAIN_RATIO = 0.70   # 70% pour l'entraînement
    VAL_RATIO = 0.15     # 15% pour la validation
    TEST_RATIO = 0.15    # 15% pour le test
    
    # Facteurs d'augmentation
    AUG_FACTOR_TRAIN = 10   # Multiplicateur pour train
    AUG_FACTOR_VAL = 3      # Multiplicateur pour val
    AUG_FACTOR_TEST = 0     # Pas d'augmentation pour test
    
    # Classes d'âge
    CLASSES = ['1-10','11-20','21-30','31-40','41-50','51-60','61-70', '71-80','81-90','91-100','+101']
    
    # Seed pour reproductibilité
    SEED = 42

# Initialisation
np.random.seed(Config.SEED)
random.seed(Config.SEED)

# ============================================================
#            TRANSFORMATIONS D'AUGMENTATION
# ============================================================
def get_augmentations():
    """Définit les transformations d'augmentation"""
    
    # Pour l'entraînement : transformations variées
    train_aug = A.Compose([
        A.Resize(*Config.IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=10, p=0.4),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.GaussNoise(var_limit=(10, 30), p=0.2),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Pour validation/test : transformations minimales
    val_aug = A.Compose([
        A.Resize(*Config.IMG_SIZE),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    return train_aug, val_aug

# ============================================================
#            FONCTIONS DE GESTION DES DONNÉES
# ============================================================
def collect_images():
    """Collecte toutes les images depuis les dossiers"""
    images = []
    labels = []
    
    print("🔍 Collecte des images...")
    
    for class_name in Config.CLASSES:
        class_path = Config.DATA_PATH / class_name
        
        if not class_path.exists():
            print(f"⚠️  Dossier manquant: {class_path}")
            continue
        
        # Lister toutes les images
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            for img_path in class_path.glob(ext):
                images.append(img_path)
                labels.append(class_name)
        
        print(f"   ✅ {class_name}: {len([l for l in labels if l == class_name])} images")
    
    return images, labels

def create_splits(images, labels):
    """Divise les données en train/val/test"""
    print("\n✂️  Division des données...")
    
    # Split initial : train vs (val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels, 
        test_size=Config.VAL_RATIO + Config.TEST_RATIO,
        stratify=labels,
        random_state=Config.SEED
    )
    
    # Split du temp en val et test
    val_size = Config.VAL_RATIO / (Config.VAL_RATIO + Config.TEST_RATIO)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=val_size,
        stratify=y_temp,
        random_state=Config.SEED
    )
    
    print(f"   📊 Train: {len(X_train)} images")
    print(f"   📊 Val: {len(X_val)} images")
    print(f"   📊 Test: {len(X_test)} images")
    
    return {
        'train': (X_train, y_train),
        'val': (X_val, y_val),
        'test': (X_test, y_test)
    }

# ============================================================
#            FONCTIONS D'AUGMENTATION
# ============================================================
def augment_image(image, augmenter, num_copies):
    """Crée plusieurs versions augmentées d'une image"""
    augmented_images = []
    
    for i in range(num_copies):
        augmented = augmenter(image=image)
        augmented_images.append(augmented['image'])
    
    return augmented_images

def process_split(split_name, image_paths, labels, train_aug, val_aug):
    """Traite un split complet (train, val ou test)"""
    print(f"\n🔄 Traitement du split: {split_name.upper()}")
    
    # Choisir l'augmentation et le facteur
    if split_name == 'train':
        augmenter = train_aug
        num_copies = Config.AUG_FACTOR_TRAIN
    elif split_name == 'val':
        augmenter = val_aug
        num_copies = Config.AUG_FACTOR_VAL
    else:  # test
        augmenter = val_aug
        num_copies = Config.AUG_FACTOR_TEST
    
    total_images = 0
    
    # Traiter chaque classe
    for class_name in Config.CLASSES:
        # Filtrer les images de cette classe
        class_indices = [i for i, label in enumerate(labels) if label == class_name]
        
        if not class_indices:
            continue
        
        class_images = [image_paths[i] for i in class_indices]
        
        print(f"   🎯 Classe {class_name}: {len(class_images)} images")
        
        # Créer le dossier de sortie
        output_dir = Config.DATASET_PATH / split_name / class_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Traiter chaque image
        for img_path in tqdm(class_images, desc=f"      {class_name}"):
            try:
                # Charger l'image
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                # Convertir BGR -> RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Nom de base du fichier
                filename = img_path.stem
                
                if num_copies > 0:
                    # Créer des versions augmentées
                    augmented_imgs = augment_image(img, augmenter, num_copies)
                    
                    # Sauvegarder chaque version
                    for i, aug_img in enumerate(augmented_imgs):
                        # Convertir pour sauvegarde
                        if aug_img.max() <= 1.0:
                            aug_img = (aug_img * 255).astype(np.uint8)
                        
                        # Reconvertir en BGR pour OpenCV
                        aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
                        
                        # Nom du fichier
                        if num_copies > 1:
                            save_name = f"{filename}_aug_{i}.jpg"
                        else:
                            save_name = f"{filename}.jpg"
                        
                        # Sauvegarder
                        save_path = output_dir / save_name
                        cv2.imwrite(str(save_path), aug_img_bgr)
                        total_images += 1
                else:
                    # Pas d'augmentation, juste redimensionner
                    img_resized = cv2.resize(img, Config.IMG_SIZE)
                    img_bgr = cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR)
                    
                    save_path = output_dir / f"{filename}.jpg"
                    cv2.imwrite(str(save_path), img_bgr)
                    total_images += 1
                    
            except Exception as e:
                print(f"      ⚠️  Erreur avec {img_path.name}: {e}")
    
    return total_images

# ============================================================
#            CRÉATION DE LA STRUCTURE
# ============================================================
def create_folder_structure():
    """Crée la structure de dossiers dataset_augmente/"""
    
    print("📁 Création de la structure de dossiers...")
    
    # Supprimer le dossier existant s'il existe
    if Config.DATASET_PATH.exists():
        print("   🧹 Nettoyage du dossier précédent...")
        shutil.rmtree(Config.DATASET_PATH)
    
    # Créer les dossiers principaux
    Config.DATASET_PATH.mkdir(parents=True, exist_ok=True)
    
    # Créer les sous-dossiers train, val, test
    for split in ['train', 'val', 'test']:
        split_dir = Config.DATASET_PATH / split
        split_dir.mkdir(exist_ok=True)
        
        # Créer les sous-dossiers pour chaque classe
        for class_name in Config.CLASSES:
            (split_dir / class_name).mkdir(exist_ok=True)
    
    print("   ✅ Structure créée:")
    print(f"      {Config.DATASET_PATH}/")
    print(f"      ├── train/")
    print(f"      ├── val/")
    print(f"      └── test/")

# ============================================================
#            GÉNÉRATION DE RAPPORTS
# ============================================================
def generate_report(stats):
    """Génère un rapport des opérations"""
    
    print("\n" + "="*60)
    print("📊 RAPPORT FINAL")
    print("="*60)
    
    print(f"\n📁 DATASET CRÉÉ : {Config.DATASET_PATH}")
    print("\n📈 STATISTIQUES :")
    
    total_original = sum(len(paths) for paths, _ in stats['splits'].values())
    total_generated = sum(stats['counts'].values())
    
    print(f"   Images originales : {total_original}")
    print(f"   Images générées : {total_generated}")
    print(f"   Facteur moyen : {total_generated/total_original:.1f}x")
    
    print("\n🎯 DISTRIBUTION PAR SPLIT :")
    for split_name in ['train', 'val', 'test']:
        count = stats['counts'].get(split_name, 0)
        print(f"   {split_name.upper()} : {count} images")
    
    print("\n🏷️  DISTRIBUTION PAR CLASSE :")
    
    # Compter les images par classe
    class_counts = {}
    for split_name in ['train', 'val', 'test']:
        split_dir = Config.DATASET_PATH / split_name
        for class_name in Config.CLASSES:
            class_dir = split_dir / class_name
            if class_dir.exists():
                count = len(list(class_dir.glob("*.jpg")))
                if class_name not in class_counts:
                    class_counts[class_name] = 0
                class_counts[class_name] += count
    
    for class_name, count in class_counts.items():
        print(f"   {class_name} : {count} images")
    
    print("\n⚙️  CONFIGURATION UTILISÉE :")
    print(f"   Taille images : {Config.IMG_SIZE}")
    print(f"   Facteur train : {Config.AUG_FACTOR_TRAIN}x")
    print(f"   Facteur val : {Config.AUG_FACTOR_VAL}x")
    print(f"   Répartition : {Config.TRAIN_RATIO*100}% train, "
          f"{Config.VAL_RATIO*100}% val, {Config.TEST_RATIO*100}% test")
    
    print("\n✅ AUGMENTATION TERMINÉE AVEC SUCCÈS !")
    print(f"\n📝 Votre dataset est prêt dans : {Config.DATASET_PATH}")
    print("   Vous pouvez maintenant l'utiliser pour entraîner votre modèle !")

# ============================================================
#            FONCTION PRINCIPALE
# ============================================================
def main():
    """Fonction principale du pipeline"""
    
    print("\n" + "="*60)
    print("🚀 DÉMARRAGE DU PIPELINE D'AUGMENTATION")
    print("="*60)
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🎯 Classes : {', '.join(Config.CLASSES)}")
    print("="*60)
    
    # Étape 1 : Créer la structure de dossiers
    create_folder_structure()
    
    # Étape 2 : Collecter les images
    images, labels = collect_images()
    
    if not images:
        print("❌ Aucune image trouvée !")
        print(f"   Vérifiez le chemin : {Config.DATA_PATH}")
        return
    
    print(f"\n📦 Total d'images collectées : {len(images)}")
    
    # Étape 3 : Diviser en train/val/test
    splits = create_splits(images, labels)
    
    # Étape 4 : Préparer les augmentations
    train_aug, val_aug = get_augmentations()
    
    # Étape 5 : Traiter chaque split
    stats = {
        'splits': splits,
        'counts': {},
        'start_time': datetime.now()
    }
    
    for split_name in ['train', 'val', 'test']:
        image_paths, split_labels = splits[split_name]
        count = process_split(split_name, image_paths, split_labels, train_aug, val_aug)
        stats['counts'][split_name] = count
    
    # Étape 6 : Calculer le temps
    stats['end_time'] = datetime.now()
    stats['duration'] = stats['end_time'] - stats['start_time']
    
    # Étape 7 : Générer le rapport
    generate_report(stats)
    
    # Étape 8 : Sauvegarder la configuration
    save_configuration()
    
    return True

def save_configuration():
    """Sauvegarde la configuration utilisée"""
    config_data = {
        'data_path': str(Config.DATA_PATH),
        'dataset_path': str(Config.DATASET_PATH),
        'image_size': Config.IMG_SIZE,
        'split_ratios': {
            'train': Config.TRAIN_RATIO,
            'val': Config.VAL_RATIO,
            'test': Config.TEST_RATIO
        },
        'augmentation_factors': {
            'train': Config.AUG_FACTOR_TRAIN,
            'val': Config.AUG_FACTOR_VAL,
            'test': Config.AUG_FACTOR_TEST
        },
        'classes': Config.CLASSES,
        'seed': Config.SEED,
        'created_at': datetime.now().isoformat()
    }
    
    config_file = Config.DATASET_PATH / "config.json"
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config_data, f, indent=4, ensure_ascii=False)
    
    print(f"\n💾 Configuration sauvegardée : {config_file}")

# ============================================================
#            POINT D'ENTRÉE
# ============================================================
if __name__ == "__main__":
    # Vérifier les dépendances
    try:
        import albumentations
        import cv2
        import sklearn
        print("✅ Toutes les dépendances sont installées")
    except ImportError as e:
        print(f"❌ Dépendance manquante : {e}")
        print("\n📦 Installation requise :")
        print("pip install albumentations opencv-python scikit-learn tqdm pandas")
        exit(1)
    
    # Exécuter le pipeline
    try:
        success = main()
        if success:
            print("\n🎉 PIPELINE EXÉCUTÉ AVEC SUCCÈS !")
            print("\n" + "="*60)
        else:
            print("\n❌ Le pipeline a rencontré des problèmes")
    except Exception as e:
        print(f"\n❌ ERREUR CRITIQUE : {e}")
        import traceback
        traceback.print_exc()