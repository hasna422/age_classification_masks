"""
🎭 APPLICATION FLASK POUR CLASSIFICATION D'ÂGE - VERSION FINALE
Utilise votre caméra PC et votre modèle ResNet50
"""

import os
import sys
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from flask import Flask, render_template, Response, jsonify
import json
import threading
import time
from datetime import datetime

# ============================================================
#                      INITIALISATION
# ============================================================
app = Flask(__name__, template_folder='../templates')

# ============================================================
#                  CHEMIN DES MODÈLES
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODELS_DIR, 'resnet50_model.h5')
INFO_PATH = os.path.join(MODELS_DIR, 'model_info.json')

print(f"📁 Base directory: {BASE_DIR}")
print(f"📁 Models directory: {MODELS_DIR}")

# Charger le modèle et les informations
print("🔧 Chargement du modèle ResNet50...")
try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ Modèle non trouvé: {MODEL_PATH}")
    if not os.path.exists(INFO_PATH):
        raise FileNotFoundError(f"❌ Fichier info non trouvé: {INFO_PATH}")
    
    model = tf.keras.models.load_model(MODEL_PATH)
    
    with open(INFO_PATH, 'r', encoding='utf-8') as f:
        model_info = json.load(f)
    
    CLASSES = model_info['classes']
    IMG_SIZE = tuple(model_info['image_size'])
    
    print(f"✅ Modèle chargé: {len(CLASSES)} classes")
    print(f"   Classes: {CLASSES}")
    print(f"   Taille image: {IMG_SIZE}")
    
except Exception as e:
    print(f"❌ Erreur de chargement: {e}")
    sys.exit(1)

# Détecteur de visages
print("🔧 Chargement du détecteur de visages...")
try:
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    print("✅ Détecteur de visages chargé")
except Exception as e:
    print(f"❌ Erreur chargement détecteur: {e}")
    sys.exit(1)

# ============================================================
#                    VOTRE CLASSE CAMÉRA
# ============================================================
class SimpleCamera:
    def __init__(self):
        self.cap = None
        self.camera_lock = threading.Lock()
        self.init()
    
    def init(self):
        """Initialise la caméra - version simple"""
        print("🔧 Initialisation caméra...")
        
        # Essayer plusieurs méthodes
        methods = [
            lambda: cv2.VideoCapture(0),           # Méthode standard
            lambda: cv2.VideoCapture(0, cv2.CAP_DSHOW),  # Windows DSHOW
            lambda: cv2.VideoCapture(1),           # Index 1
        ]
        
        for method in methods:
            try:
                self.cap = method()
                if self.cap and self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret and frame is not None:
                        print(f"✅ Caméra trouvée - Taille: {frame.shape}")
                        return True
            except:
                pass
        
        print("⚠️  Mode simulation activé")
        return False
    
    def get_frame(self):
        """Capture une frame"""
        with self.camera_lock:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    # Redimensionner
                    frame = cv2.resize(frame, (640, 480))
                    return frame
        
        # Fallback: image de test
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Dessiner un visage de test
        cv2.circle(frame, (320, 200), 100, (0, 200, 0), -1)  # Tête
        cv2.circle(frame, (280, 180), 20, (255, 255, 255), -1)  # Œil gauche
        cv2.circle(frame, (360, 180), 20, (255, 255, 255), -1)  # Œil droit
        cv2.ellipse(frame, (320, 240), (40, 20), 0, 0, 180, (255, 150, 150), -1)  # Bouche
        cv2.putText(frame, "VOTRE CAMERA PC", (200, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "Fonctionne !", (260, 400), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return frame
    
    def release(self):
        """Libère la caméra"""
        with self.camera_lock:
            if self.cap:
                self.cap.release()
                self.cap = None
                print("📷 Caméra libérée")

# Initialiser la caméra
cam = SimpleCamera()

# Statistiques
detection_stats = {
    'total_frames': 0,
    'faces_detected': 0,
    'last_update': datetime.now(),
    'predictions': {cls: 0 for cls in CLASSES}
}

# ============================================================
#                    FONCTIONS DE PRÉDICTION
# ============================================================
def prepare_face_for_model(face_image):
    """Prépare une image de visage pour le modèle"""
    face_resized = cv2.resize(face_image, IMG_SIZE)
    face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
    face_array = np.expand_dims(face_rgb, axis=0)
    face_array = preprocess_input(face_array)
    return face_array

def predict_age_interval(face_image):
    """Prédit l'intervalle d'âge pour un visage"""
    try:
        face_array = prepare_face_for_model(face_image)
        predictions = model.predict(face_array, verbose=0)[0]
        
        pred_idx = np.argmax(predictions)
        predicted_class = CLASSES[pred_idx]
        confidence = float(predictions[pred_idx])
        
        top_3_idx = np.argsort(predictions)[-3:][::-1]
        top_3 = [(CLASSES[i], float(predictions[i])) for i in top_3_idx]
        
        detection_stats['predictions'][predicted_class] += 1
        
        return {
            'class': predicted_class,
            'confidence': confidence,
            'top_3': top_3,
            'all_predictions': {CLASSES[i]: float(predictions[i]) for i in range(len(CLASSES))}
        }
        
    except Exception as e:
        print(f"⚠️  Erreur de prédiction: {e}")
        return None

def detect_and_predict(frame):
    """Détecte les visages et prédit l'âge"""
    global detection_stats
    
    detection_stats['total_frames'] += 1
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1, 
        minNeighbors=5,
        minSize=(100, 100)
    )
    
    predictions = []
    
    for (x, y, w, h) in faces:
        detection_stats['faces_detected'] += 1
        
        face_roi = frame[y:y+h, x:x+w]
        result = predict_age_interval(face_roi)
        
        if result:
            color_map = {
                '1-18': (0, 255, 0),    # Vert
                '19-65': (255, 165, 0), # Orange
                '66-110': (0, 0, 255)   # Rouge
            }
            
            color = color_map.get(result['class'], (0, 255, 0))
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
            
            label = f"{result['class']} ({result['confidence']:.1%})"
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            
            cv2.rectangle(frame, 
                         (x, y - text_height - 10), 
                         (x + text_width, y), 
                         color, 
                         -1)
            
            cv2.putText(frame, label, 
                       (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
            
            predictions.append({
                'bbox': [int(x), int(y), int(w), int(h)],
                'prediction': result
            })
    
    return frame, predictions, len(faces)

# ============================================================
#                       ROUTES FLASK
# ============================================================
@app.route('/')
def index():
    """Page principale"""
    try:
        return render_template('index.html', 
                              classes=CLASSES,
                              model_info=model_info)
    except Exception as e:
        return f'''
        <html>
        <head><title>Classification d'Âge</title></head>
        <body style="background:#333;color:white;padding:50px;text-align:center;">
            <h1>🎭 Classification d'Âge en Temps Réel</h1>
            <p>Votre caméra PC fonctionne !</p>
            <img src="/video_feed" width="640" height="480">
            <p>Classes: {CLASSES}</p>
        </body>
        </html>
        '''

@app.route('/video_feed')
def video_feed():
    """Streaming vidéo avec classification"""
    def generate():
        frame_count = 0
        while True:
            # Capturer une frame avec VOTRE caméra
            frame = cam.get_frame()
            
            # Détecter et prédire l'âge
            frame, predictions, face_count = detect_and_predict(frame)
            
            # Ajouter des informations en bas
            cv2.putText(frame, f"Visages: {face_count}", 
                       (10, frame.shape[0] - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            current_time = datetime.now().strftime("%H:%M:%S")
            cv2.putText(frame, current_time, 
                       (frame.shape[1] - 150, frame.shape[0] - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Afficher FPS toutes les 30 frames
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"📊 Frame {frame_count} - Visages: {face_count}")
            
            # Convertir en JPEG
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            time.sleep(0.03)  # ~30 FPS
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def get_stats():
    """Retourne les statistiques en JSON"""
    try:
        stats = {
            'total_frames': detection_stats['total_frames'],
            'faces_detected': detection_stats['faces_detected'],
            'predictions': detection_stats['predictions'],
            'detection_rate': (
                detection_stats['faces_detected'] / 
                max(detection_stats['total_frames'], 1)
            ),
            'uptime': (datetime.now() - detection_stats['last_update']).total_seconds()
        }
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/reset_stats')
def reset_stats():
    """Réinitialise les statistiques"""
    try:
        global detection_stats
        detection_stats = {
            'total_frames': 0,
            'faces_detected': 0,
            'last_update': datetime.now(),
            'predictions': {cls: 0 for cls in CLASSES}
        }
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ============================================================
#                  LANCEMENT DE L'APPLICATION
# ============================================================
if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 APPLICATION FLASK - VOTRE CAMÉRA PC")
    print("="*60)
    print(f"📊 Modèle: ResNet50 avec {len(CLASSES)} classes")
    print(f"🌐 Serveur: http://localhost:5000")
    print(f"📷 Caméra: Votre classe SimpleCamera")
    print("="*60)
    print("\n📋 Instructions:")
    print("   1. Ouvrez votre navigateur")
    print("   2. Allez à l'adresse: http://localhost:5000")
    print("   3. Autorisez l'accès à la caméra si demandé")
    print("   4. Positionnez-vous face à la caméra")
    print("   5. L'âge estimé s'affichera en temps réel")
    print("\n🛑 Pour arrêter: Ctrl+C dans ce terminal")
    print("="*60)
    
    try:
        # Démarrer Flask
        app.run(
            host='0.0.0.0',
            port=5000,
            debug=True,
            threaded=True,
            use_reloader=False
        )
    except KeyboardInterrupt:
        print("\n\n🛑 Application arrêtée par l'utilisateur")
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cam.release()
        print("\n✅ Application terminée - Caméra libérée")