from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf
from PIL import Image
import io
import numpy as np
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))                  
project_root = os.path.abspath(os.path.join(current_dir, '..'))    
sys.path.append(project_root) 

from src.ensemble import *


app = Flask(__name__)
CORS(app)

# Directory containing app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Models directory
MODELS_DIR = os.path.join(BASE_DIR, '..', 'saved_models')

# Load the trained model
model_dens = tf.keras.models.load_model(os.path.join(MODELS_DIR, 'densenet169_best.keras'))
model_inception = tf.keras.models.load_model(os.path.join(MODELS_DIR, 'inceptionv3_best.keras'))
model_xception = tf.keras.models.load_model(os.path.join(MODELS_DIR, 'xception_best.keras'))

def lire_image(fichier) -> np.ndarray:

    image = Image.open(io.BytesIO(fichier))
    image = image.convert("RGB")
    image = image.resize((128, 128))

    image = np.array(image, dtype=np.float32)

    image = np.expand_dims(image, axis=0)

    return image

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    fichier = request.files['file']
    image = lire_image(fichier.read())
    #prediction = modele.predict(image)
    res1 = model_dens.predict(image)
    res2 = model_inception.predict(image) 
    res3 = model_xception.predict(image)
    predictedClass = doFusion_single(res1,res2,res3,class_no=5)
    resultat = "Abnormal" if predictedClass in (0, 1) else "Normal or benign"
    return jsonify({"prediction": resultat})

if __name__ == '__main__':
    app.run(debug=True)
