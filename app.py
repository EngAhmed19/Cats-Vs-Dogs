from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import io

app = FastAPI(title="Cat vs Dog Classifier", version="1.0")

model = load_model("models\\vgg_model.keras")

IMG_SIZE = 224

categories = ["Cat", "Dog"]

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # (1, IMG_SIZE, IMG_SIZE, 3)
    return img_array


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image bytes
        image_bytes = await file.read()
        
        # Preprocess
        img_array = preprocess_image(image_bytes)
        
        # Predict
        predictions = model.predict(img_array)
        predicted_class = categories[np.argmax(predictions)]
        confidence = float(np.max(predictions))
        
        return JSONResponse({
            "class": predicted_class,
            "confidence": confidence
        })
        
    except Exception as e:
        return JSONResponse({"error": str(e)})