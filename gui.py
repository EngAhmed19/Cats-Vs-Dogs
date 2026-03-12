import gradio as gr
import requests
from PIL import Image
import io

# URL of your FastAPI predict endpoint
API_URL = "http://127.0.0.1:8000/predict"

# Function to send image to API and return class + confidence dict
def predict_image(image):
    # Convert PIL image to bytes
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='JPEG')
    img_byte_arr = img_byte_arr.getvalue()
    
    # Send POST request to FastAPI
    files = {"file": ("image.jpg", img_byte_arr, "image/jpeg")}
    response = requests.post(API_URL, files=files)
    
    if response.status_code == 200:
        result = response.json()
        predicted_class = result['class']
        confidence = result['confidence']
        
        # Prepare data for bar chart
        bar_data = {"Cat": 0, "Dog": 0}
        bar_data[predicted_class] = confidence
        bar_data[[c for c in bar_data if c != predicted_class][0]] = 1 - confidence
        
        return predicted_class, bar_data
    else:
        return "Error", {}

# Gradio interface
iface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Textbox(label="Predicted Class"),
        gr.Label(num_top_classes=2, label="Confidence")
    ],
    title="Cat vs Dog Classifier",
)

# Launch GUI
iface.launch(share=True)