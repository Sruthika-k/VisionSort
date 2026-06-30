import os
import numpy as np
import tensorflow as tf
import gradio as gr
from PIL import Image

# Define class names
CLASS_NAMES = ['Cardboard', 'Glass', 'Metal', 'Paper', 'Plastic', 'Trash']

# Resolve path to the model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'EfficientNetV2B2.keras')

model = None
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
else:
    print(f"Warning: Model not found at {MODEL_PATH}. Please train the model using the notebook first.")

def predict(image):
    if model is None:
        return {"Error: Model not trained/found": 1.0}
    
    if image is None:
        return {}

    try:
        # Resize image to match model input shape (124, 124)
        image = Image.fromarray(image).convert('RGB')
        image = image.resize((124, 124))
        
        # Convert image to numpy array and add batch dimension
        img_array = np.array(image)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict
        predictions = model.predict(img_array)[0]
        
        # Format predictions for Gradio
        results = {CLASS_NAMES[i]: float(predictions[i]) for i in range(len(CLASS_NAMES))}
        return results
    except Exception as e:
        return {f"Error: {str(e)}": 1.0}

# Define a custom dark theme
custom_theme = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont('Inter'), 'ui-sans-serif', 'system-ui', 'sans-serif'],
).set(
    body_background_fill="*neutral_950",
    body_text_color="white",
    background_fill_primary="*neutral_900",
    background_fill_secondary="*neutral_800",
    border_color_accent="*primary_500",
    color_accent_soft="*primary_500",
)

# Build Gradio UI
with gr.Blocks(theme=custom_theme, title="VisionSort") as demo:
    gr.Markdown("<h1 style='text-align: center; color: #10b981;'>🌍 VisionSort AI</h1>")
    gr.Markdown("<p style='text-align: center; font-size: 1.1em; color: #94a3b8;'>Intelligent Multi-Category Waste Classification System</p>")
    gr.Markdown("<hr style='border-color: #334155;'/>")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📸 Upload Image")
            image_input = gr.Image(label="Waste Image", show_label=False)
            predict_button = gr.Button("♻️ Classify Waste", variant="primary", size="lg")
        
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Classification Results")
            label_output = gr.Label(num_top_classes=3, label="Confidence Percentage", show_label=False)
            
    gr.Markdown("<br><p style='text-align: center; font-size: 0.9em; color: #64748b;'>Supports: Cardboard, Glass, Metal, Paper, Plastic, Trash</p>")

    # Wire up the button
    predict_button.click(fn=predict, inputs=image_input, outputs=label_output)
    
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
