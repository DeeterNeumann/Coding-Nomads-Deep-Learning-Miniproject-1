import gradio as gr
import numpy as np
import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

print(BASE_DIR)

# Load model + scaler + features
forest = joblib.load(os.path.join(PARENT_DIR, "models", "forest.pkl"))
scaler = joblib.load(os.path.join(PARENT_DIR, "models", "scaler.pkl"))
feature_names = joblib.load(os.path.join(PARENT_DIR, "models", "feature_names.pkl"))

# class names from dataset
class_names = ["malignant", "benign"] # fixed for this dataset

# Prediction function used by Gradio
def predict_diagnosis(*features):
    x = np.array(features, dytpe=float).reshape(1, -1)
    x_scaled = scaler.transform(x)

    pred_idx = forest.predict(x_scaled)[0]
    proba = forest.predict_proba(x_scaled)[0]

    result_text = f"Predicted diagnosis: **{class_names[pred_idx]}**"
    proba_dict = {class_names[i]: float(proba[i]) for i in range(len(class_names))}

    return result_text, proba_dict

# Build UI inputs (one per feature)
inputs = [gr.Number(label=name) for name in feature_names]

# Optionally: pre-filled examples using zeros or dummy numbers
examples = [ [0]*len(feature_names) ] 

# Create Gradio Interface
demo = gr.Interface(
    fn=predict_diagnosis,
    inputs=inputs,
    outputs=[
        gr.Markdown(label="Prediction"),
        gr.JSON(label="Probabilities"),
    ],
    examples=examples,
    title="Breast Cancer Diagnosis Predictor",
    description="Enter the 30 number feature values and get Random Forest prediction.",
)

if __name__ == "__main__":
    demo.launch(share=True)


# streamlit frontend
# fastapi backend
# connect them

# huggingface spaces

# loaded model in eval mode

