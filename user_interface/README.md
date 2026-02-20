# Gradio User Interface

This folder contains the `app.py` file, which launches a Gradio-based web interface for interacting with the trained machine learning model stored in `../models/`.

The interface allows users to input the 30 numerical features from the Wisconsin Breast Cancer dataset and receive a prediction (malignant or benign) along with class probabilities.

---

## Requirements

Before running the interface, ensure you have:

- Python 3.9+
- The following Python packages installed:
  - `gradio`
  - `numpy`
  - `scikit-learn`
  - `joblib`

If you are using a virtual environment (recommended), activate it before installing dependencies.

To install everything at once:

```bash
pip install gradio numpy scikit-learn joblib