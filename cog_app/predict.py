import os
import joblib
import numpy as np
from cog import BasePredictor, Input
from typing import List, Dict



base_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(base_dir, "..", "models")
models_dir = os.path.abspath(models_dir)   # normalize path

self.forest = joblib.load(os.path.join(models_dir, "forest.pkl"))
self.scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
self.feature_names = joblib.load(os.path.join(models_dir, "feature_names.pkl"))

class Predictor(BasePredictor):
    def setup(self) -> None:
        """Load the trained model, scaler and feature names"""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.abspath(os.path.join(base_dir, "..", "models"))

        # Load artifacts saved from your notebook
        self.forest = joblib.load(os.path.join(models_dir, "forest.pkl"))
        self.scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
        self.feature_names = joblib.load(os.path.join(models_dir, "feature_names.pkl"))

        # Class names from your dataset
        self.class_names = ["malignant", "benign"]


    def predict(
        self,
        features: List[float] = Input(
            description=(
                "List of numeric feature values in the same order as feature_names.pkl. "
                "For the Wisconsin Breast Cancer dataset this should have length equal "
                "to the number of feature names (typicall 30)."
            )
        ),
    ) -> Dict:
        """
        Run a prediction on a single feature vector.
        
        Returns a dict like:
        {
            'prediction': 'benign',
            'probabilities': {'malignant': 0.12, 'benign':0.88}
        }
        """
        # Check length
        expected = len(self.feature_names)
        if len(features) != expected:
            raise ValueError(f"Expected {expected} features, got {len(features)}.")
        
        # Convert to 2D array and scale
        x = np.array(features, dtype=float).reshape(1, -1)
        x_scaled = self.scaler.transform(x)

        # Predict
        pred_idx = int(self.forest.predict(x_scaled)[0])
        proba = self.forest.predict_proba(x_scaled)[0]

        return {
            "prediction": self.class_names[pred_idx],
            "probabilities": {
                self.class_names[i]: float(proba[i]) for i in range(len(self.class_names))
            }
        }