import numpy as np
import tensorflow as tf
import pickle
from typing import Dict, Any, List

class RiskStratificationEngine:
    """
    Inference engine for the AI-Powered Patient Risk Stratification model.
    Handles loading the pre-trained Keras ANN model and the StandardScaler,
    preprocessing incoming patient data, and executing robust predictions.
    """
    def __init__(self, model_path: str = '../risk_stratification_model.h5', scaler_path: str = '../scaler.pkl'):
        try:
            self.model = tf.keras.models.load_model(model_path)
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Inference Engine: {str(e)}")

    def preprocess_patient_data(self, patient_features: Dict[str, float]) -> np.ndarray:
        """
        Transforms raw patient json dictionary into the normalized numpy array
        expected by the Neural Network.
        
        Args:
            patient_features (Dict[str, float]): Dictionary containing raw medical metrics
                (e.g., age, avg_glucose_level, bmi, hypertension, heart_disease)
                
        Returns:
            np.ndarray: Scaled 1D array of features ready for prediction
        """
        # Ensure correct feature ordering as expected by the model
        feature_order = [
            'age', 'hypertension', 'heart_disease', 
            'avg_glucose_level', 'bmi'
        ]
        
        raw_values = [[patient_features.get(feature, 0.0) for feature in feature_order]]
        scaled_features = self.scaler.transform(raw_values)
        return scaled_features

    def predict_stroke_risk(self, patient_features: Dict[str, float]) -> Dict[str, Any]:
        """
        Executes the neural network forward pass to determine stroke risk probability.
        
        Args:
            patient_features (Dict[str, float]): Raw patient medical data
            
        Returns:
            Dict[str, Any]: Risk probability and clinical stratification tier
        """
        processed_input = self.preprocess_patient_data(patient_features)
        
        # Output is a sigmoid probability [0.0, 1.0]
        probability = float(self.model.predict(processed_input, verbose=0)[0][0])
        
        # Stratify risk based on clinical thresholds
        if probability >= 0.75:
            tier = "CRITICAL_RISK"
        elif probability >= 0.40:
            tier = "MODERATE_RISK"
        else:
            tier = "LOW_RISK"
            
        # Determine driving clinical factors for explainability
        clinical_flags = []
        if patient_features.get('age', 0) > 65:
            clinical_flags.append("High Age (>65)")
        if patient_features.get('hypertension', 0) == 1:
            clinical_flags.append("Hypertension Present")
        if patient_features.get('heart_disease', 0) == 1:
            clinical_flags.append("History of Heart Disease")
        if patient_features.get('avg_glucose_level', 0) > 140:
            clinical_flags.append("Elevated Glucose (>140)")
            
        return {
            "stroke_probability": round(probability, 4),
            "risk_tier": tier,
            "requires_immediate_attention": probability >= 0.75,
            "driving_clinical_factors": clinical_flags
        }
