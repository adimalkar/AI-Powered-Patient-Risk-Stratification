from collections.abc import Mapping
import math
import pickle
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import tensorflow as tf
except ImportError:  # pragma: no cover - allows validation/unit testing without TF installed
    tf = None


FEATURE_ORDER: Tuple[str, ...] = (
    'age',
    'hypertension',
    'heart_disease',
    'avg_glucose_level',
    'bmi',
)

_CONTINUOUS_RULES: Dict[str, Tuple[float, bool, Optional[float]]] = {
    # feature: (min_value, inclusive_min, max_value)
    'age': (0.0, True, 130.0),
    'avg_glucose_level': (0.0, False, None),
    'bmi': (0.0, False, None),
}

_BINARY_FEATURES: Tuple[str, ...] = ('hypertension', 'heart_disease')


def _parse_finite_float(name: str, value: Any) -> float:
    """Coerce a raw feature value to a finite float, rejecting booleans and non-finite values."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"Feature '{name}' must be a finite number, got {type(value).__name__}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Feature '{name}' must be numeric, got {value!r}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"Feature '{name}' must be finite, got {value!r}")
    return numeric


class RiskStratificationEngine:
    """
    Inference engine for the AI-Powered Patient Risk Stratification model.
    Handles loading the pre-trained Keras ANN model and the StandardScaler,
    preprocessing incoming patient data, and executing robust predictions.
    """

    def __init__(
        self,
        model_path: str = '../risk_stratification_model.h5',
        scaler_path: str = '../scaler.pkl',
        model: Any = None,
        scaler: Any = None,
    ):
        try:
            if model is not None:
                self.model = model
            else:
                if tf is None:
                    raise ImportError("tensorflow is required to load a serialized Keras model")
                self.model = tf.keras.models.load_model(model_path)

            if scaler is not None:
                self.scaler = scaler
            else:
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Inference Engine: {str(e)}") from e

    @staticmethod
    def validate_patient_features(patient_features: Dict[str, float]) -> Dict[str, float]:
        """Validate presence, numeric types, finiteness, and clinical bounds of patient features."""
        if not isinstance(patient_features, Mapping):
            raise TypeError("patient_features must be a mapping of feature names to numeric values")

        missing = [feature for feature in FEATURE_ORDER if feature not in patient_features]
        if missing:
            raise ValueError(f"Missing required patient features: {', '.join(missing)}")

        normalized: Dict[str, float] = {}

        for feature, (min_val, inclusive_min, max_val) in _CONTINUOUS_RULES.items():
            numeric = _parse_finite_float(feature, patient_features[feature])
            below_min = numeric < min_val if inclusive_min else numeric <= min_val
            if below_min or (max_val is not None and numeric > max_val):
                op = ">=" if inclusive_min else ">"
                upper = f" and <= {max_val}" if max_val is not None else ""
                raise ValueError(f"Feature '{feature}' must be {op} {min_val}{upper}, got {numeric}")
            normalized[feature] = numeric

        for feature in _BINARY_FEATURES:
            numeric = _parse_finite_float(feature, patient_features[feature])
            if numeric not in (0.0, 1.0):
                raise ValueError(f"Feature '{feature}' must be 0 or 1, got {patient_features[feature]!r}")
            normalized[feature] = int(numeric)

        return normalized

    def preprocess_patient_data(self, patient_features: Dict[str, float]) -> np.ndarray:
        """
        Transforms raw patient json dictionary into the normalized numpy array
        expected by the Neural Network.

        Args:
            patient_features (Dict[str, float]): Dictionary containing raw medical metrics
                (e.g., age, avg_glucose_level, bmi, hypertension, heart_disease)

        Returns:
            np.ndarray: Scaled 2D array of shape (1, 5) ready for prediction
        """
        normalized = self.validate_patient_features(patient_features)
        raw_values = [[normalized[feature] for feature in FEATURE_ORDER]]
        scaled_features = np.asarray(self.scaler.transform(raw_values), dtype=float)

        if scaled_features.shape != (1, len(FEATURE_ORDER)) or not np.all(np.isfinite(scaled_features)):
            raise ValueError("Scaled feature vector contains non-finite values or has invalid shape")

        return scaled_features

    @staticmethod
    def _extract_valid_probability(raw_prediction: Any) -> float:
        """Extract and validate a single finite sigmoid probability in [0.0, 1.0]."""
        pred_array = np.asarray(raw_prediction, dtype=float)
        if pred_array.size != 1:
            raise ValueError(f"Model prediction must contain a single scalar probability, got shape {pred_array.shape}")
        probability = float(pred_array.reshape(-1)[0])
        if not math.isfinite(probability) or not (0.0 <= probability <= 1.0):
            raise ValueError(f"Model returned invalid stroke probability: {probability!r}")
        return probability

    def predict_stroke_risk(self, patient_features: Dict[str, float]) -> Dict[str, Any]:
        """
        Executes the neural network forward pass to determine stroke risk probability.

        Args:
            patient_features (Dict[str, float]): Raw patient medical data

        Returns:
            Dict[str, Any]: Risk probability and clinical stratification tier
        """
        normalized = self.validate_patient_features(patient_features)
        processed_input = self.preprocess_patient_data(normalized)

        # Output is a sigmoid probability [0.0, 1.0]
        raw_prediction = self.model.predict(processed_input, verbose=0)
        probability = self._extract_valid_probability(raw_prediction)

        # Stratify risk based on clinical thresholds
        if probability >= 0.75:
            tier = "CRITICAL_RISK"
        elif probability >= 0.40:
            tier = "MODERATE_RISK"
        else:
            tier = "LOW_RISK"

        # Determine driving clinical factors for explainability
        clinical_flags: List[str] = []
        if normalized['age'] > 65:
            clinical_flags.append("High Age (>65)")
        if normalized['hypertension'] == 1:
            clinical_flags.append("Hypertension Present")
        if normalized['heart_disease'] == 1:
            clinical_flags.append("History of Heart Disease")
        if normalized['avg_glucose_level'] > 140:
            clinical_flags.append("Elevated Glucose (>140)")

        return {
            "stroke_probability": round(probability, 4),
            "risk_tier": tier,
            "requires_immediate_attention": probability >= 0.75,
            "driving_clinical_factors": clinical_flags,
        }
