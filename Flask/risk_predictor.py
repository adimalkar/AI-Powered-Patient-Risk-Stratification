from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

FLASK_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = FLASK_DIR / "risk_stratification_model.h5"
DEFAULT_SCALER_PATH = FLASK_DIR / "scaler.pkl"

RISK_MAPPING: Dict[int, str] = {
    0: "Low Risk",
    1: "Medium Risk",
    2: "High Risk",
}


class InputValidationError(ValueError):
    """Raised when incoming prediction request features fail validation."""


def _parse_finite_float(value: Any, row_idx: int, col_idx: int) -> float:
    """Coerce a raw feature element to a finite float, rejecting booleans and None."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise InputValidationError(
            f"Feature at row {row_idx}, column {col_idx} must be a finite number, "
            f"got {type(value).__name__}"
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(
            f"Feature at row {row_idx}, column {col_idx} must be numeric, got {value!r}"
        ) from exc
    if not math.isfinite(numeric):
        raise InputValidationError(
            f"Feature at row {row_idx}, column {col_idx} must be finite, got {value!r}"
        )
    return numeric


def validate_feature_matrix(
    inputs: Any,
    expected_features: Optional[int] = None,
) -> np.ndarray:
    """
    Validate and coerce a 2D batch of patient feature vectors into a finite float array.

    Args:
        inputs: 2D sequence or numpy array of patient feature rows.
        expected_features: Optional required feature count per row.

    Returns:
        np.ndarray: Validated 2D float64 array of shape (n_samples, n_features).
    """
    if inputs is None or isinstance(inputs, (str, bytes, Mapping)):
        raise InputValidationError("inputs must be a non-empty 2D list of numeric rows")
    if not isinstance(inputs, (Sequence, np.ndarray)):
        raise InputValidationError("inputs must be a non-empty 2D list of numeric rows")

    if isinstance(inputs, np.ndarray):
        if inputs.ndim != 2 or inputs.shape[0] == 0 or inputs.shape[1] == 0:
            raise InputValidationError(
                "inputs array must be non-empty and 2-dimensional"
            )
        rows = inputs.tolist()
    else:
        rows = list(inputs)

    if len(rows) == 0:
        raise InputValidationError("No input data provided")

    parsed_rows: List[List[float]] = []
    n_cols: Optional[int] = None

    for row_idx, row in enumerate(rows):
        if isinstance(row, (str, bytes, Mapping)) or not isinstance(row, (Sequence, np.ndarray)):
            raise InputValidationError(
                f"Each input row must be a sequence of numbers (invalid row at index {row_idx})"
            )
        row_items = row.tolist() if isinstance(row, np.ndarray) else list(row)
        if len(row_items) == 0:
            raise InputValidationError(f"Input row {row_idx} must not be empty")

        if n_cols is None:
            n_cols = len(row_items)
            if expected_features is not None and n_cols != expected_features:
                raise InputValidationError(
                    f"Expected {expected_features} features per row, got {n_cols}"
                )
        elif len(row_items) != n_cols:
            raise InputValidationError(
                f"Inconsistent feature count at row {row_idx}: expected {n_cols}, got {len(row_items)}"
            )

        parsed_rows.append(
            [
                _parse_finite_float(val, row_idx, col_idx)
                for col_idx, val in enumerate(row_items)
            ]
        )

    return np.asarray(parsed_rows, dtype=float)


def load_keras_model(model_path: Union[str, Path] = DEFAULT_MODEL_PATH) -> Any:
    """Load a serialized Keras model lazily without requiring TensorFlow at import time."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("tensorflow is required to load the Keras model") from exc

    try:
        return tf.keras.models.load_model(str(model_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to load Keras model from {model_path}") from exc


def load_scaler(scaler_path: Union[str, Path] = DEFAULT_SCALER_PATH) -> Any:
    """Load the serialized scikit-learn feature scaler lazily."""
    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("joblib is required to load the feature scaler") from exc

    try:
        return joblib.load(str(scaler_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to load feature scaler from {scaler_path}") from exc


class ModelStore:
    """Thread-safe lazy loader and container for the Flask inference model and scaler."""

    def __init__(
        self,
        model: Any = None,
        scaler: Any = None,
        model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
        scaler_path: Union[str, Path] = DEFAULT_SCALER_PATH,
    ) -> None:
        self.model = model
        self.scaler = scaler
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)
        self._lock = threading.Lock()

    def get(self) -> Tuple[Any, Any]:
        """Return `(model, scaler)`, loading missing artifacts lazily on first use."""
        if self.model is not None and self.scaler is not None:
            return self.model, self.scaler
        with self._lock:
            if self.model is None:
                self.model = load_keras_model(self.model_path)
            if self.scaler is None:
                self.scaler = load_scaler(self.scaler_path)
            return self.model, self.scaler


def predict_risk_levels(
    inputs: Any,
    model: Any,
    scaler: Any,
    risk_mapping: Mapping[int, str] = RISK_MAPPING,
) -> List[str]:
    """
    Validate inputs, scale features, run model inference, and map validated class scores.

    Rejects non-finite inputs, scaled outputs, or model predictions so invalid or NaN
    predictions never silently fall back via ``np.argmax`` to ``'Low Risk'``.
    """
    raw_expected = getattr(scaler, "n_features_in_", None)
    expected_features = int(raw_expected) if raw_expected is not None else None
    inputs_array = validate_feature_matrix(inputs, expected_features=expected_features)

    try:
        inputs_scaled = np.asarray(scaler.transform(inputs_array), dtype=float)
    except Exception as exc:
        raise RuntimeError("Feature scaling failed") from exc

    if (
        inputs_scaled.ndim != 2
        or inputs_scaled.shape != inputs_array.shape
        or not np.all(np.isfinite(inputs_scaled))
    ):
        raise RuntimeError("Scaled feature matrix is malformed or contains non-finite values")

    try:
        raw_predictions = model.predict(inputs_scaled)
    except Exception as exc:
        raise RuntimeError("Model prediction failed") from exc

    try:
        predictions = np.asarray(raw_predictions, dtype=float)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("Model returned non-numeric predictions") from exc

    expected_shape = (inputs_array.shape[0], len(risk_mapping))
    if (
        predictions.ndim != 2
        or predictions.shape != expected_shape
        or not np.all(np.isfinite(predictions))
        or np.any((predictions < 0.0) | (predictions > 1.0))
        or np.any(np.sum(predictions, axis=1) <= 0.0)
    ):
        raise RuntimeError("Model returned malformed or non-finite risk probabilities")

    predicted_classes = np.argmax(predictions, axis=1)
    risks: List[str] = []
    for cls_idx in predicted_classes:
        cls_int = int(cls_idx)
        if cls_int not in risk_mapping:
            raise RuntimeError(f"Predicted class index {cls_int} is missing from risk_mapping")
        risks.append(risk_mapping[cls_int])
    return risks
