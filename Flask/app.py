import os
from pathlib import Path
from typing import Any, Optional, Union

from flask import Flask, jsonify, request

try:
    from Flask.risk_predictor import (
        DEFAULT_MODEL_PATH,
        DEFAULT_SCALER_PATH,
        InputValidationError,
        ModelStore,
        RISK_MAPPING,
        predict_risk_levels,
    )
except ImportError:  # pragma: no cover - supports running directly inside Flask/
    from risk_predictor import (
        DEFAULT_MODEL_PATH,
        DEFAULT_SCALER_PATH,
        InputValidationError,
        ModelStore,
        RISK_MAPPING,
        predict_risk_levels,
    )

# Define the risk mapping
risk_mapping = dict(RISK_MAPPING)


def create_app(
    model: Optional[Any] = None,
    scaler: Optional[Any] = None,
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
    scaler_path: Union[str, Path] = DEFAULT_SCALER_PATH,
) -> Flask:
    """Create the Flask JSON prediction API app with lazy model/scaler loading."""
    flask_app = Flask(__name__)
    store = ModelStore(
        model=model,
        scaler=scaler,
        model_path=model_path,
        scaler_path=scaler_path,
    )
    flask_app.extensions["risk_store"] = store

    @flask_app.route('/predict', methods=['POST'])
    def predict():
        data = request.get_json(force=True, silent=True)
        if data is None:
            return jsonify({'error': 'Invalid or missing JSON payload'}), 400
        if not isinstance(data, dict):
            return jsonify({'error': 'Request payload must be a JSON object'}), 400

        inputs = data.get('inputs')
        if inputs is None or (isinstance(inputs, (list, tuple)) and len(inputs) == 0):
            return jsonify({'error': 'No input data provided'}), 400

        try:
            active_model, active_scaler = store.get()
            predicted_risks = predict_risk_levels(
                inputs,
                model=active_model,
                scaler=active_scaler,
                risk_mapping=risk_mapping,
            )
            return jsonify({'predictions': predicted_risks})
        except InputValidationError as exc:
            return jsonify({'error': str(exc)}), 400
        except Exception:
            flask_app.logger.exception("Risk prediction failed")
            return jsonify({'error': 'Internal prediction error'}), 500

    return flask_app


app = create_app()

if __name__ == '__main__':
    debug_enabled = os.environ.get('FLASK_DEBUG', '').lower() in ('1', 'true', 'yes')
    app.run(debug=debug_enabled)
