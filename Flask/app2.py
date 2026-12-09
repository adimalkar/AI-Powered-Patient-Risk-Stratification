import os
from pathlib import Path
from typing import Any, Optional, Union

from flask import Flask, render_template, request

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

risk_mapping = dict(RISK_MAPPING)


def create_app(
    model: Optional[Any] = None,
    scaler: Optional[Any] = None,
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
    scaler_path: Union[str, Path] = DEFAULT_SCALER_PATH,
    template_folder: Optional[str] = 'templates',
) -> Flask:
    """Create the Flask HTML form prediction app with lazy model/scaler loading."""
    flask_app = Flask(__name__, template_folder=template_folder)
    store = ModelStore(
        model=model,
        scaler=scaler,
        model_path=model_path,
        scaler_path=scaler_path,
    )
    flask_app.extensions["risk_store"] = store

    @flask_app.route('/')
    def home():
        return render_template('index.html')

    @flask_app.route('/predict', methods=['POST'])
    def predict():
        raw_values = list(request.form.values())
        if not raw_values:
            return (
                render_template('index.html', prediction_text='Error: No input data provided'),
                400,
            )

        try:
            active_model, active_scaler = store.get()
            risk_level = predict_risk_levels(
                [raw_values],
                model=active_model,
                scaler=active_scaler,
                risk_mapping=risk_mapping,
            )[0]
            return render_template('index.html', prediction_text=f'Predicted Risk Level: {risk_level}')
        except InputValidationError as exc:
            return render_template('index.html', prediction_text=f'Error: {exc}'), 400
        except Exception:
            flask_app.logger.exception("Risk prediction failed")
            return (
                render_template('index.html', prediction_text='Error: Internal prediction error'),
                500,
            )

    return flask_app


app = create_app()

if __name__ == "__main__":
    debug_enabled = os.environ.get('FLASK_DEBUG', '').lower() in ('1', 'true', 'yes')
    app.run(debug=debug_enabled)
