import math
from pathlib import Path
import sys
from types import SimpleNamespace

import joblib
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import Flask.app as flask_app_module
import Flask.app2 as flask_app2_module
import Flask.risk_predictor as risk_predictor
from Flask.risk_predictor import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SCALER_PATH,
    InputValidationError,
    ModelStore,
    RISK_MAPPING,
    predict_risk_levels,
    validate_feature_matrix,
)


class DummyScaler:
    def __init__(self, n_features_in=None, scale_factor=1.0, return_value=None, exc=None):
        if n_features_in is not None:
            self.n_features_in_ = n_features_in
        self.scale_factor = scale_factor
        self.return_value = return_value
        self.exc = exc
        self.seen_inputs = []

    def transform(self, X):
        self.seen_inputs.append(X)
        if self.exc is not None:
            raise self.exc
        if self.return_value is not None:
            return self.return_value
        return np.asarray(X, dtype=float) * self.scale_factor


class DummyModel:
    def __init__(self, output, exc=None):
        self.output = output
        self.exc = exc
        self.seen_inputs = []

    def predict(self, X):
        self.seen_inputs.append(X)
        if self.exc is not None:
            raise self.exc
        return self.output


def _make_template_dir(tmp_path: Path) -> str:
    tpl_dir = tmp_path / "templates"
    tpl_dir.mkdir()
    (tpl_dir / "index.html").write_text("{{ prediction_text | default('home') }}", encoding="utf-8")
    return str(tpl_dir)


def test_modules_import_lazily_without_loading_model_or_scaler():
    assert DEFAULT_MODEL_PATH == REPO_ROOT / "Flask" / "risk_stratification_model.h5"
    assert DEFAULT_SCALER_PATH == REPO_ROOT / "Flask" / "scaler.pkl"
    assert flask_app_module.app is not None
    assert flask_app2_module.app is not None
    assert flask_app_module.risk_mapping == RISK_MAPPING
    assert flask_app2_module.risk_mapping == RISK_MAPPING


def test_predict_risk_levels_batch_and_numeric_coercion():
    scaler = DummyScaler(n_features_in=3, scale_factor=0.5)
    model = DummyModel(
        np.array(
            [
                [0.80, 0.15, 0.05],
                [0.10, 0.75, 0.15],
                [0.05, 0.20, 0.75],
            ]
        )
    )
    inputs = [
        [10, "20.5", 0],
        (1, 2, 3),
        np.array([4.0, 5.0, 6.0]),
    ]

    risks = predict_risk_levels(inputs, model=model, scaler=scaler)

    assert risks == ["Low Risk", "Medium Risk", "High Risk"]
    assert np.allclose(scaler.seen_inputs[0], np.array([[10.0, 20.5, 0.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    assert np.allclose(model.seen_inputs[0], np.array([[5.0, 10.25, 0.0], [0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]))


@pytest.mark.parametrize(
    "bad_inputs",
    [
        None,
        [],
        (),
        {},
        "1,2,3",
        b"123",
        42,
        [1, 2, 3],
        [[]],
        [[1, 2], [3]],
        [[1, "abc", 3]],
        [[1, None, 3]],
        [[True, 2, 3]],
        [[False, 2, 3]],
        [[np.bool_(True), 2, 3]],
        [[math.nan, 2, 3]],
        [[math.inf, 2, 3]],
        [[-math.inf, 2, 3]],
        [[1, "nan", 3]],
        [[1, "inf", 3]],
        np.array([1.0, 2.0, 3.0]),
        np.array([[[1.0, 2.0]]]),
        np.array([[True, False, True]]),
        np.empty((0, 3)),
    ],
)
def test_validate_feature_matrix_rejects_malformed_inputs(bad_inputs):
    with pytest.raises(InputValidationError):
        validate_feature_matrix(bad_inputs)


def test_validate_feature_matrix_enforces_expected_feature_count():
    valid = validate_feature_matrix([[1, 2, 3]], expected_features=3)
    assert valid.shape == (1, 3)

    with pytest.raises(InputValidationError, match="Expected 11 features"):
        validate_feature_matrix([[1, 2, 3]], expected_features=11)


@pytest.mark.parametrize(
    "bad_scaled",
    [
        np.array([[np.nan, 0.0, 0.0]]),
        np.array([[0.0, np.inf, 0.0]]),
        np.array([0.0, 1.0, 2.0]),
        np.array([[0.0, 1.0]]),
    ],
)
def test_non_finite_or_malformed_scaled_output_raises_runtime_error(bad_scaled):
    scaler = DummyScaler(n_features_in=3, return_value=bad_scaled)
    model = DummyModel(np.array([[0.1, 0.2, 0.7]]))

    with pytest.raises(RuntimeError, match="Scaled feature matrix"):
        predict_risk_levels([[1.0, 2.0, 3.0]], model=model, scaler=scaler)
    assert model.seen_inputs == []


@pytest.mark.parametrize(
    "bad_predictions",
    [
        np.array([[math.nan, math.nan, math.nan]]),
        np.array([[0.2, math.nan, 0.8]]),
        np.array([[math.inf, 0.0, 0.0]]),
        np.array([[-0.1, 0.6, 0.5]]),
        np.array([[0.1, 1.2, 0.0]]),
        np.array([[0.0, 0.0, 0.0]]),
        np.array([0.1, 0.2, 0.7]),
        np.array([[0.5, 0.5]]),
        np.array([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]]),
        [["bad", "data", "here"]],
    ],
)
def test_malformed_or_nan_model_predictions_never_default_to_low_risk(bad_predictions):
    scaler = DummyScaler(n_features_in=3)
    model = DummyModel(bad_predictions)

    with pytest.raises(RuntimeError):
        predict_risk_levels([[1.0, 2.0, 3.0]], model=model, scaler=scaler)


def test_model_store_lazy_loads_and_caches_once(tmp_path, monkeypatch):
    scaler_file = tmp_path / "scaler.pkl"
    dummy_scaler = DummyScaler(n_features_in=2)
    joblib.dump(dummy_scaler, scaler_file)

    dummy_model = DummyModel(np.array([[0.1, 0.2, 0.7]]))
    load_calls = []

    fake_tf = SimpleNamespace(
        keras=SimpleNamespace(
            models=SimpleNamespace(
                load_model=lambda p: load_calls.append(p) or dummy_model
            )
        )
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    store = ModelStore(model_path=tmp_path / "model.h5", scaler_path=scaler_file)
    m1, s1 = store.get()
    m2, s2 = store.get()

    assert m1 is dummy_model and m2 is dummy_model
    assert s1.n_features_in_ == 2 and s2 is s1
    assert load_calls == [str(tmp_path / "model.h5")]


def test_model_store_raises_clear_error_when_artifacts_missing(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    store = ModelStore(
        model_path=tmp_path / "missing.h5",
        scaler_path=tmp_path / "missing.pkl",
    )
    with pytest.raises(RuntimeError, match="tensorflow"):
        store.get()


def test_flask_api_predict_with_real_scaler_and_dummy_model():
    real_scaler = risk_predictor.load_scaler(DEFAULT_SCALER_PATH)
    app = flask_app_module.create_app(
        model=DummyModel(np.array([[0.05, 0.15, 0.80]])),
        scaler=real_scaler,
    )
    client = app.test_client()

    valid_11_features = [[1.0, 67.0, 1.0, 0.0, 1.0, 2.0, 1.0, 228.69, 36.6, 1.0, 0.0]]
    resp = client.post("/predict", json={"inputs": valid_11_features})

    assert resp.status_code == 200
    assert resp.get_json() == {"predictions": ["High Risk"]}


@pytest.mark.parametrize(
    ("request_kwargs", "expected_error_substring"),
    [
        ({"data": "{bad-json", "content_type": "application/json"}, "Invalid or missing JSON"),
        ({"json": [1, 2, 3]}, "JSON object"),
        ({"json": {}}, "No input data provided"),
        ({"json": {"inputs": []}}, "No input data provided"),
        ({"json": {"inputs": [1, 2, 3]}}, "sequence of numbers"),
        ({"json": {"inputs": [[1, 2, 3]]}}, "Expected 11 features"),
        ({"json": {"inputs": [[True] + [1.0] * 10]}}, "finite number"),
        ({"json": {"inputs": [["nan"] + [1.0] * 10]}}, "finite"),
        ({"json": {"inputs": [["bad"] + [1.0] * 10]}}, "numeric"),
    ],
)
def test_flask_api_rejects_bad_requests_with_400(request_kwargs, expected_error_substring):
    app = flask_app_module.create_app(
        model=DummyModel(np.array([[0.1, 0.2, 0.7]])),
        scaler=DummyScaler(n_features_in=11),
    )
    client = app.test_client()

    resp = client.post("/predict", **request_kwargs)
    assert resp.status_code == 400
    body = resp.get_json()
    assert expected_error_substring in body["error"]


def test_flask_api_hides_internal_errors_and_rejects_nan_predictions():
    app = flask_app_module.create_app(
        model=DummyModel(np.array([[math.nan, math.nan, math.nan]])),
        scaler=DummyScaler(n_features_in=3),
    )
    client = app.test_client()

    resp = client.post("/predict", json={"inputs": [[1.0, 2.0, 3.0]]})
    assert resp.status_code == 500
    assert resp.get_json() == {"error": "Internal prediction error"}

    failing_app = flask_app_module.create_app(
        model=DummyModel(None, exc=ValueError("secret_internal_path=/var/private")),
        scaler=DummyScaler(n_features_in=3),
    )
    resp2 = failing_app.test_client().post("/predict", json={"inputs": [[1.0, 2.0, 3.0]]})
    assert resp2.status_code == 500
    assert "secret_internal_path" not in resp2.get_data(as_text=True)


def test_flask_app2_home_and_predict_form_endpoints(tmp_path):
    tpl_dir = _make_template_dir(tmp_path)
    app = flask_app2_module.create_app(
        model=DummyModel(np.array([[0.1, 0.7, 0.2]])),
        scaler=DummyScaler(n_features_in=3),
        template_folder=tpl_dir,
    )
    client = app.test_client()

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert home_resp.get_data(as_text=True) == "home"

    ok_resp = client.post("/predict", data={"f1": "45", "f2": "120.5", "f3": "24.2"})
    assert ok_resp.status_code == 200
    assert ok_resp.get_data(as_text=True) == "Predicted Risk Level: Medium Risk"

    empty_resp = client.post("/predict", data={})
    assert empty_resp.status_code == 400
    assert "No input data provided" in empty_resp.get_data(as_text=True)

    nan_resp = client.post("/predict", data={"f1": "nan", "f2": "120", "f3": "24"})
    assert nan_resp.status_code == 400
    assert "finite" in nan_resp.get_data(as_text=True)

    wrong_count_resp = client.post("/predict", data={"f1": "45", "f2": "120"})
    assert wrong_count_resp.status_code == 400
    assert "Expected 3 features" in wrong_count_resp.get_data(as_text=True)


def test_flask_app2_rejects_nan_model_output_and_hides_internal_errors(tmp_path):
    tpl_dir = _make_template_dir(tmp_path)
    app = flask_app2_module.create_app(
        model=DummyModel(np.array([[math.nan, math.nan, math.nan]])),
        scaler=DummyScaler(n_features_in=3),
        template_folder=tpl_dir,
    )
    resp = app.test_client().post("/predict", data={"f1": "1", "f2": "2", "f3": "3"})
    assert resp.status_code == 500
    assert resp.get_data(as_text=True) == "Error: Internal prediction error"

    failing_app = flask_app2_module.create_app(
        model=DummyModel(None, exc=RuntimeError("sensitive_stack_detail")),
        scaler=DummyScaler(n_features_in=3),
        template_folder=tpl_dir,
    )
    resp2 = failing_app.test_client().post("/predict", data={"f1": "1", "f2": "2", "f3": "3"})
    assert resp2.status_code == 500
    assert "sensitive_stack_detail" not in resp2.get_data(as_text=True)
