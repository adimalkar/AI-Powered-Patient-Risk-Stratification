import math
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import backend.inference as inference_module
from backend.inference import FEATURE_ORDER, RiskStratificationEngine


class DummyScaler:
    def __init__(self, scale_factor: float = 1.0, return_value=None):
        self.scale_factor = scale_factor
        self.return_value = return_value
        self.seen_inputs = []

    def transform(self, X):
        self.seen_inputs.append(X)
        if self.return_value is not None:
            return self.return_value
        return np.asarray(X, dtype=float) * self.scale_factor


class DummyModel:
    def __init__(self, output):
        self.output = output
        self.seen_inputs = []

    def predict(self, X, verbose=0):
        self.seen_inputs.append((X, verbose))
        return self.output


def make_valid_patient(**overrides):
    patient = {
        "age": 54.0,
        "hypertension": 0,
        "heart_disease": 0,
        "avg_glucose_level": 110.5,
        "bmi": 26.4,
    }
    patient.update(overrides)
    return patient


@pytest.mark.parametrize(
    ("probability", "expected_tier", "expected_attention"),
    [
        (0.0, "LOW_RISK", False),
        (0.3999, "LOW_RISK", False),
        (0.40, "MODERATE_RISK", False),
        (0.7499, "MODERATE_RISK", False),
        (0.75, "CRITICAL_RISK", True),
        (0.91234, "CRITICAL_RISK", True),
        (1.0, "CRITICAL_RISK", True),
    ],
)
def test_predict_stroke_risk_tiers_and_rounding(probability, expected_tier, expected_attention):
    engine = RiskStratificationEngine(
        model=DummyModel(np.array([[probability]])),
        scaler=DummyScaler(),
    )

    result = engine.predict_stroke_risk(make_valid_patient())

    assert result["stroke_probability"] == round(probability, 4)
    assert result["risk_tier"] == expected_tier
    assert result["requires_immediate_attention"] is expected_attention
    assert result["driving_clinical_factors"] == []


def test_preprocess_enforces_exact_feature_order_and_numeric_coercion():
    scaler = DummyScaler(scale_factor=0.5)
    engine = RiskStratificationEngine(model=DummyModel([[0.2]]), scaler=scaler)

    # Shuffled key order and numeric string inputs
    patient = {
        "bmi": "24.5",
        "avg_glucose_level": "145.0",
        "heart_disease": "1",
        "hypertension": 0.0,
        "age": "70",
    }

    scaled = engine.preprocess_patient_data(patient)

    assert FEATURE_ORDER == ("age", "hypertension", "heart_disease", "avg_glucose_level", "bmi")
    assert scaler.seen_inputs == [[[70.0, 0, 1, 145.0, 24.5]]]
    assert np.allclose(scaled, np.array([[35.0, 0.0, 0.5, 72.5, 12.25]]))

    result = engine.predict_stroke_risk(patient)
    assert result["driving_clinical_factors"] == [
        "High Age (>65)",
        "History of Heart Disease",
        "Elevated Glucose (>140)",
    ]


def test_explainability_flag_thresholds():
    engine = RiskStratificationEngine(model=DummyModel([[0.5]]), scaler=DummyScaler())

    boundary_off = engine.predict_stroke_risk(
        make_valid_patient(age=65.0, hypertension=0, heart_disease=0, avg_glucose_level=140.0)
    )
    assert boundary_off["driving_clinical_factors"] == []

    all_on = engine.predict_stroke_risk(
        make_valid_patient(age=65.1, hypertension=1, heart_disease=1, avg_glucose_level=140.1)
    )
    assert all_on["driving_clinical_factors"] == [
        "High Age (>65)",
        "Hypertension Present",
        "History of Heart Disease",
        "Elevated Glucose (>140)",
    ]


@pytest.mark.parametrize("bad_container", [None, [], "age=50", 42])
def test_non_mapping_patient_features_raises_type_error(bad_container):
    engine = RiskStratificationEngine(model=DummyModel([[0.1]]), scaler=DummyScaler())
    with pytest.raises(TypeError, match="mapping"):
        engine.predict_stroke_risk(bad_container)


@pytest.mark.parametrize(
    "missing_key",
    ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"],
)
def test_missing_required_feature_raises_value_error(missing_key):
    engine = RiskStratificationEngine(model=DummyModel([[0.1]]), scaler=DummyScaler())
    patient = make_valid_patient()
    del patient[missing_key]

    with pytest.raises(ValueError, match=missing_key):
        engine.preprocess_patient_data(patient)


def test_empty_patient_features_raises_value_error():
    engine = RiskStratificationEngine(model=DummyModel([[0.1]]), scaler=DummyScaler())
    with pytest.raises(ValueError, match="Missing required patient features"):
        engine.predict_stroke_risk({})


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("age", None),
        ("age", True),
        ("age", "not-a-number"),
        ("age", float("nan")),
        ("age", float("inf")),
        ("age", -0.1),
        ("age", 130.1),
        ("avg_glucose_level", 0.0),
        ("avg_glucose_level", -15.0),
        ("avg_glucose_level", float("nan")),
        ("bmi", 0.0),
        ("bmi", -3.2),
        ("bmi", float("-inf")),
        ("hypertension", True),
        ("hypertension", 2),
        ("hypertension", -1),
        ("hypertension", 0.5),
        ("heart_disease", None),
        ("heart_disease", "yes"),
        ("heart_disease", 3),
    ],
)
def test_invalid_feature_values_raise_value_error(field, bad_value):
    engine = RiskStratificationEngine(model=DummyModel([[0.1]]), scaler=DummyScaler())
    with pytest.raises(ValueError):
        engine.predict_stroke_risk(make_valid_patient(**{field: bad_value}))


def test_infant_zero_age_is_accepted():
    engine = RiskStratificationEngine(model=DummyModel([[0.05]]), scaler=DummyScaler())
    result = engine.predict_stroke_risk(make_valid_patient(age=0.0))
    assert result["risk_tier"] == "LOW_RISK"


@pytest.mark.parametrize(
    "bad_scaled",
    [
        np.array([[np.nan, 0.0, 0.0, 1.0, 1.0]]),
        np.array([[0.0, np.inf, 0.0, 1.0, 1.0]]),
        np.array([[0.0, 1.0, 2.0]]),
    ],
)
def test_non_finite_or_malformed_scaled_output_rejected(bad_scaled):
    engine = RiskStratificationEngine(
        model=DummyModel([[0.1]]),
        scaler=DummyScaler(return_value=bad_scaled),
    )
    with pytest.raises(ValueError, match="Scaled feature vector"):
        engine.predict_stroke_risk(make_valid_patient())


@pytest.mark.parametrize(
    "bad_prediction",
    [
        np.array([[math.nan]]),
        np.array([[math.inf]]),
        np.array([[-math.inf]]),
        np.array([[-0.01]]),
        np.array([[1.01]]),
        np.array([]),
        np.array([[0.1, 0.2, 0.7]]),
    ],
)
def test_invalid_model_probability_rejected_never_defaults_to_low_risk(bad_prediction):
    engine = RiskStratificationEngine(
        model=DummyModel(bad_prediction),
        scaler=DummyScaler(),
    )
    with pytest.raises(ValueError):
        engine.predict_stroke_risk(make_valid_patient())


def test_init_loads_model_and_scaler_via_tf_and_pickle(tmp_path, monkeypatch):
    scaler_file = tmp_path / "scaler.pkl"
    dummy_scaler = DummyScaler()
    with open(scaler_file, "wb") as f:
        pickle.dump(dummy_scaler, f)

    dummy_model = DummyModel([[0.82]])
    loaded_paths = []
    fake_tf = SimpleNamespace(
        keras=SimpleNamespace(
            models=SimpleNamespace(
                load_model=lambda p: loaded_paths.append(p) or dummy_model
            )
        )
    )
    monkeypatch.setattr(inference_module, "tf", fake_tf)

    engine = RiskStratificationEngine(
        model_path="fake_model.h5",
        scaler_path=str(scaler_file),
    )
    assert loaded_paths == ["fake_model.h5"]
    res = engine.predict_stroke_risk(make_valid_patient(age=72))
    assert res["risk_tier"] == "CRITICAL_RISK"


def test_init_raises_runtime_error_when_tensorflow_missing(monkeypatch):
    monkeypatch.setattr(inference_module, "tf", None)
    with pytest.raises(RuntimeError, match="Failed to initialize Inference Engine"):
        RiskStratificationEngine(model_path="missing.h5", scaler_path="missing.pkl")
