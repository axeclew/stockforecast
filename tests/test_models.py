from __future__ import annotations

import numpy as np
import pytest

from stockforecast.models import MODEL_NAMES, fit_model, get_model


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_fits_and_predicts(dataset, name):
    features = dataset.drop(columns="target")
    target = dataset["target"].to_numpy()
    split = 450

    model = fit_model(name, features.iloc[:split], target[:split])
    predictions = model.predict(features.iloc[split : split + 20])

    assert len(predictions) == 20
    assert np.isfinite(predictions).all()


def test_naive_always_predicts_zero(dataset):
    features = dataset.drop(columns="target")
    target = dataset["target"].to_numpy()
    model = fit_model("naive", features.iloc[:400], target[:400])
    assert np.allclose(model.predict(features.iloc[400:420]), 0.0)


def test_mean_model_predicts_training_mean(dataset):
    features = dataset.drop(columns="target")
    target = dataset["target"].to_numpy()
    model = fit_model("mean", features.iloc[:400], target[:400])
    predictions = model.predict(features.iloc[400:420])
    assert np.allclose(predictions, model.constant_)
    assert model.constant_ == pytest.approx(np.mean(target[:400]))


def test_unknown_model_name_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        get_model("not-a-model")