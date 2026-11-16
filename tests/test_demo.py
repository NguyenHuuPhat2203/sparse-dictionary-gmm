from pathlib import Path

import pandas as pd
import pytest

from sparse_dictionary_gmm import demo

APP = Path(__file__).resolve().parents[1] / "app"
MODEL = demo.load_model(APP / "model.joblib")


@pytest.mark.parametrize("name", sorted(MODEL["samples"]))
def test_demo_matches_the_training_pipeline(name):
    """Raw readings -> cleaning -> sparse codes -> fitted models gives what training gave this test
    household from data/processed (expectations recorded by `sdgmm train`)."""
    expected = MODEL["samples"][name]
    result = demo.analyse(demo.read_raw(APP / "samples" / name), 2013, MODEL)

    posterior = result["segment_posterior"]
    assert posterior.argmax() == expected["segment"]
    assert posterior.max() == pytest.approx(expected["segment_posterior"], abs=1e-6)
    assert result["acorn_proba"].idxmax() == expected["acorn_predicted"]


@pytest.mark.parametrize("name", sorted(MODEL["samples"]))
def test_forecast_matches_the_training_pipeline(name):
    """Forecasting 2013 from the 2012 readings gives the trained forecast's test predictions for this household."""
    expected = MODEL["samples"][name]
    result = demo.forecast(demo.read_raw(APP / "samples" / name), 2013, MODEL)
    p = pd.Series(result["p"], index=result["dates"])
    days = pd.Timestamp("2013-01-01") + pd.to_timedelta(expected["forecast_days"], unit="D")
    assert p.reindex(days).to_numpy() == pytest.approx(expected["forecast_p"], abs=1e-5)
