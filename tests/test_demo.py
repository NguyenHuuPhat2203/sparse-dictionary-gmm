from pathlib import Path

import pytest

from sparse_dictionary_gmm import demo

APP = Path(__file__).resolve().parents[1] / "app"
MODEL = demo.load_model(APP / "model.joblib")


@pytest.mark.parametrize("name", sorted(MODEL["samples"]))
def test_demo_matches_the_training_pipeline(name):
    """Raw 15-minute readings -> cleaning -> sparse codes -> fitted models gives what training gave this test
    household from data/processed (expectations recorded by `sdgmm train`)."""
    expected = MODEL["samples"][name]
    result = demo.analyse(demo.read_raw(APP / "samples" / name), 2024, MODEL)

    posterior = result["segment_posterior"]
    assert posterior.argmax() == expected["segment"]
    assert posterior.max() == pytest.approx(expected["segment_posterior"], abs=1e-6)
    for target, p in result["equipment"].items():
        assert p == pytest.approx(expected[f"p_{target}"], abs=1e-6)
