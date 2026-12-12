"""Integration smoke & interaction tests for all Streamlit pages via AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def test_landing_page_renders() -> None:
    at = AppTest.from_file(ROOT / "app.py", default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.metric) == 4


def test_probability_simulator_page_and_interactions() -> None:
    at = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
    at.switch_page("pages/1_Probability_Simulator.py").run()
    assert not at.exception
    at.slider(key="coin_n_tosses").set_value(10000).run()
    assert not at.exception
    # Test Teach Mode check button interaction
    check_btns = [b for b in at.button if b.label == "Check Answer"]
    assert len(check_btns) >= 3
    check_btns[0].click().run()
    assert not at.exception


def test_distributions_page_all_distributions() -> None:
    at = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
    at.switch_page("pages/2_Distributions.py").run()
    assert not at.exception
    for dist in [
        "Bernoulli Distribution",
        "Binomial Distribution",
        "Normal Distribution",
        "Poisson Distribution",
        "Uniform Distribution",
    ]:
        at.selectbox[0].select(dist).run()
        assert not at.exception


def test_clt_page_renders_and_updates() -> None:
    at = AppTest.from_file(ROOT / "app.py", default_timeout=20).run()
    at.switch_page("pages/3_Central_Limit_Theorem.py").run()
    assert not at.exception
    at.selectbox[0].select("Bimodal Mixture").run()
    assert not at.exception


def test_statistical_analysis_page_and_missing_values_mode() -> None:
    at = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
    at.switch_page("pages/4_Statistical_Analysis.py").run()
    assert not at.exception
    at.radio(key="stat_data_source").set_value("Built-in Dataset (With Missing Values)").run()
    assert not at.exception


def test_regression_page_and_synthetic_mode() -> None:
    at = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
    at.switch_page("pages/5_Regression.py").run()
    assert not at.exception
    at.radio[0].set_value("Synthetic Linear Data Generator").run()
    assert not at.exception


def test_quiz_page_submit_and_retry() -> None:
    at = AppTest.from_file(ROOT / "app.py", default_timeout=15).run()
    at.switch_page("pages/6_Quiz.py").run()
    assert not at.exception
    submit_btns = [b for b in at.button if "Submit Quiz" in b.label]
    assert len(submit_btns) == 1
    submit_btns[0].click().run()
    assert not at.exception
    retry_btns = [b for b in at.button if "Retry" in b.label]
    assert len(retry_btns) == 1
    retry_btns[0].click().run()
    assert not at.exception
