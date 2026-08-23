from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.phase4_config import load_phase4_config
from core.risk.engine import FactorShrinkageRiskEngine
from core.risk.types import RiskRequest


def make_request(current_nav: float = 1.0, high_vol: bool = False) -> RiskRequest:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2023-01-02", periods=100)
    market_scale = 0.04 if high_vol else 0.008
    market = pd.Series(rng.normal(0, market_scale, len(dates)), index=dates, name="SPY")
    returns = pd.DataFrame(
        {
            "OLD_A": 1.1 * market.to_numpy() + rng.normal(0, 0.005, len(dates)),
            "OLD_B": 0.7 * market.to_numpy() + rng.normal(0, 0.004, len(dates)),
            "NEW": np.r_[np.full(92, np.nan), market.to_numpy()[-8:] + rng.normal(0, 0.006, 8)],
        },
        index=dates,
    )
    return RiskRequest(
        as_of=dates[-1], symbols=("OLD_A", "OLD_B", "NEW"), returns=returns,
        benchmark_returns=market, current_weights=(0.20, 0.20, 0.05),
        peak_nav=1.0, current_nav=current_nav, beta_priors=(1.0, 0.8, 1.2),
        annual_volatility_priors=(0.20, 0.16, 0.24),
        liquidity_trade_limits=(0.30, 0.30, 0.05),
    )


def test_factor_shrinkage_is_psd_and_uses_prior_for_new_asset() -> None:
    cfg = load_phase4_config()
    state = FactorShrinkageRiskEngine(cfg.risk).estimate(make_request())
    assert np.linalg.eigvalsh(state.covariance_matrix()).min() >= 0
    assert state.effective_observations == (100, 100, 8)
    assert state.beta_estimates[2] == 1.2
    assert state.annualized_volatility[2] > 0
    assert state.estimator == "pairwise_factor_shrinkage_psd"


def test_risk_budget_falls_during_drawdown_and_stress() -> None:
    cfg = load_phase4_config()
    normal = FactorShrinkageRiskEngine(cfg.risk).estimate(make_request())
    stress = FactorShrinkageRiskEngine(cfg.risk).estimate(make_request(current_nav=0.80, high_vol=True))
    assert stress.regime == "stressed"
    assert stress.drawdown == pytest.approx(0.20)
    assert stress.risk_budget_multiplier < normal.risk_budget_multiplier


def test_risk_request_rejects_future_data() -> None:
    request = make_request()
    future = request.returns.copy()
    future.loc[request.as_of + pd.Timedelta(days=1)] = 0.0
    try:
        RiskRequest(
            request.as_of, request.symbols, future, request.benchmark_returns,
            request.current_weights, request.peak_nav, request.current_nav,
            request.beta_priors, request.annual_volatility_priors,
            request.liquidity_trade_limits,
        )
    except ValueError as error:
        assert "future" in str(error)
    else:
        raise AssertionError("future risk data was accepted")
