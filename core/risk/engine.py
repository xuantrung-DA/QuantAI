"""Causal factor-prior covariance shrinkage for mature and cold-start assets."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from core.phase4_config import RiskEngineSettings
from core.risk.types import RiskRequest, RiskState


class FactorShrinkageRiskEngine:
    """Blend pairwise sample covariance into a one-factor peer-informed prior.

    Sparse/new assets receive beta and volatility priors. As pairwise overlap grows,
    each covariance entry moves smoothly toward its local sample estimate.
    """

    def __init__(self, settings: RiskEngineSettings) -> None:
        self.settings = settings

    @staticmethod
    def _project_psd(matrix: np.ndarray, floor: float) -> np.ndarray:
        symmetric = 0.5 * (matrix + matrix.T)
        values, vectors = np.linalg.eigh(symmetric)
        values = np.maximum(values, floor)
        return (vectors * values) @ vectors.T

    def estimate(self, request: RiskRequest) -> RiskState:
        cfg = self.settings
        returns = request.returns.astype(float).replace([np.inf, -np.inf], np.nan)
        benchmark = request.benchmark_returns.astype(float).replace([np.inf, -np.inf], np.nan)
        benchmark = benchmark.loc[benchmark.index <= request.as_of]
        daily_market_variance = float(benchmark.var(ddof=1))
        if not math.isfinite(daily_market_variance) or daily_market_variance < cfg.variance_floor:
            median_prior = float(np.median(request.annual_volatility_priors))
            daily_market_variance = max((median_prior**2) / cfg.annualization, cfg.variance_floor)

        counts = tuple(int(returns[symbol].count()) for symbol in request.symbols)
        betas: list[float] = []
        residual_variances: list[float] = []
        for index, symbol in enumerate(request.symbols):
            paired = pd.concat([returns[symbol], benchmark.rename("benchmark")], axis=1).dropna()
            prior_beta = float(request.beta_priors[index])
            if len(paired) >= cfg.minimum_observations and paired["benchmark"].var(ddof=1) > cfg.variance_floor:
                local_beta = float(paired.cov().iloc[0, 1] / paired["benchmark"].var(ddof=1))
                reliability = len(paired) / (len(paired) + cfg.shrinkage_strength)
                beta = reliability * local_beta + (1.0 - reliability) * prior_beta
            else:
                beta = prior_beta
            betas.append(beta)

            prior_total_variance = (request.annual_volatility_priors[index] ** 2) / cfg.annualization
            prior_residual = max(
                prior_total_variance - prior_beta**2 * daily_market_variance,
                cfg.variance_floor,
            )
            if len(paired) >= cfg.minimum_observations:
                residual = paired[symbol] - beta * paired["benchmark"]
                local_residual = float(residual.var(ddof=1))
                reliability = len(residual) / (len(residual) + cfg.shrinkage_strength)
                residual_variance = reliability * max(local_residual, cfg.variance_floor) + (1.0 - reliability) * prior_residual
            else:
                residual_variance = prior_residual
            residual_variances.append(max(residual_variance, cfg.variance_floor))

        beta_array = np.asarray(betas)
        factor_prior = np.outer(beta_array, beta_array) * daily_market_variance
        factor_prior += np.diag(residual_variances)
        sample = returns.cov(min_periods=2).to_numpy(dtype=float)
        valid = returns.notna().astype(int)
        overlaps = valid.T.dot(valid).to_numpy(dtype=float)
        reliability = overlaps / (overlaps + cfg.shrinkage_strength)
        reliability[overlaps < cfg.minimum_observations] = 0.0
        sample = np.where(np.isfinite(sample), sample, factor_prior)
        daily_covariance = reliability * sample + (1.0 - reliability) * factor_prior
        annualized = self._project_psd(
            daily_covariance * cfg.annualization,
            cfg.variance_floor * cfg.annualization,
        )
        volatilities = np.sqrt(np.maximum(np.diag(annualized), 0.0))
        weights = np.asarray(request.current_weights, dtype=float)
        portfolio_variance = float(weights @ annualized @ weights)
        portfolio_volatility = math.sqrt(max(portfolio_variance, 0.0))
        drawdown = max(0.0, min(1.0, 1.0 - request.current_nav / request.peak_nav))
        market_volatility = math.sqrt(daily_market_variance * cfg.annualization)

        volatility_multiplier = min(
            1.0,
            cfg.target_portfolio_volatility / portfolio_volatility
            if portfolio_volatility > 0 else 1.0,
        )
        if drawdown <= cfg.drawdown_soft_limit:
            drawdown_multiplier = 1.0
        elif drawdown >= cfg.drawdown_hard_limit:
            drawdown_multiplier = 0.10
        else:
            progress = (drawdown - cfg.drawdown_soft_limit) / (
                cfg.drawdown_hard_limit - cfg.drawdown_soft_limit
            )
            drawdown_multiplier = 1.0 - 0.90 * progress
        stressed = market_volatility >= cfg.stress_market_volatility
        regime_multiplier = cfg.stressed_regime_multiplier if stressed else 1.0
        risk_budget = max(0.0, min(volatility_multiplier, drawdown_multiplier, regime_multiplier))

        return RiskState(
            as_of=request.as_of,
            symbols=request.symbols,
            annualized_covariance=tuple(tuple(float(value) for value in row) for row in annualized),
            annualized_volatility=tuple(float(value) for value in volatilities),
            effective_observations=counts,
            beta_estimates=tuple(float(value) for value in betas),
            current_portfolio_volatility=float(portfolio_volatility),
            drawdown=float(drawdown),
            regime="stressed" if stressed else "normal",
            risk_budget_multiplier=float(risk_budget),
            liquidity_trade_limits=request.liquidity_trade_limits,
            estimator="pairwise_factor_shrinkage_psd",
            diagnostics=(
                ("market_volatility", float(market_volatility)),
                ("volatility_multiplier", float(volatility_multiplier)),
                ("drawdown_multiplier", float(drawdown_multiplier)),
                ("regime_multiplier", float(regime_multiplier)),
                ("minimum_eigenvalue", float(np.linalg.eigvalsh(annualized).min())),
            ),
        )
