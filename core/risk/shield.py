"""Convex projection from proposed weights into the admissible risk set."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

try:  # cvxpy is preferred but the deterministic SciPy fallback is fully supported.
    import cvxpy as cp
except ImportError:  # pragma: no cover - environment dependent
    cp = None  # type: ignore[assignment]

from core.portfolio.types import PortfolioState, ProposedAllocation
from core.risk.types import (
    ConstraintViolation,
    RiskState,
    ShieldConstraints,
    ShieldResult,
)


class ConvexRiskShield:
    """Final safety boundary independent of deterministic/RL policy internals."""

    def __init__(self, constraints: ShieldConstraints) -> None:
        self.constraints = constraints

    def _effective_limits(self, risk: RiskState) -> tuple[float, float, float]:
        budget = risk.risk_budget_multiplier
        gross = self.constraints.maximum_gross_leverage * budget
        net = min(self.constraints.maximum_net_exposure, gross)
        volatility = self.constraints.maximum_portfolio_volatility * max(budget, 1e-6)
        return gross, net, volatility

    def violations(
        self,
        weights: np.ndarray,
        portfolio: PortfolioState,
        risk: RiskState,
    ) -> tuple[ConstraintViolation, ...]:
        cfg = self.constraints
        current = np.asarray(portfolio.current_weights, dtype=float)
        gross_limit, net_limit, volatility_limit = self._effective_limits(risk)
        covariance = risk.covariance_matrix()
        violations: list[ConstraintViolation] = []
        if cfg.long_only:
            amount = max(0.0, float(-weights.min()))
            if amount > 1e-7:
                violations.append(ConstraintViolation("long_only", amount))
        lower = max(0.0, cfg.minimum_weight) if cfg.long_only else cfg.minimum_weight
        amount = max(0.0, float(np.max(lower - weights)))
        if amount > 1e-7:
            violations.append(ConstraintViolation("minimum_weight", amount))
        amount = max(0.0, float(np.max(weights - cfg.maximum_weight)))
        if amount > 1e-7:
            violations.append(ConstraintViolation("maximum_weight", amount))
        gross = float(np.abs(weights).sum())
        if gross > gross_limit + 1e-7:
            violations.append(ConstraintViolation("gross_leverage", gross - gross_limit))
        net = abs(float(weights.sum()))
        if net > net_limit + 1e-7:
            violations.append(ConstraintViolation("net_exposure", net - net_limit))
        cash = 1.0 - float(weights.sum())
        if cash < cfg.minimum_cash_weight - 1e-7:
            violations.append(ConstraintViolation("minimum_cash", cfg.minimum_cash_weight - cash))
        turnover = float(np.abs(weights - current).sum())
        if turnover > cfg.maximum_turnover + 1e-7:
            violations.append(ConstraintViolation("turnover", turnover - cfg.maximum_turnover))
        liquidity = np.asarray(risk.liquidity_trade_limits, dtype=float)
        liquidity_excess = np.abs(weights - current) - liquidity
        amount = max(0.0, float(liquidity_excess.max()))
        if amount > 1e-7:
            violations.append(ConstraintViolation("liquidity", amount))
        portfolio_volatility = math.sqrt(max(float(weights @ covariance @ weights), 0.0))
        if portfolio_volatility > volatility_limit + 1e-7:
            violations.append(
                ConstraintViolation("portfolio_volatility", portfolio_volatility - volatility_limit)
            )
        return tuple(violations)

    def _solve(
        self,
        proposed: np.ndarray,
        portfolio: PortfolioState,
        risk: RiskState,
        include_operational: bool,
    ) -> tuple[np.ndarray | None, str]:
        cfg = self.constraints
        size = len(proposed)
        current = np.asarray(portfolio.current_weights, dtype=float)
        covariance = risk.covariance_matrix()
        gross_limit, net_limit, volatility_limit = self._effective_limits(risk)
        lower = max(0.0, cfg.minimum_weight) if cfg.long_only else cfg.minimum_weight
        if cp is None:
            return self._solve_scipy(
                proposed, current, covariance, risk, include_operational,
                lower, gross_limit, net_limit, volatility_limit,
            )
        weights = cp.Variable(size)
        constraints = [
            weights >= lower,
            weights <= cfg.maximum_weight,
            cp.norm1(weights) <= gross_limit,
            cp.abs(cp.sum(weights)) <= net_limit,
            cp.sum(weights) <= 1.0 - cfg.minimum_cash_weight,
            cp.quad_form(weights, cp.psd_wrap(covariance)) <= volatility_limit**2,
        ]
        if include_operational:
            constraints.extend(
                [
                    cp.norm1(weights - current) <= cfg.maximum_turnover,
                    cp.abs(weights - current) <= np.asarray(risk.liquidity_trade_limits),
                ]
            )
        objective = cp.Minimize(cp.sum_squares(weights - proposed))
        problem = cp.Problem(objective, constraints)
        solvers = tuple(dict.fromkeys((cfg.solver, "CLARABEL", "SCS")))
        last_status = "solver_error"
        for solver in solvers:
            if solver not in cp.installed_solvers():
                continue
            try:
                problem.solve(solver=solver, warm_start=True, verbose=False)
            except cp.error.SolverError:
                continue
            last_status = str(problem.status)
            if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and weights.value is not None:
                return np.asarray(weights.value, dtype=float).reshape(-1), last_status
        return None, last_status

    def _solve_scipy(
        self,
        proposed: np.ndarray,
        current: np.ndarray,
        covariance: np.ndarray,
        risk: RiskState,
        include_operational: bool,
        lower: float,
        gross_limit: float,
        net_limit: float,
        volatility_limit: float,
    ) -> tuple[np.ndarray | None, str]:
        """SLSQP fallback used when the optional cvxpy wheel is unavailable."""
        cfg = self.constraints
        constraints = [
            {"type": "ineq", "fun": lambda value: gross_limit - np.abs(value).sum()},
            {"type": "ineq", "fun": lambda value: net_limit - abs(value.sum())},
            {"type": "ineq", "fun": lambda value: 1.0 - cfg.minimum_cash_weight - value.sum()},
            {
                "type": "ineq",
                "fun": lambda value: volatility_limit**2 - float(value @ covariance @ value),
            },
        ]
        if include_operational:
            liquidity = np.asarray(risk.liquidity_trade_limits)
            constraints.extend(
                [
                    {
                        "type": "ineq",
                        "fun": lambda value: cfg.maximum_turnover - np.abs(value - current).sum(),
                    },
                    {
                        "type": "ineq",
                        "fun": lambda value: liquidity - np.abs(value - current),
                    },
                ]
            )
        initial = np.clip(proposed, lower, cfg.maximum_weight)
        result = minimize(
            lambda value: float(np.square(value - proposed).sum()),
            initial,
            method="SLSQP",
            bounds=[(lower, cfg.maximum_weight)] * len(proposed),
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        if result.success and np.isfinite(result.x).all():
            return np.asarray(result.x, dtype=float), "optimal_scipy"
        return None, f"scipy_{result.status}:{result.message}"

    def project(
        self,
        proposal: ProposedAllocation,
        portfolio: PortfolioState,
        risk: RiskState,
    ) -> ShieldResult:
        if proposal.symbols != portfolio.symbols or risk.symbols != portfolio.symbols:
            raise ValueError("Shield proposal/portfolio/risk symbols differ")
        if proposal.as_of != portfolio.as_of or risk.as_of != portfolio.as_of:
            raise ValueError("Shield proposal/portfolio/risk dates differ")
        proposed = np.asarray(proposal.target_weights, dtype=float)
        pre = self.violations(proposed, portfolio, risk)
        executed, solver_status = self._solve(proposed, portfolio, risk, include_operational=True)
        relaxed: tuple[str, ...] = ()
        status = f"projected:{solver_status}"
        if executed is None:
            executed, solver_status = self._solve(
                proposed, portfolio, risk, include_operational=False
            )
            relaxed = ("turnover", "liquidity")
            status = f"emergency_projection:{solver_status}"
        if executed is None:
            executed = np.zeros(len(proposed), dtype=float)
            relaxed = ("turnover", "liquidity")
            status = "emergency_cash"
        executed[np.abs(executed) < 1e-9] = 0.0
        post = self.violations(executed, portfolio, risk)
        return ShieldResult(
            as_of=portfolio.as_of,
            symbols=portfolio.symbols,
            proposed_weights=tuple(float(value) for value in proposed),
            executed_weights=tuple(float(value) for value in executed),
            cash_weight=float(1.0 - executed.sum()),
            status=status,
            pre_violations=pre,
            post_violations=post,
            intervention_l1=float(np.abs(executed - proposed).sum()),
            relaxed_constraints=relaxed,
        )
