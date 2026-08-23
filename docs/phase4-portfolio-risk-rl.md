# Phase 4 — Portfolio Policy, Risk Engine, Risk Shield, and RL infrastructure

Status: **implemented as untrained infrastructure; awaiting review**.

## Explicit control flow

```text
Forecasts + current portfolio + RiskState
                    |
                    v
          Portfolio Policy / RL
             proposed weights
                    |
                    v
             Risk Shield
       convex admissible-set projection
                    |
                    v
            executed weights
                    |
          realized PnL + costs
                    |
                    v
          risk-aware RL reward
```

Risk does not “run in parallel and merge later.” It has three explicit roles:

1. `RiskState` is policy/RL input, including covariance, volatility, drawdown, regime,
   liquidity limits, and a dynamic risk-budget multiplier.
2. Reward shaping penalizes volatility, downside, drawdown increase, turnover, costs,
   raw constraint violations, and shield intervention.
3. Risk Shield enforces absolute position, leverage, cash, liquidity, turnover, and
   portfolio-volatility constraints after any policy proposes an action.

The shield remains necessary even after RL training because reward constraints are soft
expectations, while leverage/position safety must be deterministic.

## Cold-start risk estimation

`FactorShrinkageRiskEngine` builds a one-market-factor covariance prior from beta and
peer/group annual-volatility priors. Local beta, residual variance, and each pairwise
sample covariance receive reliability weights based only on available observations.
With short history, estimates stay close to priors; with more overlap they move smoothly
toward local samples. The final covariance is projected to the PSD cone.

Risk budget is the conservative minimum of portfolio-volatility targeting, drawdown
de-risking, and stressed-regime multipliers. It is consumed by both the baseline policy
and the shield.

## New-asset policy behavior

`ConservativeAllocationPolicy` is an inverse-volatility baseline with bounded forecast
tilt. `SmoothTakeoverPolicy` blends it with a candidate RL policy per asset:

```text
takeover = smoothstep((history - cold_start) / transition_width) * exp(-scale * OOD)
```

At or below the cold-start age, RL receives zero control for that asset. There is no hard
switch at day 60/252. `UntrainedRLPolicy` fails closed, and the current config explicitly
sets `training_deferred: true`.

## Risk Shield and emergency behavior

The shield minimizes squared distance from proposed weights subject to configured
constraints. cvxpy/CLARABEL is preferred. A deterministic SciPy SLSQP implementation is
used when cvxpy is unavailable.

Turnover and liquidity are operational constraints. If they conflict with absolute
safety limits because the current portfolio is already unsafe, the shield performs an
emergency projection that relaxes only those two and reports this in
`relaxed_constraints`. If numerical solvers both fail, it falls back to all cash.
Pre- and post-projection violations and L1 intervention are always returned.

## Reward-hacking defense

Reward is based on executed return after transaction costs, but the policy is also
penalized for the violations in its **raw proposal** and the distance moved by the shield.
Therefore repeatedly proposing extreme leverage and letting the shield clip it is not a
free strategy.

## RL environment

`QuantPortfolioEnv` follows Gymnasium contracts. Observations contain forecasts,
uncertainty, age/OOD, current weights, risk, drawdown, regime, and risk budget. Raw actions
always pass through Risk Shield before PnL and reward are computed. Each environment step
rebuilds `RiskState` from a causal `RiskRequest` using the weights, NAV, and peak NAV that
actually resulted from the prior action; it does not reuse a portfolio-dependent risk
snapshot prepared in advance. This phase provides the environment only; PPO/SAC or any
other policy has not been trained.

## Verification

```powershell
python -m core.risk.phase4_audit
python -m pytest -q
```

The audit uses deterministic synthetic returns with one asset limited to ten observations.
It checks PSD covariance, cold-start prior use, zero RL takeover for that asset, hard
post-shield constraints, reward-hacking penalty, Gymnasium transition, and the explicit
no-training flag. Outputs:

- `reports/risk/phase4_summary.json`
- `reports/risk/phase4_covariance_audit.csv`
