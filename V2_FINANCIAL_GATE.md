# QuantAI V2 Financial Gate

Gate ID: `quantai_v2_financial_gate_001`  
Status: **DRAFT — MUST FREEZE BEFORE MODEL SELECTION**

## Predictive requirements

| Metric | Minimum |
|---|---:|
| Mean Rank IC | 0.025 |
| ICIR | 0.35 |
| Positive IC periods | 60% |
| 90% block-bootstrap Rank IC lower bound | > 0 |

## Portfolio requirements

| Metric | Gate |
|---|---:|
| Net annualized excess return | ≥ 2.0% |
| Net excess Sharpe | ≥ 0.50 |
| Positive time folds | ≥ 70% |
| Worst-fold excess Sharpe | ≥ -0.75 |
| Unseen-asset excess Sharpe | ≥ 0.30 |
| Positive asset folds | ≥ 4/5 |
| 2× cost stress | excess return and Sharpe > 0 |
| Annual one-way turnover | ≤ 600% |
| Active max drawdown | ≤ 15% |
| Hard post-shield violations | 0 |

Long-short candidates also require absolute beta ≤ 0.10 and absolute net sector exposure ≤
5%. A model failing any hard requirement remains a research artifact, regardless of aggregate
Sharpe.

Router research additionally requires two independently passing experts and economically
meaningful oracle headroom. RL is not authorized by this gate.

