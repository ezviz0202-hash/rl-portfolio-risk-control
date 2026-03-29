# Reinforcement Learning for Portfolio Allocation: From Risk Preference to Risk Control

This project extends an earlier RL-based portfolio allocation framework by moving from implicit risk preference modeling to explicit risk control mechanisms.

Rather than treating reinforcement learning as a black-box optimizer, the project investigates a more fundamental question:

> Does RL truly discover better allocation strategies, or does it primarily reflect how risk is specified?

---

## Project Evolution

### Previous Work: Risk Preference (CRRA)

The initial version of the project modeled risk preference using CRRA utility:

- Lower γ → more risk-seeking  
- Higher γ → more risk-averse  

The learned policies adjusted allocation in intuitive ways, but largely reflected predefined preferences.

This led to a key limitation:

> RL did not actively manage risk, but rather encoded it through utility.

---

### Current Work: Explicit Risk Control

To address this, the current project introduces explicit risk penalties into the reward function:

- Drawdown penalty  
- Downside risk penalty  

This shifts the problem from **risk preference modeling** to **risk control**.

---

## Research Questions

1. Does adding a drawdown penalty change the learned policy?
2. Does downside risk further improve behavior?
3. Can additional state information (e.g., market regimes) enable adaptive strategies?

---

## Methodology

### Environment

- Assets:
  - SPY (stocks)
  - AGG (bonds)
- Data:
  - Historical monthly returns
- Horizon:
  - 180 months
- Initial wealth:
  - 100,000
- Target wealth:
  - 500,000

---

### State Representation

- current wealth  
- remaining horizon  
- recent stock return  
- recent bond return  
- funding ratio  
- drawdown  
- recent portfolio return  

---

### Action Space

Discrete allocations:

- 20% / 80%  
- 50% / 50%  
- 80% / 20%  

---

### Reward Function

- CRRA utility (γ = 3)  
- drawdown penalty (λ)  
- downside penalty (α)  

---

### Algorithm

- Deep Q-Network (DQN)

---

## Experimental Design

- λ ∈ {0.0, 0.2, 0.5}  
- Monte Carlo evaluation  
- Baseline: 60/40 portfolio  

Metrics:

- Mean terminal wealth  
- Distribution of outcomes  
- Mean maximum drawdown  

---

## Results

### Wealth Paths

![Wealth Paths](results/risk_wealth_paths.png)

Higher-risk policies achieve higher returns but exhibit greater variability.

---

### Terminal Wealth Distribution

![Terminal Distribution](results/risk_terminal_distribution.png)

Risk-controlled policies show tighter distributions with reduced downside risk.

---

### Drawdown Comparison

![Drawdown](results/risk_drawdown_comparison.png)

Drawdown penalties significantly reduce maximum drawdown:

- λ = 0.0 → highest drawdown  
- λ = 0.2 / 0.5 → lower drawdown  

---

### Additional Findings

- Downside penalties do not significantly change behavior beyond drawdown control  
- Adding regime information does not produce stable improvements and increases training sensitivity  

---

## Key Insights

1. RL is highly sensitive to drawdown-based risk modeling  
2. More complex risk terms do not necessarily improve outcomes  
3. Increasing state complexity may introduce instability  
4. RL behaves more like a risk encoding mechanism than a strategy discovery tool  

---

## Limitations

- Discrete action space  
- Simplified state variables  
- No transaction costs  
- Limited data  
- Simplified regime modeling  

---

## Future Work

- Continuous action space (PPO / SAC)  
- Improved risk measures (e.g., CVaR)  
- More robust regime detection  
- Out-of-sample evaluation  

---

## How to Run

```bash
pip install -r requirements.txt

python train_risk_models.py
python evaluate_risk_models.py
python plot_risk_results.py
