# Heston model-based Implied Volatility surface generator

This project trains a neural network to approximate the mapping

($\kappa$, $\theta$, $\sigma$, $\rho$, $\nu_0$) $\mapsto$ ($\sigma_{imp}(K, T)$)

i.e. from Heston model parameters to the corresponding implied volatility surface on a fixed ($K$,$T$) grid.

The model acts as a fast, differentiable surrogate for classical Heston pricing and implied volatility inversion.

This enables:
- Extremely fast IV generation
- Differentiable decoder (Enables gradient-based optimisation w.r.t. Heston parameters.)
- Allows smooth calibration by minimising surface-level discrepancies against market implied volatilities.
- Suitable for Monte Carlo over parameter space, real-time scenario generation, and ML pipelines.

## Limitations
- No arbitrage-free constraints
- Outputs lie strictly on the Heston model manifold
- Inherits known Heston limitations (short-dated skew, wing fit)
- Extrapolation beyond the training domain is not well studied in this scenario.


## Demo
`streamlit run demo.py`
![](assets/example_pic.png)