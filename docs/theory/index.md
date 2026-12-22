# Theory notes

These notes state the mathematics implemented in `cbresearch`, with the
conventions, the numerical schemes, and the known limitations. Each note points to
the module that implements it. The code docstrings repeat the key formulas, so the
two can be checked against each other.

| # | Note | Implementation |
|---|---|---|
| 0 | [Conventions and notation](00_conventions.md) | `instruments/`, `market/`, `pricing/time_grid.py` |
| 1 | [Bond floor](01_bond_floor.md) | `pricing/bond/bond_floor.py`, `analytics/metrics.py` |
| 2 | [Black–Scholes approximation](02_black_scholes_approximation.md) | `pricing/black_scholes/` |
| 3 | [CRR binomial tree](03_crr_binomial.md) | `pricing/trees/lattice.py`, `pricing/trees/crr.py` |
| 4 | [Trinomial tree](04_trinomial.md) | `pricing/trees/lattice.py`, `pricing/trees/trinomial.py` |
| 5 | [Tsiveriotis–Fernandes model](05_tsiveriotis_fernandes.md) | `pricing/policy.py`, `pricing/tsiveriotis_fernandes/` |
| 6 | [TF PDE and Crank–Nicolson](06_tf_pde_crank_nicolson.md) | `pricing/tsiveriotis_fernandes/tf_pde.py`, `pricing/finite_difference/` |
| 7 | [Greeks](07_greeks.md) | `risk/greeks.py` |
| 8 | [Convergence and validation](08_convergence_and_validation.md) | `analytics/convergence.py`, `scripts/convergence_report.py` |
| 9 | [Poisson default: the AFV hedge model](09_hazard_rate.md) | `pricing/credit/`, `pricing/finite_difference/operators.py` |
| 10 | [Delta hedging and P&L attribution](10_delta_hedging.md) | `hedging/` |
| 11 | [Calibration of the market inputs](11_calibration.md) | `calibration/`, `market/yahoo.py` |
| 12 | [Contract clauses: contingent conversion and make-whole](12_contract_clauses.md) | `instruments/clauses.py`, `pricing/policy.py`, `pricing/events.py` |
| 13 | [Discrete dividends](13_discrete_dividends.md) | `market/dividends.py`, PDEs, `pricing/trees/engine.py` |
| 14 | [Least-squares Monte Carlo](14_monte_carlo.md) | `pricing/monte_carlo/lsm.py` |
| 15 | [Rate and credit term structures](15_term_structures.md) | `market/curves.py`, `MarketData`, every numerical pricer |
| 16 | [Local volatility](16_local_volatility.md) | `calibration/local_vol.py`, `market/local_vol.py`, PDEs, Monte Carlo |
| 17 | [Joint calibration of volatility and credit](17_joint_calibration.md) | `calibration/joint.py`, hedge-model PDE |
| 18 | [Heston stochastic volatility](18_heston.md) | `market/heston.py`, `calibration/heston.py`, Monte Carlo |
| 19 | [The alpha model: the credit in the Delta](19_alpha_model.md) | `risk/credit.py`, `calibration/joint.py`, `hedging/credit_hedge.py` |

## Three quantities that must not be confused

The library keeps three quantities strictly apart:

* the **bond floor** $B$, a *benchmark*: the convertible stripped of its conversion
  right, discounted at the risky rate (note 1);
* the **TF cash component** $C$, a *part of the price*: the value of the cash
  payments the holder will actually receive under the optimal policy, discounted
  at the risky rate (note 5);
* the **TF equity component** $E = V - C$, the other part of the price: the value
  of the shares the holder will receive, discounted at the risk-free rate (note 5).

$V = C + E$ holds exactly. $B$ is **not** a component of $V$: in general $C \ne B$,
because $C$ only counts the cash paid in the states where the bond is *not*
converted. `PricingResult` reports all three, and its constructor checks
$C + E = V$.

## Main references

* Ayache, E., Forsyth, P. A. and Vetzal, K. R. (2003). *The Valuation of Convertible
  Bonds With Credit Risk*. Journal of Derivatives 11(1), 9–29. (Preprint of April 22,
  2003, used for the benchmark.)
* Tsiveriotis, K. and Fernandes, C. (1998). *Valuing Convertible Bonds with Credit
  Risk*. Journal of Fixed Income 8(2), 95–102.
* Takahashi, A., Kobayashi, T. and Nakagawa, N. (2001). *Pricing Convertible Bonds
  with Default Risk*. Journal of Fixed Income 11, 20–29.
* Muromachi, Y. (1999). *The Growing Recognition of Credit Risk in Corporate and
  Financial Bond Markets*. NLI Research Institute, Paper 126. (Hazard rate $p(S)$.)
* Goldman Sachs (1994). *Valuing Convertible Bonds as Derivatives*. Quantitative
  Strategies Research Notes.
* Cox, J. C., Ross, S. A. and Rubinstein, M. (1979). *Option Pricing: A Simplified
  Approach*. Journal of Financial Economics 7, 229–263.
* Boyle, P. P. (1988). *A Lattice Framework for Option Pricing with Two State
  Variables*. JFQA 23(1), 1–12. (Trinomial trees.)
* Broadie, M. and Detemple, J. (1996). *American Option Valuation: New Bounds,
  Approximations, and a Comparison of Existing Methods*. RFS 9(4), 1211–1250.
* Pelsser, A. and Vorst, T. (1994). *The Binomial Model and the Greeks*. Journal of
  Derivatives 1(3), 45–49.
* Rannacher, R. (1984). *Finite element solution of diffusion problems with
  irregular data*. Numerische Mathematik 43, 309–327.
* Forsyth, P. A. and Vetzal, K. R. (2002). *Quadratic Convergence for Valuing
  American Options Using a Penalty Method*. SIAM J. Sci. Comput. 23(6), 2095–2122.
