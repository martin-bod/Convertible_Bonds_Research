# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Project scaffolding: packaging (`pyproject.toml`), linting (ruff), static typing (mypy --strict),
  test suite (pytest, hypothesis), pre-commit hooks and GitHub Actions CI.
- Domain model: `ConvertibleBond` (coupons, calls with optional soft-call trigger, puts,
  conversion window, accrued interest, rolling), `MarketData`, `PricingResult`
  (bond floor, TF cash and TF equity components kept apart), event-to-grid mapping.
- Bond floor, put-adjusted bond floor, yield to maturity, duration.
- Black–Scholes vanilla prices and analytic Greeks.
- Black–Scholes convertible approximation (bond floor + κ·call) with analytic Greeks.
- Tsiveriotis–Fernandes closed form for conversion at maturity only (validation anchor).
- Shared exercise policy (call with forced conversion, soft-call trigger, put, conversion).
- Lattice engine shared by all trees, with four discounting schemes: risk-free, risky,
  Goldman Sachs blended, Tsiveriotis–Fernandes. Broadie–Detemple smoothing of the last step.
- CRR binomial and trinomial pricers; TF binomial and TF trinomial pricers.
- TF PDE solved by Crank–Nicolson in x = ln S: C and E = V − C decouple in the continuation
  region (two tridiagonal solves per step), Rannacher start-up after maturity and each event,
  cell-averaged maturity data, exact event dates on the time grid, projection for constraints.
  Second-order convergence on the European anchor.
- Greeks (Delta, Gamma, Vega, Theta, Rho, credit Rho) with three engines: Pelsser–Vorst
  extended trees, grid-based PDE Greeks with frozen-grid bumps, and generic bump-and-reprice.

- Reproduction of Ayache, Forsyth and Vetzal (2003), Tables 2-4 (regression tests): no-default
  value 125.9530 vs 125.9529; TF value 123.9703 vs 123.9705 (6400 × 6400).
- TF PDE: partially implicit constraints (AFV 2003, appendix A.1) with a penalty solver for the
  two-sided linear complementarity problem; now the default (`constraints="implicit"`).
- `CallTreatment`: the original TF convention books a call as equity (B = 0, C = B_c, AFV eqs.
  5.6-5.7), now the default; `"cash"` keeps the call price in the cash component.

### Changed
- **Coupon dates**: before maturity, rights are exercised ex-coupon and the coupon is added after
  the exercise decision, V(t⁻) = V(t⁺) + K (AFV eq. 6.4). Previously an issuer could call an
  instant before a coupon to avoid paying it, which lowered the AFV benchmark by about 1.5.

### Known limitations
- TF trees on **callable bonds with coupons** converge erratically, in O(N^-1/2): the TF
  cash component jumps by about the call price at the forced-conversion boundary, and that
  boundary moves with accrued interest. Use the TF PDE as the reference for such contracts.
- The TF PDE converges at first order in Δt when constraints are active (as stated by AFV for
  their partially implicit method); the fully coupled LCP is not implemented.
