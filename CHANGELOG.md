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

### Known limitations
- TF trees on **callable bonds with coupons** converge erratically, in O(N^-1/2): the TF
  cash component jumps by about the call price at the forced-conversion boundary, and that
  boundary moves with accrued interest. Use the TF PDE as the reference for such contracts.
- The TF PDE applies constraints by projection: first order in Δt for American conversion,
  slower for callable bonds. A penalty formulation is planned.
