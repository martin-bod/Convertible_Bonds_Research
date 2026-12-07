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
