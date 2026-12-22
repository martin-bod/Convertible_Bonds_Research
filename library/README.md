# Library of real convertible bonds

```
library/
├── documents/<id>/  source documents (8-K, indenture, prospectus, press releases), as published
├── terms/<id>.json  contractual terms read from those filings
└── params/<id>.json named parameter sets (market, borrow cost, η, R, α…),
                     created and edited in CB Pricer Arb
```

One id per bond: `<TICKER>_<coupon>_<maturity year>`, for example `AMZN_0.75_2030`.

## Bonds in the library

| Id | Issuer | Ccy | Coupon | Maturity | Conversion price | Calls / puts modelled | Notes |
|---|---|---|---|---|---|---|---|
| `AMZN_0.75_2030` | Amazon.com | USD | 0.75% | 2030-01-15 | 341.23 | — (cleanup call only) | 144A, CoCo 150%, full dividend protection |
| `ASTS_1.625_2034` | AST SpaceMobile | USD | 1.625% | 2034-02-01 | 79.57 | — (no issuer call) | 144A, CoCo 130%, full dividend protection |
| `MSTR_0_2030` | Strategy (MicroStrategy) | USD | 0% | 2030-03-01 | 433.43 | soft call 130% from 2027-03-05; put 2028-03-01 | "2030B" notes; five other series outstanding |
| `BABA_0_2032` | Alibaba | USD | 0% | 2032-09-15 | 191.40 per ADS (adjusted) | soft call 130% from 2030-09-20; put 2030-09-15 | Reg S, converts into ADSs |
| `DG_0.70_2030` | VINCI | EUR | 0.70% | 2030-02-18 | €130.13 | none read | cash-settled synthetic; terms and conditions not read |

Every term sheet lists in `to_verify` the fields not yet checked against a filing.

## Adding a bond

1. Find the closing filing of the issue. For US issuers, the 8-K on EDGAR (Items
   8.01/9.01 or 1.01/2.03): the indenture (Exhibit 4.1) holds every term and the press
   releases (Exhibit 99.x) summarise them. For other issuers, the offering memorandum or
   terms and conditions published by the issuer.
2. Copy an existing JSON of `terms/`, fill it in and list the documents in `sources`
   (URL + local file name). Put every field not yet checked in `to_verify`.
3. Download the documents:
   ```bash
   export SEC_USER_AGENT="Firstname Lastname email@example.com"   # required by the SEC
   python scripts/fetch_edgar.py <id>
   ```
   Documents that cannot be downloaded by script (for example the VINCI terms and
   conditions behind a country selector) are saved by hand in `library/documents/<id>/`.
4. Check the fields listed in `to_verify` against the documents, then remove them.

## Using a term sheet

```python
from datetime import date
from cbresearch.instruments.library import load_terms

terms = load_terms("AMZN_0.75_2030")
bond = terms.to_bond(date(2026, 12, 11))  # prices per 100 of nominal
```

`to_bond` builds the coupons (30/360, ACT/365F or ACT/ACT ICMA; zero coupon if the rate is
0), the conversion window, the `provisional` (soft) and `hard` calls and the `holder` puts
on fixed dates. `conversion="contingent"` applies the stock price trigger
(`conversion.contingent_conversion.stock_price_trigger`) until the free conversion date.
The make-whole table (`conversion.make_whole`, per 1,000 of principal) is attached to the
bond: it adds shares on conversion after a call when `applies_on_call` is true, and feeds
the fundamental change scenario of `cbresearch.pricing.events`. Cleanup and tax calls and
the fundamental-change put are not modelled: see `model_assumptions` in each JSON.

Optional fields used by the pricer:

| Field | Values | Effect |
|---|---|---|
| `currency` | `USD`, `EUR` | Risk-free curve: US Treasuries (Yahoo) or ECB AAA euro-area curve |
| `credit_rating` | `AAA` … `B` | FRED ICE BofA OAS bucket (US-dollar indices, a proxy for EUR) |
| `rank` | `senior secured`, `senior unsecured`, `subordinated` | Convention recovery R (60/40/20%) |
| `dividend_protection.type` | `full`, `threshold` (+ `threshold_yield`), `none`, `unknown` | Priced dividend yield: 0, capped at the threshold, or the full yield |
| `calls[]` | `{"type": "provisional", "start", "end", "trigger": 1.3, "price": 1.0}` | Soft call (trigger as a fraction of the conversion price) |
| `puts[]` | `{"type": "holder", "date", "price": 1.0}` | Holder put |
| `credit_model.alpha` | negative number, e.g. `-1.2` | Desk value of the hazard exponent α in `p(S) = p0 (S/S_ref)^α`: the joint calibration keeps it and fits only σ and p0 (without it, α is fitted to the smile, pulled towards −1) |

Full guide to the inputs and their calibration: [`docs/guide/user_guide.md`](../docs/guide/user_guide.md).
