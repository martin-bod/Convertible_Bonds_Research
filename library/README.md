# Library of real convertible bonds

```
library/
├── edgar/<id>/      source filings (8-K, indenture, press releases), as published
├── terms/<id>.json  contractual terms read from those filings
└── params/<id>.json named parameter sets (market, borrow cost, η, R, α…),
                     created and edited in CB Pricer Arb
```

One id per bond: `<TICKER>_<coupon>_<maturity year>`, for example `AMZN_0.75_2030`.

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
4. Check the fields listed in `to_verify` against the documents, then remove them.

## Using a term sheet

```python
from datetime import date
from cbresearch.instruments.library import load_terms

terms = load_terms("AMZN_0.75_2030")
bond = terms.to_bond(date(2026, 12, 11))  # prices per 100 of nominal
```

`to_bond` builds the coupons and the conversion window. Event-driven clauses (contingent conversion, cleanup call, fundamental-change put,
make-whole) are not modelled: see `model_assumptions` in each JSON.

Full guide to the inputs and their calibration: [`docs/guide/user_guide.md`](../docs/guide/user_guide.md).
