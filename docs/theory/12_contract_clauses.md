# 12. Contract clauses: contingent conversion and make-whole

Implementation: `instruments/clauses.py` (`ContingentConversion`, `MakeWholeTable`),
`instruments/convertible.py` (`conversion_trigger`, `call_conversion_ratio`),
`pricing/policy.py`, `pricing/finite_difference/contract.py`,
`pricing/credit/hazard_pde.py`, `pricing/events.py`; library mode
`TermSheet.to_bond(..., conversion="contingent")`.

## Contingent conversion (CoCo)

Before a *free conversion date*, most US convertibles may be converted only if a
market condition held in the previous quarter. Typically the share must close at or
above $k$ times the conversion price $P_c$ ($k = 130\%$, or $150\%$ for Amazon 2030)
on 20 of the last 30 trading days. The library applies the price condition
**instantaneously**. Before the free date $t_f$, voluntary conversion requires

$$
S_t \ge K_c = k\,P_c = \frac{k \cdot \text{face}}{\kappa}.
$$

From $t_f$ onwards, conversion is free. The obstacle of the total value is therefore
cut at the trigger:

$$
V \ge \begin{cases}
\kappa S + c_{conv} & \text{if } t \ge t_f \text{ or } S \ge K_c,\\
\text{(no conversion floor)} & \text{otherwise.}
\end{cases}
$$

Three rules complete the model.

- **A called bond can always be converted.** The call notice is itself a conversion
  event. Step 1 of the exercise policy (note 5) keeps $\max(\text{call}, \kappa S)$
  whatever the trigger.
- **Conversion at default** (AFV hedge model, note 9) needs the pre-default share to
  meet the trigger. The default source is $p\,\max(\kappa S(1-\eta)\,\mathbf 1_{S \ge K_c}, R X)$.
- **Grid.** The trigger level $K_c$ is added to the levels the PDE grid covers. The
  maturity cell averaging is switched off if the condition still applies at $T$, which
  no library bond does.

**Bounds.** The three conversion modes are ordered:
$V_{\text{free period}} \le V_{\text{contingent}} \le V_{\text{anytime}}$.
A trigger near 0 gives *anytime*. A very high trigger gives *free period*, except that
a called bond stays convertible.

**What the instantaneous trigger leaves out.**

- **Averaging and look-back.** The 20-of-30-day count and the one-quarter delay are
  ignored. The real condition is weaker for the holder than the instantaneous one
  just after a rise (it is not yet met), and stronger just after a fall (it stays met
  for one quarter).
- **Other conditions.** The parity condition (trading price below 98% of parity) and
  the corporate events are not modelled.
- **Effect on value.** The clause matters only where early conversion is optimal: a
  high dividend yield, or conversion at default. Without dividends and default,
  holding beats converting (note 5), and *contingent* equals *anytime*.

## Make-whole

On a *make-whole fundamental change* (cash takeover, delisting), a holder who converts
gets additional shares $MW(t, S)$ per bond. These come from the table in the
indenture: the share price in columns, the effective date in rows. The library
interpolates the table linearly in $S$ and in $t$. It keeps the first row before the
first date and the last row after the last date. No shares are added below the lowest
or above the highest price of the table. The tables are stored per 1,000 of principal
(`conversion.make_whole.additional_shares_per_1000`) and scaled to the pricing face.
The first column is the maximum: $\kappa + MW \le$ `max_rate_per_1000`.

### Make-whole on call

In many recent deals, the issuer's call notice is a make-whole event for the called
notes. Strategy 2030B is one (Indenture 4.04 and 5.07), flagged
`make_whole.applies_on_call: true`. The conversion value after a call then becomes

$$
V_{conv}^{call}(t, S) = (\kappa + MW(t, S))\,S + c_{conv},
$$

and the exercise policy at a callable node reads:

- the call payoff is $\max(\text{call}, V_{conv}^{call})$;
- conversion is forced where $V_{conv}^{call} \ge \text{call}$;
- the PDE cap is $\max(\text{call}, V_{conv}^{call})$.

The clause raises the value of a callable bond, because calling becomes more
expensive for the issuer. The value stays below that of the same bond without the
call. On Strategy 2030B ($\sigma = 55\%$, $r = 4\%$, spread 2%), the TF PDE price
rises from 112.95 to 117.87 at $S = 400$, and from 143.23 to 150.29 at $S = 600$.

### Fundamental change scenario

A takeover is not a priced risk: it has no hazard rate. `pricing/events.py` gives the
bond value just after the announcement at price $S$:

$$
V_{fc}(t, S) = \max\big(P_{fc} + AI(t),\; (\kappa + MW(t, S))\,S + c_{conv}\big),
$$

where $P_{fc}$ is the fundamental change put (par). The scenario ignores
stock-for-stock deals and the option value left after the effective date. It is the
right payoff for a cash deal at a fixed price.

## Tests

- `tests/unit/test_clauses.py`: table interpolation and validation, bond terms,
  exercise policy (conversion blocked below the trigger, conversion of a called bond
  with the make-whole shares), library tables, takeover payoff.
- `tests/integration/test_clauses_pricing.py`: ordering *free period < contingent <
  anytime* in the TF PDE, the hazard PDE and the CRR tree; trigger limits;
  agreement between the PDE and the tree; make-whole on call.
