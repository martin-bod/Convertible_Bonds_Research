"""Credit hedge study: which Delta hedges a convertible whose spread moves with the share.

For each world ``α`` and starting spot, hedges the AFV bond for one year with the
Deltas of TF, the hedge model with ``α = 0``, and the hedge model with several
``α`` (the world's among them), and the minimum-variance and jump-to-default
hedges of the world's model, on common paths, and prints the P&L tables in
Markdown (see :mod:`cbresearch.hedging.credit_hedge` and theory note 10).

Usage::

    PYTHONPATH=src python scripts/credit_hedge_study.py               # ~1 min
    PYTHONPATH=src python scripts/credit_hedge_study.py --paths 1000  # quicker
"""

import argparse
from dataclasses import replace

from cbresearch.examples import AFV_BOND, AFV_MARKET_TF
from cbresearch.hedging import compare_hedges, credit_hedgers
from cbresearch.pricing.credit import HazardModel

WORLD_ALPHAS = (-0.5, -1.5)
SPOTS = (40.0, 70.0, 100.0)
HEDGE_ALPHAS = (-0.5, -1.0, -1.5, -2.5)


def main() -> None:
    """Print the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(
        "AFV bond (5 y, conversion price 100, σ = 20 %, r = 5 %, spread 2 %), η = 1, "
        f"R = 40 %, one year hedged daily, {args.paths} paths, seed {args.seed}; "
        "P&L discounted, per bond."
    )
    for world_alpha in WORLD_ALPHAS:
        world = HazardModel(eta=1.0, recovery=0.4, alpha=world_alpha)
        hedgers = credit_hedgers(world, HEDGE_ALPHAS, jump_aware=True)
        for spot in SPOTS:
            c = compare_hedges(
                AFV_BOND,
                replace(AFV_MARKET_TF, spot=spot),
                world,
                hedgers,
                n_paths=args.paths,
                seed=args.seed,
            )
            print(f"\n### World α = {world_alpha:+.1f}, spot {spot:g} ({c.n_defaults} defaults)\n")
            print(c.markdown())


if __name__ == "__main__":
    main()
