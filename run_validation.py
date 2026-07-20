"""Rolling-origin validation: is the leaderboard's ordering stable?

    python run_validation.py
    python run_validation.py --horizon 180 --origins 7

Writes reports/rolling_origin_<horizon>d.csv.
"""
from __future__ import annotations

import argparse
import warnings

import pandas as pd

from src import config as C
from src.data import get_clean
from src.validation import default_origins, paired_comparison, rolling_origin, summarise

CHAMPION = "past 12m revenue"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=C.HOLDOUT_DAYS)
    ap.add_argument("--origins", type=int, default=7)
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    df = get_clean()
    origins = default_origins(df, args.horizon, args.origins)
    spacing = (origins[1] - origins[0]).days
    overlap = max(0, args.horizon - spacing)

    print(f"{args.origins} origins, {args.horizon}d horizon, {spacing}d apart")
    print(f"Adjacent holdout windows overlap {overlap}/{args.horizon} days "
          f"({overlap / args.horizon:.0%}). Origins are NOT independent samples,")
    print("so treat the spread as a stability check, not a confidence interval.\n")

    results = rolling_origin(df, origins, args.horizon)
    dest = C.REPORTS / f"rolling_origin_{args.horizon}d.csv"
    results.to_csv(dest, index=False)

    print(f"\nSpearman across origins:\n{summarise(results).to_string()}")

    print(f"\nPaired per-origin comparison vs '{CHAMPION}':")
    for challenger in results.model.unique():
        if challenger == CHAMPION:
            continue
        c = paired_comparison(results, challenger, CHAMPION)
        verdict = "beats" if c["wins"] == c["n_origins"] else (
            "LOSES to" if c["wins"] == 0 else "inconsistent vs")
        print(f"  {challenger:<24} mean {c['mean_diff']:+.4f} "
              f"[{c['min_diff']:+.4f}, {c['max_diff']:+.4f}]  "
              f"wins {c['wins']}/{c['n_origins']}  sign-test p={c['sign_test_p']:.3f}  "
              f"-> {verdict} baseline")

    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()
