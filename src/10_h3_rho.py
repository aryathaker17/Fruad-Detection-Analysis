import json
from itertools import permutations
from math import factorial
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
RQ3_PATH = TABLE_DIR / "rq3_spread.json"
OUT_PATH = TABLE_DIR / "h3_rank_correlation.json"

ALPHA = 0.05
MAX_EXACT_N = 8
RHO_TOLERANCE = 1e-10


def load_rq3() -> dict:
    """Read 08_rq3_spread.py's saved results, or stop and say what is absent."""
    if not RQ3_PATH.exists():
        raise SystemExit(
            f"\nSTOPPING: {RQ3_PATH.relative_to(PROJECT_ROOT)} does not "
            f"exist.\nIt is written by src/08_rq3_spread.py. Run that first; "
            f"this script\nwill not recompute the regret values itself.\n")

    data = json.loads(RQ3_PATH.read_text())

    for key in ("versions", "rows", "fees"):
        if key not in data:
            raise SystemExit(
                f"\nSTOPPING: {RQ3_PATH.name} has no {key!r} key, so the "
                f"Gini\ncoefficients and mean regrets this script needs are "
                f"not present.\nRe-run src/08_rq3_spread.py.\n")

    absent = [v for v, block in data["versions"].items() if "gini" not in block]
    if absent:
        raise SystemExit(
            f"\nSTOPPING: no 'gini' recorded for {', '.join(absent)} in "
            f"{RQ3_PATH.name}.\n")

    if any("mean_regret" not in row for row in data["rows"]):
        raise SystemExit(
            f"\nSTOPPING: a row in {RQ3_PATH.name} has no 'mean_regret'.\n")

    return data


def spearman_from_ranks(rank_x: np.ndarray, rank_y: np.ndarray) -> float:
    """Spearman's rho as the Pearson correlation of two rank vectors."""
    x = rank_x - rank_x.mean()
    y = rank_y - rank_y.mean()
    denominator = np.sqrt(np.dot(x, x) * np.dot(y, y))
    if denominator == 0:
        return float("nan")
    return float(np.dot(x, y) / denominator)


def null_distribution(x, y) -> dict:
    """
    Every rho obtainable by repairing x with a permutation of y.

    Holding x fixed and permuting y through all n! orderings generates the
    complete null distribution, so no approximation enters anywhere. The
    observed ordering is one of the n! and is counted, which puts the floor
    on any one-sided p-value at 1/n! rather than at zero.
    """
    rank_x = rankdata(x)
    rank_y = rankdata(y)
    counts = {}
    for ordering in permutations(range(len(rank_x))):
        rho = round(spearman_from_ranks(rank_x, rank_y[list(ordering)]), 10)
        counts[rho] = counts.get(rho, 0) + 1
    return counts


def exact_one_sided_p(counts: dict, observed_rho: float) -> float:
    """Share of orderings whose rho reaches the observed one."""
    at_least = sum(n for rho, n in counts.items()
                   if rho >= observed_rho - RHO_TOLERANCE)
    return at_least / sum(counts.values())


def main() -> None:
    data = load_rq3()

    versions = sorted(data["versions"], key=lambda v: data["versions"][v]["gini"])
    ginis = np.array([data["versions"][v]["gini"] for v in versions], dtype=float)
    fees = [float(f) for f in data["fees"]]
    n = len(versions)
    use_exact = n <= MAX_EXACT_N

    print("=" * 78)
    print("H3: MEAN REGRET RISES WITH FRAUD-AMOUNT INEQUALITY")
    print("=" * 78)
    print(f"  source   : {RQ3_PATH.name}")
    print(f"  versions : {n}  "
          f"({', '.join(v.replace('_', ' ') for v in versions)})")
    print(f"  Gini     : {', '.join(f'{g:.4f}' for g in ginis)}")
    print(f"  fees     : {', '.join(f'${f:.2f}' for f in fees)}")

    if not use_exact:
        print()
        print("!" * 78)
        print(f"  WARNING: {n} versions exceeds the exact-enumeration limit of "
              f"{MAX_EXACT_N}.")
        print(f"  Falling back to scipy's t-approximation. That approximation "
              f"assumes the")
        print(f"  sampling distribution of rho is near-continuous and is "
              f"unreliable for small")
        print(f"  n; at rho = 1 it reports p = 0, which no finite permutation "
              f"null allows.")
        print(f"  Every p-value below is labelled with the method that "
              f"produced it.")
        print("!" * 78)

    rows = []
    ties_seen = []
    for fee in fees:
        regrets = np.array(
            [next(r["mean_regret"] for r in data["rows"]
                  if r["version"] == v and r["fee"] == fee)
             for v in versions], dtype=float)

        result = spearmanr(ginis, regrets)
        rho = float(result.statistic)

        if len(set(regrets.tolist())) < n:
            ties_seen.append(fee)

        if use_exact:
            p_value = exact_one_sided_p(
                null_distribution(ginis, regrets), rho)
            method = "exact permutation"
        else:
            p_value = (float(result.pvalue) / 2.0 if rho > 0
                       else 1.0 - float(result.pvalue) / 2.0)
            method = "scipy t-approximation (one-sided)"

        rows.append({
            "fee": fee,
            "rho": rho,
            "p_exact": p_value,
            "p_method": method,
            "p_scipy_two_sided": float(result.pvalue),
            "significant": bool(p_value < ALPHA),
            "gini": ginis.tolist(),
            "mean_regret": regrets.tolist(),
        })

    print()
    print("-" * 78)
    p_heading = "exact p" if use_exact else "scipy p"
    print(f"{'fee':>10} {'rho':>12} {p_heading:>12} {'p < 0.05':>12}")
    print("-" * 78)
    for row in rows:
        print(f"${row['fee']:>9.2f} {row['rho']:>+12.4f} "
              f"{row['p_exact']:>12.4f} "
              f"{('yes' if row['significant'] else 'no'):>12}")
    print("-" * 78)

    print()
    print("=" * 78)
    print("RESOLUTION LIMIT OF THIS DESIGN")
    print("=" * 78)
    if use_exact:
        counts = null_distribution(np.arange(n), np.arange(n))
        n_orderings = sum(counts.values())
        attainable_rho = sorted(counts, reverse=True)
        attainable_p = sorted({exact_one_sided_p(counts, rho)
                               for rho in attainable_rho})
        smallest_p = min(attainable_p)
        print(f"  versions                      : {n}")
        print(f"  orderings enumerated          : {n_orderings:,}  (= {n}!)")
        print(f"  distinct rho values attainable: {len(attainable_rho)}")
        print(f"  distinct p values attainable  : {len(attainable_p)}")
        print(f"  smallest attainable p         : {smallest_p:.4f}  "
              f"(= 1/{n_orderings})")
        print(f"  attainable rho                : "
              f"{', '.join(f'{r:+.4f}' for r in attainable_rho)}")

        below_alpha = [p for p in attainable_p if p < ALPHA]
        rho_below = [r for r in attainable_rho
                     if exact_one_sided_p(counts, r) < ALPHA]
        print()
        if below_alpha:
            print(f"  Only {len(below_alpha)} of the {len(attainable_p)} "
                  f"attainable p values "
                  f"{'falls' if len(below_alpha) == 1 else 'fall'} below "
                  f"{ALPHA}, reached only at rho")
            print(f"  {', '.join(f'{r:+.4f}' for r in rho_below)}. The next "
                  f"attainable p above the smallest is "
                  f"{sorted(attainable_p)[1]:.4f},")
            print(f"  so the test resolves only whether rho reaches "
                  f"{max(rho_below):+.4f}, not how far short it falls.")
        else:
            print(f"  No attainable p value falls below {ALPHA}: with {n} "
                  f"versions this test")
            print(f"  cannot reject at that level whatever the data show.")

        if ties_seen:
            print()
            print(f"  NOTE: tied regret values at "
                  f"{', '.join(f'${f:.2f}' for f in ties_seen)}. Each fee's "
                  f"p-value is computed from")
            print(f"  its own null distribution, which ties alter; the "
                  f"lattice above describes the")
            print(f"  tie-free design and does not apply to those fees.")
    else:
        counts = None
        n_orderings = factorial(n)
        smallest_p = None
        attainable_rho = None
        attainable_p = None
        print(f"  versions                      : {n}")
        print(f"  orderings not enumerated      : {n_orderings:,} exceeds the "
              f"limit of {MAX_EXACT_N}!")
        print(f"  the attainable rho and p lattice is therefore not reported")

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({
        "hypothesis": "H3: mean nested regret rises with the inequality "
                      "(Gini) of fraud amounts",
        "test": "Spearman's rho between Gini and mean nested regret across "
                "the amount versions, one-sided (rho > 0)",
        "p_value_method": ("exact permutation over all orderings" if use_exact
                           else "scipy t-approximation (one-sided)"),
        "exact_threshold_n": MAX_EXACT_N,
        "alpha": ALPHA,
        "source": RQ3_PATH.name,
        "n_versions": n,
        "versions": versions,
        "gini": ginis.tolist(),
        "fees": fees,
        "resolution": {
            "n_orderings": n_orderings,
            "n_distinct_rho": len(attainable_rho) if attainable_rho else None,
            "n_distinct_p": len(attainable_p) if attainable_p else None,
            "smallest_attainable_p": smallest_p,
            "attainable_rho": attainable_rho,
            "attainable_p": attainable_p,
            "null_distribution": ({str(k): v for k, v in
                                   sorted(counts.items(), reverse=True)}
                                  if use_exact else None),
        },
        "fees_with_tied_regret": ties_seen,
        "rows": rows,
        "summary": {
            "n_fees": len(rows),
            "n_rho_positive": int(sum(r["rho"] > 0 for r in rows)),
            "n_significant": int(sum(r["significant"] for r in rows)),
            "rho_min": float(min(r["rho"] for r in rows)),
            "rho_max": float(max(r["rho"] for r in rows)),
        },
    }, indent=2, default=float))
    print()
    print(f"  wrote {OUT_PATH.relative_to(PROJECT_ROOT)}")
    print("=" * 78)


if __name__ == "__main__":
    main()
