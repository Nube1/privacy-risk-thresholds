"""Numbers for the joint composition law, the strategic-adversary equilibrium and the
learning rule (Sections 9.6, 10.9.3 and 19.8).

Run from the book source directory with the repository's ``src`` on the path and the
public file package installed:

    PYTHONPATH=/path/to/privacy-risk-thresholds/src python experiment/last_mile.py \
        /path/to/privacy-risk-thresholds

The first argument is the repository root at commit 5b5320dc (branch
peer-review-revisions). Output: experiment/last_mile.json and the TeX table bodies
experiment/comembership.tex and experiment/equilibrium.tex.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

TAU = 0.12


# --------------------------------------------------------------------------------
# Joint composition law
# --------------------------------------------------------------------------------
def binomial_inverse_mean(p: float, n: int) -> float:
    """E[1/(1+S)] for S ~ Binomial(n, p)."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 / (n + 1)
    return (1 - math.exp((n + 1) * math.log1p(-p))) / ((n + 1) * p)


def target_terms(groups: list[np.ndarray], n_other: int) -> dict:
    """Exact pooled success, bounds from marginal counts and the independence value.

    ``groups`` are the candidate sets containing the target in each release that
    contains it. ``n_other`` is the number of other records in the file.
    """
    sizes = np.array([g.size - 1 for g in groups], dtype=float)  # other records per set
    common = set(groups[0].tolist())
    for g in groups[1:]:
        common &= set(g.tolist())
    s_t = len(common) - 1
    k = len(groups)
    low_s = max(0.0, sizes.sum() - (k - 1) * n_other)       # Frechet lower count
    high_s = sizes.min()                                    # nested sets
    p_ind = float(np.prod(sizes / n_other))
    return {
        "k": k,
        "co_members": s_t,
        "exact": 1.0 / (1 + s_t),
        "lower": 1.0 / (1 + high_s),       # equals the largest marginal risk
        "upper": 1.0 / (1 + low_s),
        "independence": (1.0 / (1 + sizes[0])) if k == 1
        else binomial_inverse_mean(p_ind, n_other),
        "mean_co_members_independence": n_other * p_ind if k > 1 else float(sizes[0]),
    }


def census_comembership(repo: Path) -> dict:
    sys.path.insert(0, str(repo / "src"))
    import privacy_risk.realdata as rd
    from privacy_risk.composition import candidate_sets_from_keys

    config = json.loads((repo / "configs" / "paper.json").read_text())
    seed = int(config["seed"])
    census = rd.load_census2000()
    plans = [{"drop": ("experience",)}, {"drop": ("education",)}, {"drop": ("puma",)},
             {"coarsening": {"experience": 10}, "drop": ()}]
    sets = []
    for plan in plans:
        release = rd.build_release(census, plan.get("coarsening", {}), 3,
                                   tuple(plan.get("drop", ())))
        sets.append(candidate_sets_from_keys(release.index, release.key))
    # the same target draw as experiments.real_data
    targets = np.random.default_rng(seed + 62).choice(np.arange(census.size), size=5000,
                                                       replace=True)
    n_other = census.size - 1
    terms = []
    for t in targets.tolist():
        groups = [s[int(t)] for s in sets if int(t) in s]
        terms.append(target_terms(groups, n_other) if groups else None)
    covered = [x for x in terms if x]

    def mean(key: str) -> float:
        return float(sum(x[key] for x in covered) / len(terms))

    multi = [x for x in covered if x["k"] >= 2]
    by_k = {}
    for k in (1, 2, 3, 4):
        sel = [x for x in covered if x["k"] == k]
        by_k[str(k)] = {"targets": len(sel),
                        "exact": float(np.mean([x["exact"] for x in sel])),
                        "independence": float(np.mean([x["independence"] for x in sel])),
                        "lower": float(np.mean([x["lower"] for x in sel])),
                        "upper": float(np.mean([x["upper"] for x in sel]))}
    co_mean = float(np.mean([x["co_members"] for x in covered]))
    return {
        "targets": len(terms), "covered": len(covered), "other_records": n_other,
        "marginal": [float(np.mean([1 / s[int(t)].size if int(t) in s else 0.0
                                    for t in targets.tolist()])) for s in sets],
        "exact_pooled": mean("exact"), "lower_envelope": mean("lower"),
        "upper_envelope": mean("upper"), "independence": mean("independence"),
        "jensen_lower": float(len(covered) / len(terms) / (1 + co_mean)),
        "mean_co_members": co_mean,
        "co_members_actual_multi": float(np.mean([x["co_members"] for x in multi])),
        "co_members_independent_multi": float(np.mean(
            [x["mean_co_members_independence"] for x in multi])),
        "by_releases": by_k,
    }


def nine_loans() -> dict:
    """Example 9.2: two releases, each candidate set of three out of nine loans."""
    n_other = 8
    sizes = [2, 2]
    p_ind = (2 / 8) ** 2
    return {"exact": 1.0, "marginal": 1 / 3,
            "independence": binomial_inverse_mean(p_ind, n_other),
            "upper": 1.0 / (1 + max(0, sum(sizes) - n_other)),
            "lower": 1.0 / (1 + min(sizes))}


# --------------------------------------------------------------------------------
# Strategic adversary: best response and the declared set it implies
# --------------------------------------------------------------------------------
def equilibrium(repo: Path) -> dict:
    truth = json.loads((repo / "paper" / "publication_versions" /
                        "chain_audit.json").read_text())["truth"]
    names = {"single": "one release", "pooling_alone": "history",
             "full_pooled": "history and exposure"}
    levels = sorted({int(k) for k in truth["single"]})          # 1 ... 300
    risk = {a: {int(k): v["rate"] for k, v in truth[a].items()} for a in names}

    def floor_robust(declared: list[str]) -> int | None:
        ok = [k for k in levels if all(risk[a][k] <= TAU for a in declared)]
        return min(ok) if ok else None

    def floor_gain(cost: dict) -> int | None:
        """Smallest floor at which every attack worth its cost meets the tolerance.

        An attack is worth considering at floor k when its cost per attempt is at most
        its gain over the free attack, R_a(k) - R_single(k) (Proposition 10.4).
        """
        for k in levels:
            worth = [a for a in names
                     if a == "single" or cost[a] <= risk[a][k] - risk["single"][k]]
            if all(risk[a][k] <= TAU for a in worth):
                return k
        return None

    def best_response(k: int, cost: dict) -> str:
        return max(names, key=lambda a: (risk[a][k] - cost[a], -cost[a]))

    def floor_equilibrium(cost: dict) -> tuple[int | None, str | None]:
        ok = [(k, best_response(k, cost)) for k in levels
              if risk[best_response(k, cost)][k] <= TAU]
        return ok[0] if ok else (None, None)

    rows = []
    # costs per attempt in units of the adversary's value V of one success
    for c_hist, c_full in [(0.0, 0.0), (0.01, 0.02), (0.02, 0.05), (0.04, 0.10),
                           (0.08, 0.20), (0.20, 0.30)]:
        cost = {"single": 0.0, "pooling_alone": c_hist, "full_pooled": c_full}
        k_eq, a_eq = floor_equilibrium(cost)
        # declared set implied by the proposition: c(a) <= V * max_k R_a(k)
        declared = [a for a in names if cost[a] <= max(risk[a].values())]
        rows.append({"cost_history": c_hist, "cost_full": c_full,
                     "equilibrium_floor": k_eq, "best_response_at_floor": names.get(a_eq),
                     "declared_by_proposition": [names[a] for a in declared],
                     "robust_floor": floor_robust(declared),
                     "gain_floor": floor_gain(cost)})
    return {"tolerance": TAU, "floors_by_adversary": {names[a]: floor_robust([a])
                                                      for a in names},
            "rows": rows, "risk": {names[a]: risk[a] for a in names}}


# --------------------------------------------------------------------------------
# Learning rule: worked numbers
# --------------------------------------------------------------------------------
def learning() -> dict:
    from scipy.stats import beta, binom
    # (a) declared-set expansion, low register of Section 13.8 at ten vintages
    def approve(p1: float, gain: float, k: int = 10) -> float:
        pk = 1 - (1 - p1) * (1 - gain) ** (k - 1)
        return float(binom.cdf(21, 300, p1) * binom.cdf(21, 300, pk))
    expansion = {"before": approve(0.025, 0.008), "after": approve(0.025, 0.016)}
    # (b) conjugate update of the per-vintage gain from sampled histories
    a0, b0 = 1.0, 99.0                     # prior mean 0.01
    gains, trials = 31, 2000               # illustrative frame-sampled observations
    post = (a0 + gains, b0 + trials - gains)
    gain_update = {"prior_mean": a0 / (a0 + b0), "post_mean": post[0] / sum(post),
                   "post_upper_95": float(beta.ppf(0.95, *post))}
    # (c) implied tolerance and the review trigger (Section 8.6 loss schedule)
    def implied(h: float, s: float) -> float:
        return s / (h + s)
    tol = {"signed": implied(50, 2), "revised_severity": implied(100, 2),
           "band": 0.25}
    tol["relative_change"] = abs(tol["revised_severity"] - tol["signed"]) / tol["signed"]
    tol["review_triggered"] = tol["relative_change"] > tol["band"]
    return {"expansion": expansion, "gain_update": gain_update, "tolerance": tol}


def main() -> None:
    repo = Path(sys.argv[1])
    here = Path(__file__).resolve().parent
    out = {"census": census_comembership(repo), "nine_loans": nine_loans(),
           "equilibrium": equilibrium(repo), "learning": learning()}
    (here / "last_mile.json").write_text(json.dumps(out, indent=1))

    c = out["census"]
    lines = [f"Marginal risks, four releases & \\multicolumn{{1}}{{r}}{{"
             f"{', '.join(f'{m:.3f}' for m in c['marginal'])}}} \\\\",
             f"Lower envelope (nested candidate sets) & {c['lower_envelope']:.3f} \\\\",
             f"Co-membership independent across releases & {c['independence']:.3f} \\\\",
             f"Observed co-membership (the pooled attack) & {c['exact_pooled']:.3f} \\\\",
             f"Jensen bound from mean co-membership & {c['jensen_lower']:.3f} \\\\",
             f"Upper envelope (least overlap) & {c['upper_envelope']:.3f} \\\\"]
    (here / "comembership.tex").write_text(
        "\\begin{tabular}{lr}\\toprule\nQuantity & Value\\\\\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n")

    e = out["equilibrium"]
    body = []
    for r in e["rows"]:
        body.append(f"{r['cost_history']:.2f} & {r['cost_full']:.2f} & "
                    f"{r['equilibrium_floor']} & {r['best_response_at_floor']} & "
                    f"{r['gain_floor']} & {r['robust_floor']}\\\\")
    (here / "equilibrium.tex").write_text(
        "\\begin{tabular}{rrrlrr}\\toprule\n"
        "\\multicolumn{2}{c}{Cost per attempt} & Equilibrium & Best response & Gain-set & All-paying\\\\\n"
        "history & exposure & floor & at that floor & floor & floor\\\\\\midrule\n"
        + "\n".join(body) + "\n\\bottomrule\\end{tabular}\n")
    print(json.dumps({"census": {k: v for k, v in c.items() if k != 'by_releases'},
                      "nine": out["nine_loans"], "eq": e["rows"],
                      "floors": e["floors_by_adversary"], "learn": out["learning"]},
                     indent=1))


if __name__ == "__main__":
    main()
