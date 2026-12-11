import numpy as np
import pandas as pd

TOP = 1
ANCHOR = 101  # tables list ranks 1, 101, 201, ...


def load_data(path="../data/jee_advanced_marks_vs_rank_2014_2024.csv"):
    return pd.read_csv(path)


def anchors_table(df):
    # anchors per year
    m1 = df[df.crl_rank == TOP].set_index("year").marks_pct
    m101 = df[df.crl_rank == ANCHOR].set_index("year").marks_pct
    out = pd.DataFrame({"m1": m1, "m101": m101})
    out["gap"] = out.m1 - out.m101
    return out


def normalise(marks_pct, m1, m101):
    # AIR 1 -> 1, AIR 101 -> 0
    return (marks_pct - m101) / (m1 - m101)


def normalised_curves(df):
    anc = anchors_table(df)
    curves = {}
    for year, g in df.groupby("year"):
        g = g.sort_values("crl_rank")
        x = normalise(g.marks_pct.values, anc.loc[year, "m1"], anc.loc[year, "m101"])
        curves[year] = (x, g.crl_rank.values)
    return curves


def rank_from_x(x, x_curve, rank_curve):
    # invert curve (log-rank interpolation)
    return np.exp(np.interp(x, x_curve[::-1], np.log(rank_curve[::-1])))


def fit_anchor_distribution(anc):
    # joint (m101, gap)
    data = anc[["m101", "gap"]].values
    return data.mean(axis=0), np.cov(data, rowvar=False)


def simulate_ranks(my_pct, train_df, n_sims=20_000, seed=0, anchor_guess=None, similar_years=4):
    rng = np.random.default_rng(seed)
    anc = anchors_table(train_df)
    curves = normalised_curves(train_df)

    # sample anchors
    if anchor_guess is None:
        mean, cov = fit_anchor_distribution(anc)
        s = rng.multivariate_normal(mean, cov, size=n_sims)
        m101, gap = s[:, 0], s[:, 1]
    else:
        sd = anchor_guess["sd"]
        m101 = rng.normal(anchor_guess["m101"], sd, n_sims)
        gap = rng.normal(anchor_guess["m1"] - anchor_guess["m101"], sd, n_sims)
    gap = np.clip(gap, 1.0, None)
    m1 = m101 + gap

    # similar years
    years = list(curves)
    if anchor_guess is not None and similar_years:
        years = list((anc.m101 - anchor_guess["m101"]).abs().sort_values().index[:similar_years])

    # simulate
    x = normalise(my_pct, m1, m101)
    picked = rng.choice(years, size=n_sims)
    ranks = np.empty(n_sims)
    for y in years:
        mask = picked == y
        ranks[mask] = rank_from_x(x[mask], *curves[y])
    return ranks


def summarise(ranks):
    p = np.percentile(ranks, [5, 25, 50, 75, 95])
    return dict(zip(["p5", "p25", "median", "p75", "p95"], p))
