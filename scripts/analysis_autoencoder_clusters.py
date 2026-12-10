"""
analysis_autoencoder_clusters.py
================================
Reduce reviewer-level features to a 2-D latent space with an autoencoder, then
K-Means cluster the bottleneck to surface reviewer ARCHETYPES that simple
elite-vs-rookie cuts miss.

Why this is a useful complement to `analysis_reviewer_bias.py`
--------------------------------------------------------------
The first script answered SUPERVISED questions ("does Elite rate higher than
rookie?"). This script asks an UNSUPERVISED question ("are there reviewer
behaviour patterns we haven't named?"). A 2-D nonlinear projection plus
K-Means tends to surface things like:

  * the harsh-low-engagement cohort  (high 1-star rate, ~no fans/friends)
  * the gushing-positive cohort       (~80% 5-stars)
  * the hotel/tourist cohort          (heavy hotel mix, mid ratings)

These archetypes feed the fairness story: a small business in the wrong
neighbourhood can be over-represented by the harsh-low-engagement cohort and
have its average dragged down by a few voices that the platform never
amplifies but never filters out either.

USAGE
-----
    # Just run from the project root:
    python3 scripts/analysis_autoencoder_clusters.py

    # Or override paths:
    python3 scripts/analysis_autoencoder_clusters.py \
        --data /path/to/data --out /path/to/output

REQUIREMENTS
------------
    pip install torch scikit-learn matplotlib pandas numpy

If torch is not installed the script falls back to PCA (sklearn) — the
linear analogue of an AE. The cluster archetypes come out very similar.
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================== feature engineering =========================== #
def build_reviewer_features(data_dir: Path) -> pd.DataFrame:
    """One row per reviewer with >=3 hospitality reviews.

    Cached under <data_dir>/reviewer_features.pkl for fast re-runs.
    """
    cache = data_dir / "reviewer_features.pkl"
    if cache.exists():
        print(f"using cached features: {cache}")
        return pd.read_pickle(cache)

    flat_cache = data_dir / "reviews_flat.pkl"
    if not flat_cache.exists():
        sys.exit(
            f"missing {flat_cache}. Run analysis_reviewer_bias.py first "
            f"(or stream_filter.py) to populate the data folder."
        )

    print("building reviewer features from reviews_flat.pkl...")
    t0 = time.time()
    df = pd.read_pickle(flat_cache)

    counts = df.groupby("user_id").size()
    keep = set(counts[counts >= 3].index)
    sub = df[df.user_id.isin(keep)].copy()
    print(f"  reviewers >=3 hosp reviews: {len(keep):,}  reviews: {len(sub):,}")

    # vectorized indicators -> avoid slow groupby.apply with lambdas
    sub["is_1star"]       = (sub.stars == 1).astype("int8")
    sub["is_5star"]       = (sub.stars == 5).astype("int8")
    sub["is_hotel"]       = (sub.kind == "hotel").astype("int8")
    sub["is_restaurant"]  = (sub.kind == "restaurant").astype("int8")
    sub["is_spa"]         = (sub.kind == "spa").astype("int8")
    for c in ["Philadelphia", "Tucson", "Tampa", "Nashville", "New Orleans"]:
        sub[f"is_{c.replace(' ', '_')}"] = (sub.city == c).astype("int8")

    agg = sub.groupby("user_id", observed=True).agg(
        n_reviews_here=("stars", "size"),
        mean_stars=("stars", "mean"),
        std_stars=("stars", "std"),
        pct_1star=("is_1star", "mean"),
        pct_5star=("is_5star", "mean"),
        mean_text_len=("text_len", "mean"),
        mean_useful_received=("useful", "mean"),
        pct_hotel=("is_hotel", "mean"),
        pct_restaurant=("is_restaurant", "mean"),
        pct_spa=("is_spa", "mean"),
        pct_phl=("is_Philadelphia", "mean"),
        pct_tuc=("is_Tucson", "mean"),
        pct_tpa=("is_Tampa", "mean"),
        pct_nas=("is_Nashville", "mean"),
        pct_nol=("is_New_Orleans", "mean"),
    )
    agg["std_stars"] = agg["std_stars"].fillna(0)

    ucol = (sub.drop_duplicates("user_id")
               .set_index("user_id")[
                   ["u_review_count", "u_elite_years",
                    "u_yelping_since_year", "u_avg_stars",
                    "u_fans", "u_friends"]
               ].rename(columns={
                   "u_review_count": "total_yelp_reviews",
                   "u_elite_years": "elite_years",
                   "u_yelping_since_year": "joined_year",
                   "u_avg_stars": "global_avg_stars",
                   "u_fans": "fans",
                   "u_friends": "friends",
               }))
    feat = agg.join(ucol)
    feat["account_age_years"] = (
        (2022 - feat["joined_year"].fillna(2022)).clip(lower=0)
    )
    feat = feat.drop(columns="joined_year").astype("float32")

    feat.to_pickle(cache)
    print(f"  done in {round(time.time() - t0)}s; shape = {feat.shape}")
    return feat


# ============================ standardization ============================== #
def preprocess(feat: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Log-skewed counts, then z-score everything. Returns (X, column_names).

    Defensive: replaces NaN/Inf, clips extreme outliers, and uses float64 for
    the standardization arithmetic so float32 inputs can't overflow.
    """
    f = feat.copy()

    # log1p the heavy-tailed count columns (clipped at 0 so log1p never gets
    # a negative argument)
    skewed = ["n_reviews_here", "total_yelp_reviews", "fans", "friends",
              "mean_text_len", "mean_useful_received"]
    for c in skewed:
        f[c] = np.log1p(f[c].clip(lower=0))

    # 1) fill any NaNs with the column median (any cell can be NaN if upstream
    #    aggregation hit an empty group)
    f = f.fillna(f.median(numeric_only=True))
    # 2) replace +/-Inf with NaN, then median-fill again
    f = f.replace([np.inf, -np.inf], np.nan)
    f = f.fillna(f.median(numeric_only=True))
    # 3) cap each column at the 0.5 / 99.5 percentile so a single mega-outlier
    #    can't blow up std() or overflow float32 during matmul
    for c in f.columns:
        lo, hi = f[c].quantile([0.005, 0.995])
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            f[c] = f[c].clip(lo, hi)

    cols = list(f.columns)
    X = f.values.astype("float64")           # standardize in float64
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0                      # constant columns -> no scaling
    X = (X - mu) / sd
    # final scrub before returning
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
    assert np.isfinite(X).all(), "non-finite values still present after preprocess"
    return X, cols


# ================== embedding: autoencoder OR PCA fallback ================== #
def embed_autoencoder(X: np.ndarray, epochs: int = 25,
                      batch: int = 4096, lr: float = 1e-3,
                      device: str | None = None) -> np.ndarray:
    """Train a 21->12->2->12->21 autoencoder. Returns 2D embedding."""
    import torch
    import torch.nn as nn

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  training AE on {device}...")

    D = X.shape[1]
    enc = nn.Sequential(nn.Linear(D, 12), nn.Tanh(), nn.Linear(12, 2))
    dec = nn.Sequential(nn.Linear(2, 12), nn.Tanh(), nn.Linear(12, D))
    model = nn.Sequential(enc, dec).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    crit  = nn.MSELoss()

    X_t = torch.from_numpy(X).to(device)
    N = X_t.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        running = 0.0
        for s in range(0, N, batch):
            idx = perm[s:s + batch]
            x = X_t[idx]
            opt.zero_grad()
            y = model(x)
            loss = crit(y, x)
            loss.backward()
            opt.step()
            running += loss.item() * len(x)
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"    epoch {ep + 1:>3}  loss={running / N:.4f}")

    enc.eval()
    with torch.no_grad():
        Z = enc(X_t).cpu().numpy()
    return Z


def embed_pca(X: np.ndarray) -> np.ndarray:
    """Linear fallback: top-2 PCA components."""
    from sklearn.decomposition import PCA
    return PCA(n_components=2, random_state=0).fit_transform(X)


# =========================== clustering & plots ============================ #
def cluster_kmeans(Z: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
    return km.labels_, km.cluster_centers_


def fig_embedding(Z, labels, centers, out_path: Path,
                  method_label: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
              "#ffff33", "#a65628"]
    for j in range(len(centers)):
        m = labels == j
        idx = np.where(m)[0]
        if len(idx) > 5000:
            idx = np.random.choice(idx, 5000, replace=False)
        ax.scatter(Z[idx, 0], Z[idx, 1], s=4, c=colors[j % len(colors)],
                   alpha=0.45, label=f"C{j}  n={m.sum():,}")
    for j, c in enumerate(centers):
        ax.scatter(c[0], c[1], marker="X", s=220, c="black",
                   edgecolors="white", linewidth=1.5)
    ax.set_title(f"Reviewer 2D embedding ({method_label}) + K-Means")
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()


def fig_cluster_profile(profile: pd.DataFrame, out_path: Path) -> None:
    """Heatmap: clusters × selected features (z-scored within feature)."""
    cols = ["mean_stars", "pct_1star", "pct_5star", "std_stars",
            "elite_years", "fans", "friends", "total_yelp_reviews",
            "pct_hotel", "pct_restaurant", "pct_spa",
            "pct_phl", "pct_tuc", "pct_tpa", "pct_nas", "pct_nol"]
    M = profile[cols].T.copy()
    # z-score across clusters per row so the heatmap shows relative position
    Mz = (M.subtract(M.mean(axis=1), axis=0)
            .div(M.std(axis=1).replace(0, 1), axis=0)).astype(float)

    fig, ax = plt.subplots(figsize=(7, 8))
    im = ax.imshow(Mz.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels([f"C{j}" for j in M.columns])
    ax.set_yticks(range(M.shape[0]))
    ax.set_yticklabels(cols)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=8,
                    color="white" if abs(Mz.values[i, j]) > 1.2 else "black")
    plt.colorbar(im, ax=ax, label="z-score across clusters")
    ax.set_title("Cluster archetypes\n(values are raw means; color = z-score)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close()


# ================================ main ===================================== #
def main():
    project_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(project_root / "data"))
    p.add_argument("--out",  default=str(project_root / "output"))
    p.add_argument("--k", type=int, default=5,
                   help="number of K-Means clusters")
    p.add_argument("--epochs", type=int, default=25,
                   help="autoencoder epochs (ignored in PCA fallback)")
    args = p.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    if not data_dir.exists():
        sys.exit(f"data dir not found: {data_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"reading data from: {data_dir}")
    print(f"writing output to: {out_dir}\n")

    feat = build_reviewer_features(data_dir)
    X, cols = preprocess(feat)

    # try autoencoder; fall back to PCA on ImportError
    try:
        import torch  # noqa: F401
        method = "autoencoder"
        Z = embed_autoencoder(X, epochs=args.epochs)
    except ImportError:
        print("torch not installed -> falling back to PCA")
        method = "PCA (linear)"
        Z = embed_pca(X)

    labels, centers = cluster_kmeans(Z, k=args.k)
    sizes = np.bincount(labels)
    print(f"\nK-Means k={args.k} cluster sizes: {sizes.tolist()}")

    # profile each cluster
    feat_with = feat.copy()
    feat_with["cluster"] = labels
    profile = feat_with.groupby("cluster").mean(numeric_only=True).round(3)
    profile["n"] = feat_with.groupby("cluster").size()

    print("\ncluster profile (mean of each feature per cluster):")
    print(profile.T)

    # save
    fig_embedding(Z, labels, centers, out_dir / "fig_ae_embedding.png", method)
    fig_cluster_profile(profile, out_dir / "fig_ae_cluster_profile.png")
    profile.to_csv(out_dir / "ae_cluster_profile.csv")
    np.savez(out_dir / "ae_embedding.npz",
             user_id=np.array(feat.index, dtype=object),
             Z=Z, labels=labels, centers=centers,
             columns=np.array(cols, dtype=object))

    # human-readable summary file
    with open(out_dir / "ae_cluster_summary.txt", "w") as f:
        f.write(f"method:        {method}\n")
        f.write(f"k:             {args.k}\n")
        f.write(f"reviewers:     {len(feat):,}\n")
        f.write(f"features:      {len(cols)}  ({', '.join(cols)})\n\n")
        f.write("cluster profile (means):\n")
        f.write(profile.T.to_string())
        f.write("\n")

    print(f"\nfigures + tables written to {out_dir}")


if __name__ == "__main__":
    main()
