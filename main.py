"""Sweep t-SNE perplexity on a dataset with known structure and measure the lies.

Usage:
    python main.py            # metric table + tsne_perplexity_grid.png
    python main.py --no-plot  # metric table only
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

from dataset import make_clusters
from metrics import centroid_distance_ratio, local_trustworthiness, spread_ratio

PERPLEXITIES = [2, 5, 30, 50, 100]


def run_tsne(X: np.ndarray, perplexity: float, seed: int = 0) -> np.ndarray:
    tsne = TSNE(n_components=2, perplexity=perplexity, init="pca",
                learning_rate="auto", random_state=seed)
    return tsne.fit_transform(X)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    X, labels = make_clusters()

    print("Ground truth (10-D data):")
    print(f"  spread ratio A/B (wide vs tight): {spread_ratio(X, labels):6.2f}")
    print(f"  distance ratio (A-C far / A-B near): {centroid_distance_ratio(X, labels):6.2f}")
    print()

    header = (f"{'perplexity':>10} {'spread A/B':>11} {'dist far/near':>14} "
              f"{'trustworthiness':>16}")
    print(header)
    print("-" * len(header))

    embeddings = {}
    for p in PERPLEXITIES:
        emb = run_tsne(X, p)
        embeddings[p] = emb
        print(f"{p:>10} {spread_ratio(emb, labels):>11.2f} "
              f"{centroid_distance_ratio(emb, labels):>14.2f} "
              f"{local_trustworthiness(X, emb):>16.3f}")

    print()
    print("Reading the table:")
    print("- 'spread A/B' near 1 means the plot equalized very different cluster")
    print("  sizes -> cluster size in a t-SNE plot means nothing.")
    print("- 'dist far/near' drifting from the ground-truth value means the")
    print("  global layout (which clusters are close) was not preserved.")
    print("- trustworthiness only certifies LOCAL neighborhoods; a projection can")
    print("  score high while still lying about shape, size, and distance.")
    print("- practical starting range for perplexity: 5-50, then sweep.")

    if not args.no_plot:
        fig, axes = plt.subplots(1, len(PERPLEXITIES), figsize=(4 * len(PERPLEXITIES), 4))
        for ax, p in zip(axes, PERPLEXITIES):
            emb = embeddings[p]
            for c, color in zip((0, 1, 2), ("tab:blue", "tab:red", "tab:green")):
                pts = emb[labels == c]
                ax.scatter(pts[:, 0], pts[:, 1], s=6, c=color, label=f"cluster {c}")
            ax.set_title(f"perplexity = {p}")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0].legend(loc="best", fontsize=8)
        fig.suptitle("Same data, five very different stories")
        fig.tight_layout()
        fig.savefig("tsne_perplexity_grid.png", dpi=150)
        print("\nsaved tsne_perplexity_grid.png")


if __name__ == "__main__":
    main()
