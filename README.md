# How perplexity changes a t-SNE plot

Project a ten-dimensional dataset with known clusters at five t-SNE
perplexity values. Compare the plots with measurements of what each
projection preserves or distorts.

## Why

Perplexity is effectively t-SNE's most important hyperparameter: it is a rough
estimate of how many neighbors each point has, and different values produce
wildly different 2-D pictures of the same data. Because the demo controls the
ground truth (one large wide cluster, one small tight cluster sitting nearby,
one cluster far away), it can quantify the classic pitfalls:

1. **Cluster shape** in the projection does not resemble the original shape.
2. **Cluster size means nothing** — t-SNE tends to equalize a 6x spread
   difference (watch the `spread A/B` column collapse toward 1).
3. **The axes have no inherent meaning** — coordinates differ arbitrarily
   across perplexities.
4. **Inter-cluster distances mean nothing** — the far/near distance ratio in
   the embedding drifts away from the true value.
5. **Extreme perplexities produce pure artifacts** — very low values shatter
   clusters; very high values blur local structure.

A `trustworthiness` score is reported for each projection to show that a plot
can preserve local neighborhoods well while still misleading you about global
structure. Practical starting range for perplexity: 5–50.

## Code map

| File | Responsibility |
| --- | --- |
| `dataset.py` | Builds the 10-D three-cluster dataset with asymmetric sizes, spreads, and distances |
| `metrics.py` | Distortion measurements: spread ratio, far/near centroid distance ratio, sklearn trustworthiness |
| `main.py` | Runs the perplexity sweep, prints the metric table, saves `tsne_perplexity_grid.png` |

## Architecture

![How perplexity changes a t-SNE plot · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python main.py            # table + grid figure
python main.py --no-plot  # table only
```

Runtime is under a minute on CPU (500 points, 5 embeddings).

## References

- scikit-learn t-SNE: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html
- Wattenberg, Viégas, Johnson, "How to Use t-SNE Effectively": https://distill.pub/2016/misread-tsne/
