"""Memory embedding, clustering, and visualization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score


def embed_memories(
    memories: List[Dict[str, Any]],
    model_name: str = "all-MiniLM-L6-v2",
) -> np.ndarray:
    """Generate embeddings for memory texts using sentence-transformers.

    Args:
        memories: List of memory dicts (must have "text" key).
        model_name: Sentence-transformer model name.

    Returns:
        Numpy array of shape (N, embedding_dim).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    texts = [m["text"] for m in memories]
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings


def cluster_memories(
    embeddings: np.ndarray,
    k_range: Tuple[int, int] = (5, 25),
) -> Tuple[np.ndarray, int, Dict[int, float]]:
    """KMeans clustering with automatic k selection via Silhouette Score.

    Args:
        embeddings: (N, D) array.
        k_range: (min_k, max_k) inclusive range to search.

    Returns:
        (labels, best_k, scores_dict) where scores_dict maps k to silhouette score.
    """
    scores: Dict[int, float] = {}
    best_k = k_range[0]
    best_score = -1.0

    for k in range(k_range[0], k_range[1] + 1):
        if k >= len(embeddings):
            break
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(embeddings)
        score = silhouette_score(embeddings, labels)
        scores[k] = score
        if score > best_score:
            best_score = score
            best_k = k

    km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = km.fit_predict(embeddings)
    return labels, best_k, scores


def plot_silhouette_curve(
    scores: Dict[int, float],
    best_k: int,
    output_path: str | Path,
) -> None:
    """Plot Silhouette Score vs k with best k highlighted."""
    ks = sorted(scores.keys())
    vals = [scores[k] for k in ks]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ks, vals, "o-", color="steelblue")
    ax.axvline(best_k, color="red", linestyle="--", alpha=0.7, label=f"best k={best_k}")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Score vs k")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def visualize_clusters(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: str | Path,
    title: str = "Memory Clusters (t-SNE)",
) -> None:
    """t-SNE 2D scatter plot colored by cluster."""
    perplexity = min(30, len(embeddings) - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))
    unique_labels = np.unique(labels)
    cmap = plt.cm.get_cmap("tab20", len(unique_labels))

    for i, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=[cmap(i)], label=f"C{label}", s=30, alpha=0.7,
        )

    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7, ncol=2)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def cluster_summary(
    memories: List[Dict[str, Any]],
    labels: np.ndarray,
    embeddings: np.ndarray,
) -> List[Dict[str, Any]]:
    """Summary of each cluster: size + 3 representative texts (closest to centroid)."""
    unique_labels = np.unique(labels)
    summaries = []
    for label in unique_labels:
        mask = labels == label
        indices = np.where(mask)[0]
        cluster_embeds = embeddings[indices]
        centroid = cluster_embeds.mean(axis=0)
        dists = np.linalg.norm(cluster_embeds - centroid, axis=1)
        closest = np.argsort(dists)[:3]
        samples = [memories[indices[j]]["text"] for j in closest]
        summaries.append({
            "cluster_id": int(label),
            "size": int(mask.sum()),
            "samples": samples,
        })
    return summaries


def export_clustering(
    memories: List[Dict[str, Any]],
    labels: np.ndarray,
    embeddings: np.ndarray,
    metadata: Dict[str, Any],
    output_path: str | Path,
) -> None:
    """Export clustering results as JSON."""
    records = []
    for i, mem in enumerate(memories):
        rec = dict(mem)
        rec["cluster"] = int(labels[i])
        rec["embedding"] = embeddings[i].tolist()
        records.append(rec)

    output = {
        **metadata,
        "memories": records,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
