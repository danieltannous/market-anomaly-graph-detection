"""
src/stage3_feature_extraction.py
=================================
Stage 3: Graph Metric Extraction

This script extracts comprehensive graph-level metrics from the networks
constructed in Stage 2, producing multivariate time series that form the
feature space for anomaly detection in Stage 4.

Pipeline:
    1. Load MST and threshold edge lists from Stage 2
    2. Load correlation summaries (spectral properties already computed)
    3. For each window, reconstruct the NetworkX graph and compute:
       - MST metrics (normalised tree length, diameter, hub structure, etc.)
       - Threshold network metrics (density, clustering, modularity, etc.)
       - MST survival ratio (structural persistence between windows)
    4. Merge all metrics with spectral properties from Stage 2
    5. Compute the Laplacian-based spectral features (algebraic connectivity)
    6. Generate combined feature DataFrames for each market
    7. Produce exploratory time series plots with crisis periods shaded

Usage:
    python -m src.stage3_feature_extraction              # Both markets
    python -m src.stage3_feature_extraction --sp500      # S&P 500 only
    python -m src.stage3_feature_extraction --crypto     # Crypto only

Author: Daniel Tannous
Date: 2026
"""

import sys
import time
import logging
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import community as community_louvain
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    NETWORKS_DIR, FEATURES_DIR, FIGURES_DIR, REPORTS_DIR,
    SP500_EVENTS, CRYPTO_EVENTS,
    RANDOM_SEED,
)

# Suppress community detection warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)

# ──────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(REPORTS_DIR / "stage3_log.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)



# SECTION 1: GRAPH RECONSTRUCTION FROM EDGE LISTS


def reconstruct_graph(edge_df: pd.DataFrame) -> nx.Graph:
    """
    Reconstruct a NetworkX graph from a stored edge DataFrame.

    Parameters
    ----------
    edge_df : pd.DataFrame
        Edge list for a single window with columns:
        [source, target, weight, correlation].

    Returns
    -------
    nx.Graph
        Reconstructed undirected weighted graph.
    """
    G = nx.Graph()
    for _, row in edge_df.iterrows():
        G.add_edge(
            row["source"], row["target"],
            weight=row["weight"],
            correlation=row["correlation"],
        )
    return G



# SECTION 2: MST METRIC COMPUTATION


def compute_mst_metrics(G: nx.Graph) -> dict:
    """
    Compute graph-level metrics from a Minimum Spanning Tree.

    Metrics extracted:
        - normalised_tree_length: Average MST edge weight (Mantegna distance).
          Decreases during crises as correlations increase (Onnela et al., 2003).
        - avg_shortest_path: Mean shortest path length in the tree.
        - diameter: Maximum shortest path length (longest chain in the tree).
        - degree_mean: Mean node degree (always ~2 for trees, but varies
          slightly when assets are dropped from some windows).
        - degree_variance: Variance of degree distribution. Higher values
          indicate more hub-like structure (star topology).
        - degree_max: Maximum degree — identifies the strongest hub stock.
        - betweenness_mean: Mean betweenness centrality. Higher in chain-like
          trees, lower in star-like trees.
        - betweenness_max: Maximum betweenness centrality — the most
          "bridge-like" node in the MST.

    Parameters
    ----------
    G : nx.Graph
        MST graph with 'weight' edge attribute (Mantegna distance).

    Returns
    -------
    dict
        Computed metrics.
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()

    if n_nodes < 2 or n_edges == 0:
        return {k: np.nan for k in [
            "mst_normalised_tree_length", "mst_avg_shortest_path",
            "mst_diameter", "mst_degree_mean", "mst_degree_variance",
            "mst_degree_max", "mst_betweenness_mean", "mst_betweenness_max",
            "mst_n_nodes", "mst_n_edges",
        ]}

    # Edge weights (Mantegna distances)
    weights = [d["weight"] for _, _, d in G.edges(data=True)]
    normalised_tree_length = np.mean(weights)

    # Shortest path metrics (unweighted — counting hops in the tree)
    avg_shortest_path = nx.average_shortest_path_length(G)
    diameter = nx.diameter(G)

    # Degree statistics
    degrees = [d for _, d in G.degree()]
    degree_mean = np.mean(degrees)
    degree_variance = np.var(degrees)
    degree_max = max(degrees)

    # Betweenness centrality (normalised)
    betweenness = nx.betweenness_centrality(G, normalized=True)
    betweenness_values = list(betweenness.values())
    betweenness_mean = np.mean(betweenness_values)
    betweenness_max = max(betweenness_values)

    return {
        "mst_normalised_tree_length": normalised_tree_length,
        "mst_avg_shortest_path": avg_shortest_path,
        "mst_diameter": diameter,
        "mst_degree_mean": degree_mean,
        "mst_degree_variance": degree_variance,
        "mst_degree_max": degree_max,
        "mst_betweenness_mean": betweenness_mean,
        "mst_betweenness_max": betweenness_max,
        "mst_n_nodes": n_nodes,
        "mst_n_edges": n_edges,
    }


def compute_survival_ratio(
    current_edges: set[tuple], previous_edges: set[tuple]
) -> float:
    """
    Compute the survival ratio between consecutive MST windows.

    The survival ratio measures what fraction of edges in the current MST
    were also present in the previous MST. It captures structural persistence:
    a high ratio means the network is stable, while a low ratio indicates
    rapid restructuring — a hallmark of market regime changes.

    Introduced by Onnela et al. (2003) who showed it drops sharply
    during market crashes as the hierarchical backbone reorganises.

    Parameters
    ----------
    current_edges : set[tuple]
        Set of (source, target) tuples for current window's MST.
    previous_edges : set[tuple]
        Set of (source, target) tuples for previous window's MST.

    Returns
    -------
    float
        Fraction of current edges that also appeared in the previous MST.
        Range: [0, 1]. Values near 1 = stable, near 0 = complete restructuring.
    """
    if len(current_edges) == 0:
        return np.nan

    # Edges are undirected, so normalise to (min, max) ordering
    current_normalised = {tuple(sorted(e)) for e in current_edges}
    previous_normalised = {tuple(sorted(e)) for e in previous_edges}

    overlap = current_normalised & previous_normalised
    return len(overlap) / len(current_normalised)



# SECTION 3: THRESHOLD NETWORK METRIC COMPUTATION


def compute_threshold_metrics(G: nx.Graph) -> dict:
    """
    Compute graph-level metrics from a threshold network.

    These metrics capture different structural aspects of the market:
        - density: Fraction of possible edges present. Rises during crises.
        - clustering_coefficient: Average local clustering. Measures how
          tightly interconnected local neighbourhoods are.
        - transitivity: Global clustering coefficient. Similar to clustering
          but computed globally rather than averaged locally.
        - modularity: Strength of community structure (Louvain algorithm).
          DROPS during crises as sectors merge (Samal et al., 2021).
        - n_communities: Number of detected communities. Drops during crises.
        - n_components: Number of connected components. Usually 1 during
          crises (everything connected) but may fragment during normal times.
        - avg_shortest_path_lcc: Average shortest path in the largest
          connected component. Decreases during crises.
        - degree statistics: Mean, variance, max degree.
        - betweenness: Centrality measures for the threshold network.

    Parameters
    ----------
    G : nx.Graph
        Threshold network with 'weight' and 'correlation' edge attributes.

    Returns
    -------
    dict
        Computed metrics.
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()

    if n_nodes < 2:
        return {k: np.nan for k in [
            "thresh_density", "thresh_clustering_coefficient",
            "thresh_transitivity", "thresh_modularity", "thresh_n_communities",
            "thresh_n_components", "thresh_avg_shortest_path_lcc",
            "thresh_degree_mean", "thresh_degree_variance", "thresh_degree_max",
            "thresh_betweenness_mean", "thresh_betweenness_max",
            "thresh_n_nodes", "thresh_n_edges",
        ]}

    # Density
    density = nx.density(G)

    # Clustering
    clustering_coefficient = nx.average_clustering(G)
    transitivity = nx.transitivity(G)

    # Community detection (Louvain algorithm)
    # Returns a dict: {node: community_id}
    try:
        partition = community_louvain.best_partition(G, random_state=RANDOM_SEED)
        modularity = community_louvain.modularity(partition, G)
        n_communities = len(set(partition.values()))
    except Exception:
        # Can fail on very sparse or empty graphs
        modularity = np.nan
        n_communities = np.nan

    # Connected components
    n_components = nx.number_connected_components(G)

    # Average shortest path length of the largest connected component
    if n_components == 1 and n_edges > 0:
        avg_shortest_path_lcc = nx.average_shortest_path_length(G)
    elif n_edges > 0:
        lcc_nodes = max(nx.connected_components(G), key=len)
        lcc = G.subgraph(lcc_nodes).copy()
        if lcc.number_of_nodes() > 1:
            avg_shortest_path_lcc = nx.average_shortest_path_length(lcc)
        else:
            avg_shortest_path_lcc = np.nan
    else:
        avg_shortest_path_lcc = np.nan

    # Degree statistics
    degrees = [d for _, d in G.degree()]
    degree_mean = np.mean(degrees) if degrees else np.nan
    degree_variance = np.var(degrees) if degrees else np.nan
    degree_max = max(degrees) if degrees else np.nan

    # Betweenness centrality
    if n_edges > 0:
        betweenness = nx.betweenness_centrality(G, normalized=True)
        betweenness_values = list(betweenness.values())
        betweenness_mean = np.mean(betweenness_values)
        betweenness_max = max(betweenness_values)
    else:
        betweenness_mean = np.nan
        betweenness_max = np.nan

    return {
        "thresh_density": density,
        "thresh_clustering_coefficient": clustering_coefficient,
        "thresh_transitivity": transitivity,
        "thresh_modularity": modularity,
        "thresh_n_communities": n_communities,
        "thresh_n_components": n_components,
        "thresh_avg_shortest_path_lcc": avg_shortest_path_lcc,
        "thresh_degree_mean": degree_mean,
        "thresh_degree_variance": degree_variance,
        "thresh_degree_max": degree_max,
        "thresh_betweenness_mean": betweenness_mean,
        "thresh_betweenness_max": betweenness_max,
        "thresh_n_nodes": n_nodes,
        "thresh_n_edges": n_edges,
    }



# SECTION 4: SPECTRAL FEATURE COMPUTATION (FROM THRESHOLD NETWORK)


def compute_laplacian_spectral_features(G: nx.Graph) -> dict:
    """
    Compute Laplacian-based spectral features from a threshold network.

    The graph Laplacian L = D - A (where D is the degree matrix and A is
    the adjacency matrix) encodes fundamental structural information:
        - algebraic_connectivity (Fiedler value): Second-smallest eigenvalue
          of L. Measures how well-connected the graph is. Higher values mean
          more robust connectivity. Kikuchi et al. (2024) linked this to
          financial network fragility.
        - spectral_gap: Difference between the two smallest non-zero
          Laplacian eigenvalues. Controls information diffusion speed.

    Parameters
    ----------
    G : nx.Graph
        Threshold network.

    Returns
    -------
    dict
        Spectral features from the Laplacian.
    """
    n = G.number_of_nodes()

    if n < 3 or G.number_of_edges() == 0:
        return {
            "spectral_algebraic_connectivity": np.nan,
            "spectral_gap": np.nan,
        }

    try:
        # NetworkX algebraic_connectivity uses the Fiedler vector method
        alg_conn = nx.algebraic_connectivity(G, seed=RANDOM_SEED)

        # For spectral gap, compute Laplacian eigenvalues directly
        laplacian = nx.laplacian_matrix(G).toarray().astype(float)
        eigenvalues = np.linalg.eigvalsh(laplacian)
        eigenvalues = np.sort(eigenvalues)

        # Find non-zero eigenvalues (skip the first which should be ~0)
        nonzero_eigs = eigenvalues[eigenvalues > 1e-10]
        if len(nonzero_eigs) >= 2:
            spectral_gap = nonzero_eigs[1] - nonzero_eigs[0]
        else:
            spectral_gap = np.nan

    except Exception:
        alg_conn = np.nan
        spectral_gap = np.nan

    return {
        "spectral_algebraic_connectivity": alg_conn,
        "spectral_gap": spectral_gap,
    }



# SECTION 5: MAIN EXTRACTION PIPELINE


def extract_features_for_market(
    market_name: str,
    network_dir: Path,
) -> pd.DataFrame:
    """
    Extract all graph metrics for a single market across all windows.

    For each window:
        1. Reconstruct MST and threshold graphs from edge lists
        2. Compute MST metrics (8 features)
        3. Compute threshold metrics (14 features)
        4. Compute Laplacian spectral features (2 features)
        5. Compute MST survival ratio (1 feature)
        6. Merge with correlation summaries from Stage 2 (12 features)

    Total: ~37 features per window — far exceeding the 1-2 typical
    in existing studies, which is a core contribution of this dissertation.

    Parameters
    ----------
    market_name : str
        Label for logging ('S&P 500' or 'Crypto').
    network_dir : Path
        Directory containing Stage 2 outputs for this market.

    Returns
    -------
    pd.DataFrame
        Combined feature DataFrame with DatetimeIndex (center_date)
        and one column per metric.
    """
    logger.info(f"Extracting features for {market_name}...")

    # Load Stage 2 outputs
    mst_edges = pd.read_parquet(network_dir / "mst_edges.parquet")
    thresh_edges = pd.read_parquet(network_dir / "threshold_edges.parquet")
    corr_summaries = pd.read_parquet(network_dir / "correlation_summaries.parquet")
    construction_log = pd.read_csv(network_dir / "construction_log.csv")

    window_ids = sorted(construction_log["window_id"].unique())
    n_windows = len(window_ids)
    logger.info(f"  Processing {n_windows} windows...")

    # Group edges by window for efficient lookup
    mst_by_window = dict(tuple(mst_edges.groupby("window_id")))
    thresh_by_window = dict(tuple(thresh_edges.groupby("window_id")))

    all_features = []
    previous_mst_edges_set = set()

    for wid in tqdm(window_ids, desc=f"{market_name} features", unit="window"):
        # Reconstruct graphs
        mst_edge_df = mst_by_window.get(wid, pd.DataFrame())
        thresh_edge_df = thresh_by_window.get(wid, pd.DataFrame())

        mst_graph = reconstruct_graph(mst_edge_df) if len(mst_edge_df) > 0 else nx.Graph()
        thresh_graph = reconstruct_graph(thresh_edge_df) if len(thresh_edge_df) > 0 else nx.Graph()

        # Also add isolated nodes to threshold graph so node count is correct
        log_row = construction_log[construction_log["window_id"] == wid].iloc[0]
        all_nodes_in_mst = set(mst_graph.nodes())
        for node in all_nodes_in_mst:
            if node not in thresh_graph:
                thresh_graph.add_node(node)

        # Compute MST metrics
        mst_metrics = compute_mst_metrics(mst_graph)

        # Compute MST survival ratio
        current_mst_edges_set = set(mst_graph.edges())
        if len(previous_mst_edges_set) > 0:
            survival_ratio = compute_survival_ratio(
                current_mst_edges_set, previous_mst_edges_set
            )
        else:
            survival_ratio = np.nan  # First window has no predecessor
        mst_metrics["mst_survival_ratio"] = survival_ratio
        previous_mst_edges_set = current_mst_edges_set

        # Compute threshold network metrics
        thresh_metrics = compute_threshold_metrics(thresh_graph)

        # Compute Laplacian spectral features
        spectral_features = compute_laplacian_spectral_features(thresh_graph)

        # Merge all features for this window
        window_features = {"window_id": wid}
        window_features.update(mst_metrics)
        window_features.update(thresh_metrics)
        window_features.update(spectral_features)

        all_features.append(window_features)

    # Build features DataFrame
    features_df = pd.DataFrame(all_features)

    # Merge with correlation summaries from Stage 2 (spectral properties
    # of the correlation matrix: eigenvalues, entropy, etc.)
    corr_cols = [
        "window_id", "center_date", "start_date", "end_date",
        "mean_correlation", "std_correlation", "median_correlation",
        "min_correlation", "max_correlation", "pct_above_threshold",
        "largest_eigenvalue", "second_eigenvalue", "eigenvalue_ratio",
        "eigenvalue_entropy", "n_assets",
    ]
    available_cols = [c for c in corr_cols if c in corr_summaries.columns]
    corr_to_merge = corr_summaries[available_cols].copy()

    # Rename correlation summary columns with 'corr_' prefix for clarity
    # (except window_id and date columns)
    rename_map = {}
    for col in corr_to_merge.columns:
        if col not in ["window_id", "center_date", "start_date", "end_date"]:
            rename_map[col] = f"corr_{col}"
    corr_to_merge = corr_to_merge.rename(columns=rename_map)

    features_df = features_df.merge(corr_to_merge, on="window_id", how="left")

    # Set center_date as the index (this is the time label for each window)
    features_df["center_date"] = pd.to_datetime(features_df["center_date"])
    features_df = features_df.set_index("center_date").sort_index()

    # Log feature summary
    feature_cols = [c for c in features_df.columns if c not in
                    ["window_id", "start_date", "end_date"]]
    logger.info(f"  Extracted {len(feature_cols)} features across {n_windows} windows")
    logger.info(f"  Date range: {features_df.index.min().date()} to {features_df.index.max().date()}")

    # Check for excessive NaN
    nan_pct = features_df[feature_cols].isna().mean() * 100
    high_nan = nan_pct[nan_pct > 10]
    if len(high_nan) > 0:
        logger.warning(f"  Features with >10% NaN: {dict(high_nan.round(1))}")

    return features_df



# SECTION 6: EXPLORATORY VISUALISATION


def plot_feature_timeseries(
    features_df: pd.DataFrame,
    market_name: str,
    events: dict,
    output_path: Path,
):
    """
    Plot key graph metrics over time with crisis periods shaded.

    Produces a multi-panel figure showing the most informative metrics
    for the dissertation results chapter. Crisis events are marked with
    vertical dashed lines and shaded regions.

    Parameters
    ----------
    features_df : pd.DataFrame
        Feature DataFrame with DatetimeIndex.
    market_name : str
        Market label for the plot title.
    events : dict
        Crisis event timeline {name: 'YYYY-MM-DD'}.
    output_path : Path
        Where to save the figure.
    """
    # Select the 8 most important metrics for visualisation
    key_metrics = [
        ("corr_mean_correlation", "Mean Correlation", "#2c3e50"),
        ("corr_largest_eigenvalue", "Largest Eigenvalue", "#e74c3c"),
        ("mst_normalised_tree_length", "MST Norm. Tree Length", "#27ae60"),
        ("mst_survival_ratio", "MST Survival Ratio", "#8e44ad"),
        ("thresh_density", "Threshold Density", "#d35400"),
        ("thresh_modularity", "Modularity (Louvain)", "#2980b9"),
        ("thresh_clustering_coefficient", "Clustering Coefficient", "#16a085"),
        ("spectral_algebraic_connectivity", "Algebraic Connectivity", "#c0392b"),
    ]

    # Filter to metrics that exist in the DataFrame
    available_metrics = [
        (col, label, color) for col, label, color in key_metrics
        if col in features_df.columns
    ]

    n_panels = len(available_metrics)
    fig, axes = plt.subplots(n_panels, 1, figsize=(14, 2.5 * n_panels),
                              sharex=True)
    if n_panels == 1:
        axes = [axes]

    dates = features_df.index

    for ax, (col, label, color) in zip(axes, available_metrics):
        values = features_df[col]
        ax.plot(dates, values, color=color, linewidth=0.8, alpha=0.9)
        ax.set_ylabel(label, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.3)

        # Add crisis event markers
        for event_name, event_date_str in events.items():
            event_date = pd.Timestamp(event_date_str)
            if dates.min() <= event_date <= dates.max():
                ax.axvline(event_date, color="red", linestyle="--",
                          alpha=0.4, linewidth=0.7)

    # Format x-axis
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlabel("Date", fontsize=10)

    fig.suptitle(
        f"{market_name} — Graph Metric Time Series",
        fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)

    logger.info(f"  Saved time series plot: {output_path}")


def plot_feature_correlation_matrix(
    features_df: pd.DataFrame,
    market_name: str,
    output_path: Path,
):
    """
    Plot the correlation matrix between all graph features.

    This reveals redundancy between features (e.g., density and mean
    correlation are highly correlated) and identifies independent
    information sources — important for interpreting ensemble results.
    """
    # Select numeric feature columns only
    feature_cols = [c for c in features_df.columns if c not in
                    ["window_id", "start_date", "end_date",
                     "mst_n_nodes", "mst_n_edges", "thresh_n_nodes",
                     "thresh_n_edges", "corr_n_assets"]]
    numeric_features = features_df[feature_cols].select_dtypes(include=[np.number])

    corr = numeric_features.corr()

    fig, ax = plt.subplots(figsize=(14, 11))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticklabels(corr.columns, fontsize=7)

    plt.colorbar(im, ax=ax, shrink=0.8, label="Pearson Correlation")
    ax.set_title(
        f"{market_name} — Feature Inter-Correlation Matrix",
        fontsize=12, fontweight="bold", pad=10
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)

    logger.info(f"  Saved feature correlation matrix: {output_path}")

    # Save numeric correlation matrix as CSV too
    csv_path = output_path.with_suffix(".csv")
    corr.to_csv(csv_path)

    return corr



# SECTION 7: MAIN ENTRY POINT


def main():
    parser = argparse.ArgumentParser(
        description="Stage 3: Graph Metric Extraction"
    )
    parser.add_argument("--sp500", action="store_true", help="S&P 500 only")
    parser.add_argument("--crypto", action="store_true", help="Crypto only")
    args = parser.parse_args()

    run_both = not args.sp500 and not args.crypto

    start_time = time.time()
    logger.info("=" * 70)
    logger.info("STAGE 3: GRAPH METRIC EXTRACTION")
    logger.info("=" * 70)

    np.random.seed(RANDOM_SEED)

    sp500_features = None
    crypto_features = None

    # S&P 500
    if args.sp500 or run_both:
        sp500_features = extract_features_for_market(
            market_name="S&P 500",
            network_dir=NETWORKS_DIR / "sp500",
        )
        sp500_features.to_parquet(FEATURES_DIR / "sp500_combined_features.parquet")
        logger.info(f"  Saved: {FEATURES_DIR / 'sp500_combined_features.parquet'}")

        # Generate plots
        plot_feature_timeseries(
            sp500_features, "S&P 500", SP500_EVENTS,
            FIGURES_DIR / "sp500_metric_timeseries.png",
        )
        plot_feature_correlation_matrix(
            sp500_features, "S&P 500",
            FIGURES_DIR / "sp500_feature_correlations.png",
        )

    # Crypto
    if args.crypto or run_both:
        crypto_features = extract_features_for_market(
            market_name="Crypto",
            network_dir=NETWORKS_DIR / "crypto",
        )
        crypto_features.to_parquet(FEATURES_DIR / "crypto_combined_features.parquet")
        logger.info(f"  Saved: {FEATURES_DIR / 'crypto_combined_features.parquet'}")

        # Generate plots
        plot_feature_timeseries(
            crypto_features, "Cryptocurrency", CRYPTO_EVENTS,
            FIGURES_DIR / "crypto_metric_timeseries.png",
        )
        plot_feature_correlation_matrix(
            crypto_features, "Cryptocurrency",
            FIGURES_DIR / "crypto_feature_correlations.png",
        )

    elapsed = time.time() - start_time
    logger.info("=" * 70)
    logger.info(f"STAGE 3 COMPLETE in {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)")
    logger.info("=" * 70)

    # Print summary
    print("\n" + "=" * 70)
    print("STAGE 3 OUTPUT SUMMARY")
    print("=" * 70)

    output_files = [
        ("S&P 500 combined features", FEATURES_DIR / "sp500_combined_features.parquet"),
        ("Crypto combined features", FEATURES_DIR / "crypto_combined_features.parquet"),
        ("S&P 500 metric time series plot", FIGURES_DIR / "sp500_metric_timeseries.png"),
        ("Crypto metric time series plot", FIGURES_DIR / "crypto_metric_timeseries.png"),
        ("S&P 500 feature correlation plot", FIGURES_DIR / "sp500_feature_correlations.png"),
        ("S&P 500 feature correlation CSV", FIGURES_DIR / "sp500_feature_correlations.csv"),
        ("Crypto feature correlation plot", FIGURES_DIR / "crypto_feature_correlations.png"),
        ("Crypto feature correlation CSV", FIGURES_DIR / "crypto_feature_correlations.csv"),
    ]

    for label, path in output_files:
        exists = "Y" if path.exists() else "X"
        size = ""
        if path.exists():
            size_bytes = path.stat().st_size
            if size_bytes > 1_000_000:
                size = f" ({size_bytes / 1_000_000:.1f} MB)"
            else:
                size = f" ({size_bytes / 1_000:.1f} KB)"
        print(f"  [{exists}] {label}: {path.name}{size}")

    if sp500_features is not None:
        feature_cols = [c for c in sp500_features.columns if c not in
                        ["window_id", "start_date", "end_date"]]
        print(f"\nS&P 500: {len(feature_cols)} features x {len(sp500_features)} windows")
        print(f"  Date range: {sp500_features.index.min().date()} to {sp500_features.index.max().date()}")

    if crypto_features is not None:
        feature_cols = [c for c in crypto_features.columns if c not in
                        ["window_id", "start_date", "end_date"]]
        print(f"\nCrypto: {len(feature_cols)} features x {len(crypto_features)} windows")
        print(f"  Date range: {crypto_features.index.min().date()} to {crypto_features.index.max().date()}")

    print(f"\nTotal runtime: {elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
