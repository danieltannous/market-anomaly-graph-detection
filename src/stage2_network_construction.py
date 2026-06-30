"""
src/stage2_network_construction.py
===================================
Stage 2: Network Construction

This script transforms the log return data from Stage 1 into time-varying
financial networks using rolling-window correlation analysis.

Pipeline:
    1. Load processed return data from Stage 1
    2. Define rolling windows (start/end dates, step size)
    3. For each window:
       a. Compute the Pearson correlation matrix
       b. Convert to Mantegna distance matrix: d_ij = sqrt(2(1 - rho_ij))
       c. Construct the Minimum Spanning Tree (MST)
       d. Construct the threshold network (|rho| > tau)
    4. Save all networks and a construction log

Design Decisions:
    - Window size 120 days for S&P 500: captures quarterly dynamics,
      satisfies W > N (120 > 100) for reliable correlation estimation.
      Isogai (2017) found rolling correlations more robust than DCC-GARCH.
    - Window size 60 days for crypto: W/N = 60/21 ≈ 2.9, good ratio.
      Shorter window captures the faster regime changes in crypto markets.
    - Step size 5 days: weekly network snapshots balance smooth evolution
      against computational cost and statistical independence.
    - Both MST and threshold constructed: MST provides hierarchical
      backbone and normalised tree length; threshold provides density,
      clustering, and modularity signals.
    - Networks stored as compressed DataFrames (Parquet) rather than
      individual edge list files, for efficient loading in Stage 3.

Usage:
    python -m src.stage2_network_construction              # Both markets
    python -m src.stage2_network_construction --sp500      # S&P 500 only
    python -m src.stage2_network_construction --crypto     # Crypto only

Author: [Daniel Tannous]
Date: 2026
"""

import sys
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import networkx as nx
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    PROCESSED_DIR, NETWORKS_DIR, REPORTS_DIR,
    SP500_WINDOW_SIZE, CRYPTO_WINDOW_SIZE,
    WINDOW_STEP, CORRELATION_THRESHOLD,
    RANDOM_SEED,
)


# Logging Configuration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(REPORTS_DIR / "stage2_log.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


# SECTION 1: CORRELATION AND DISTANCE COMPUTATION

def compute_correlation_matrix(
    returns_window: pd.DataFrame,
    method: str = "pearson",
) -> pd.DataFrame:
    """
    Compute the pairwise correlation matrix for a window of returns.

    Parameters
    ----------
    returns_window : pd.DataFrame
        Log returns for a single rolling window. Shape: (W, N) where
        W = window size, N = number of assets.
    method : str
        Correlation method: 'pearson' (default) or 'spearman'.
        Pearson is standard in the literature (Mantegna, 1999).
        Spearman is tested in robustness analysis (Stage 6).

    Returns
    -------
    pd.DataFrame
        N x N correlation matrix with values in [-1, 1].
    """
    if method == "pearson":
        corr = returns_window.corr(method="pearson")
    elif method == "spearman":
        corr = returns_window.corr(method="spearman")
    else:
        raise ValueError(f"Unknown correlation method: {method}")

    return corr


def correlation_to_distance(corr_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a correlation matrix to a Mantegna distance matrix.

    The Mantegna distance is defined as:
        d_ij = sqrt(2 * (1 - rho_ij))

    Properties (justified in methodology):
        - d_ij = 0 when rho_ij = 1 (perfect positive correlation)
        - d_ij = sqrt(2) ≈ 1.414 when rho_ij = 0 (uncorrelated)
        - d_ij = 2 when rho_ij = -1 (perfect negative correlation)
        - Satisfies the triangle inequality (proven by Mantegna, 1999)
        - Equals the Euclidean chord distance between normalised return
          vectors projected onto a unit hypersphere

    Parameters
    ----------
    corr_matrix : pd.DataFrame
        N x N correlation matrix.

    Returns
    -------
    pd.DataFrame
        N x N distance matrix with values in [0, 2].
    """
    # Clip correlations to [-1, 1] to handle floating-point precision
    # issues that can produce values marginally outside this range
    corr_clipped = corr_matrix.clip(lower=-1.0, upper=1.0)

    distance = np.sqrt(2.0 * (1.0 - corr_clipped))

    return distance


# SECTION 2: NETWORK CONSTRUCTION

def build_mst(distance_matrix: pd.DataFrame) -> nx.Graph:
    """
    Construct the Minimum Spanning Tree from a distance matrix.

    The MST connects all N nodes with exactly N-1 edges such that the
    total edge weight (sum of distances) is minimised. This preserves
    the strongest hierarchical backbone of the correlation structure.

    Implementation uses NetworkX's minimum_spanning_tree(), which applies
    Kruskal's algorithm: O(E log E) where E = N(N-1)/2.

    Parameters
    ----------
    distance_matrix : pd.DataFrame
        N x N Mantegna distance matrix.

    Returns
    -------
    nx.Graph
        The MST as an undirected weighted graph. Edge attribute 'weight'
        stores the Mantegna distance. Edge attribute 'correlation' stores
        the original correlation value (useful for metrics in Stage 3).
    """
    tickers = distance_matrix.columns.tolist()
    n = len(tickers)

    # Build a complete weighted graph from the distance matrix
    G_complete = nx.Graph()
    G_complete.add_nodes_from(tickers)

    for i in range(n):
        for j in range(i + 1, n):
            dist = distance_matrix.iloc[i, j]
            # Skip NaN distances (can occur if a stock has constant returns
            # in this window, giving undefined correlation)
            if np.isfinite(dist):
                corr = 1.0 - (dist ** 2) / 2.0  # Reverse the Mantegna transform
                G_complete.add_edge(
                    tickers[i], tickers[j],
                    weight=dist,
                    correlation=corr,
                )

    # Extract MST
    mst = nx.minimum_spanning_tree(G_complete, weight="weight")

    return mst


def build_threshold_network(
    corr_matrix: pd.DataFrame,
    threshold: float,
) -> nx.Graph:
    """
    Construct a threshold network from a correlation matrix.

    Retains only edges where |rho_ij| > threshold. This produces a
    network whose density varies with market conditions: during crises,
    correlations increase uniformly, so more pairs exceed the threshold
    and the network becomes denser.

    Parameters
    ----------
    corr_matrix : pd.DataFrame
        N x N correlation matrix.
    threshold : float
        Absolute correlation threshold. Only pairs with |rho| > threshold
        are connected. Typical values: 0.3-0.7. Default in settings: 0.5.

    Returns
    -------
    nx.Graph
        Undirected weighted graph. Edge attribute 'weight' stores the
        absolute correlation. Edge attribute 'correlation' stores the
        signed correlation.
    """
    tickers = corr_matrix.columns.tolist()
    n = len(tickers)

    G = nx.Graph()
    G.add_nodes_from(tickers)

    for i in range(n):
        for j in range(i + 1, n):
            rho = corr_matrix.iloc[i, j]
            if np.isfinite(rho) and abs(rho) > threshold:
                G.add_edge(
                    tickers[i], tickers[j],
                    weight=abs(rho),
                    correlation=rho,
                )

    return G


# SECTION 3: ROLLING WINDOW MANAGEMENT

def define_rolling_windows(
    returns: pd.DataFrame,
    window_size: int,
    step_size: int,
) -> list[dict]:
    """
    Define the rolling windows for network construction.

    Each window is a contiguous block of `window_size` trading days.
    Windows advance by `step_size` days, producing overlapping snapshots
    of market structure that evolve smoothly over time.

    Parameters
    ----------
    returns : pd.DataFrame
        Full return matrix (from Stage 1). Index is DatetimeIndex.
    window_size : int
        Number of trading days per window.
    step_size : int
        Number of days to advance between consecutive windows.

    Returns
    -------
    list[dict]
        List of window specifications, each containing:
        - 'window_id': integer index
        - 'start_idx': integer start position in the returns DataFrame
        - 'end_idx': integer end position (exclusive)
        - 'start_date': Timestamp of the first day in the window
        - 'end_date': Timestamp of the last day in the window
        - 'center_date': Timestamp of the middle day (used as the
          time label for graph metrics in Stage 3)
    """
    n_days = len(returns)
    windows = []

    window_id = 0
    start_idx = 0

    while start_idx + window_size <= n_days:
        end_idx = start_idx + window_size
        start_date = returns.index[start_idx]
        end_date = returns.index[end_idx - 1]
        center_idx = start_idx + window_size // 2
        center_date = returns.index[center_idx]

        windows.append({
            "window_id": window_id,
            "start_idx": start_idx,
            "end_idx": end_idx,
            "start_date": start_date,
            "end_date": end_date,
            "center_date": center_date,
        })

        window_id += 1
        start_idx += step_size

    return windows


# SECTION 4: NETWORK SERIALISATION


def graph_to_edge_df(G: nx.Graph, window_id: int) -> pd.DataFrame:
    """
    Convert a NetworkX graph to a DataFrame of edges for storage.

    Parameters
    ----------
    G : nx.Graph
        The network (MST or threshold).
    window_id : int
        Window identifier for indexing.

    Returns
    -------
    pd.DataFrame
        Edge list with columns: [window_id, source, target, weight, correlation].
    """
    if G.number_of_edges() == 0:
        return pd.DataFrame(
            columns=["window_id", "source", "target", "weight", "correlation"]
        )

    edges = []
    for u, v, data in G.edges(data=True):
        edges.append({
            "window_id": window_id,
            "source": u,
            "target": v,
            "weight": data.get("weight", np.nan),
            "correlation": data.get("correlation", np.nan),
        })

    return pd.DataFrame(edges)


def save_correlation_summary(
    corr_matrix: pd.DataFrame,
    window_id: int,
) -> dict:
    """
    Extract summary statistics from a correlation matrix for compact storage.

    Rather than saving full N x N matrices (which would be ~50MB per market
    for ~1000 windows), we store summary statistics that capture the key
    structural information needed for anomaly detection.

    Parameters
    ----------
    corr_matrix : pd.DataFrame
        N x N correlation matrix.
    window_id : int
        Window identifier.

    Returns
    -------
    dict
        Summary statistics including mean correlation, std, eigenvalues, etc.
    """
    # Extract upper triangle (excluding diagonal)
    n = corr_matrix.shape[0]
    upper_tri_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    upper_tri_values = corr_matrix.values[upper_tri_mask]

    # Remove any NaN values
    valid_values = upper_tri_values[np.isfinite(upper_tri_values)]

    # Compute eigenvalues of the correlation matrix
    try:
        eigenvalues = np.linalg.eigvalsh(corr_matrix.values)
        eigenvalues = np.sort(eigenvalues)[::-1]  # Descending order
        largest_eigenvalue = eigenvalues[0]
        second_eigenvalue = eigenvalues[1] if len(eigenvalues) > 1 else np.nan
        # Eigenvalue entropy: H = -sum(p * log(p)) where p = lambda/sum(lambda)
        pos_eigenvalues = eigenvalues[eigenvalues > 0]
        if len(pos_eigenvalues) > 0:
            p = pos_eigenvalues / pos_eigenvalues.sum()
            eigenvalue_entropy = -np.sum(p * np.log(p))
        else:
            eigenvalue_entropy = np.nan
    except np.linalg.LinAlgError:
        largest_eigenvalue = np.nan
        second_eigenvalue = np.nan
        eigenvalue_entropy = np.nan
        eigenvalues = np.array([])

    summary = {
        "window_id": window_id,
        "mean_correlation": np.mean(valid_values) if len(valid_values) > 0 else np.nan,
        "std_correlation": np.std(valid_values) if len(valid_values) > 0 else np.nan,
        "median_correlation": np.median(valid_values) if len(valid_values) > 0 else np.nan,
        "min_correlation": np.min(valid_values) if len(valid_values) > 0 else np.nan,
        "max_correlation": np.max(valid_values) if len(valid_values) > 0 else np.nan,
        "pct_above_threshold": (
            np.mean(np.abs(valid_values) > CORRELATION_THRESHOLD) * 100
            if len(valid_values) > 0 else np.nan
        ),
        "largest_eigenvalue": largest_eigenvalue,
        "second_eigenvalue": second_eigenvalue,
        "eigenvalue_ratio": (
            largest_eigenvalue / second_eigenvalue
            if np.isfinite(second_eigenvalue) and second_eigenvalue > 0
            else np.nan
        ),
        "eigenvalue_entropy": eigenvalue_entropy,
        "n_assets": n,
        "n_valid_pairs": len(valid_values),
    }

    return summary



# SECTION 5: MAIN PIPELINE — SINGLE MARKET


def construct_networks_for_market(
    returns: pd.DataFrame,
    window_size: int,
    step_size: int,
    threshold: float,
    market_name: str,
    output_dir: Path,
    correlation_method: str = "pearson",
) -> pd.DataFrame:
    """
    Run the full network construction pipeline for a single market.

    For each rolling window, this function:
        1. Extracts the return sub-matrix for that window
        2. Drops assets with any NaN in the window (ensures valid correlations)
        3. Computes the Pearson correlation matrix
        4. Converts to Mantegna distance
        5. Builds the MST
        6. Builds the threshold network
        7. Stores edge lists and correlation summaries

    Parameters
    ----------
    returns : pd.DataFrame
        Full log return matrix from Stage 1.
    window_size : int
        Rolling window size in trading days.
    step_size : int
        Step size in trading days.
    threshold : float
        Absolute correlation threshold for the threshold network.
    market_name : str
        Label for logging (e.g., 'S&P 500', 'Crypto').
    output_dir : Path
        Directory to save outputs for this market.
    correlation_method : str
        'pearson' or 'spearman'. Default: 'pearson'.

    Returns
    -------
    pd.DataFrame
        Construction log with one row per window, containing dates,
        asset counts, edge counts, and timing information.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define rolling windows
    windows = define_rolling_windows(returns, window_size, step_size)
    n_windows = len(windows)

    logger.info(
        f"Constructing networks for {market_name}: "
        f"{n_windows} windows (W={window_size}, step={step_size})"
    )

    # Accumulators for batch saving
    all_mst_edges = []
    all_threshold_edges = []
    all_corr_summaries = []
    construction_log = []

    for w in tqdm(windows, desc=f"{market_name} networks", unit="window"):
        window_start = time.time()
        wid = w["window_id"]

        # Extract return sub-matrix for this window
        window_returns = returns.iloc[w["start_idx"]:w["end_idx"]].copy()

        # Drop assets with ANY NaN in this window to ensure a valid
        # correlation matrix. This is conservative but guarantees
        # positive-definite correlation matrices.
        window_returns = window_returns.dropna(axis=1, how="any")
        n_assets = window_returns.shape[1]

        # Skip windows with too few assets (< 10) — shouldn't happen
        # with our cleaned data, but defensive programming.
        if n_assets < 10:
            logger.warning(
                f"Window {wid}: only {n_assets} assets after NaN removal. "
                f"Skipping."
            )
            continue

        # Step 1: Correlation matrix
        corr_matrix = compute_correlation_matrix(
            window_returns, method=correlation_method
        )

        # Step 2: Distance matrix
        dist_matrix = correlation_to_distance(corr_matrix)

        # Step 3: Build MST
        mst = build_mst(dist_matrix)
        mst_edges = graph_to_edge_df(mst, wid)
        all_mst_edges.append(mst_edges)

        # Step 4: Build threshold network
        thresh_net = build_threshold_network(corr_matrix, threshold)
        thresh_edges = graph_to_edge_df(thresh_net, wid)
        all_threshold_edges.append(thresh_edges)

        # Step 5: Correlation summary (includes spectral properties)
        corr_summary = save_correlation_summary(corr_matrix, wid)
        corr_summary["start_date"] = w["start_date"]
        corr_summary["end_date"] = w["end_date"]
        corr_summary["center_date"] = w["center_date"]
        all_corr_summaries.append(corr_summary)

        # Step 6: Log construction details
        window_elapsed = time.time() - window_start
        construction_log.append({
            "window_id": wid,
            "start_date": w["start_date"],
            "end_date": w["end_date"],
            "center_date": w["center_date"],
            "n_assets": n_assets,
            "mst_n_edges": mst.number_of_edges(),
            "mst_n_nodes": mst.number_of_nodes(),
            "threshold_n_edges": thresh_net.number_of_edges(),
            "threshold_n_nodes": thresh_net.number_of_nodes(),
            "threshold_density": nx.density(thresh_net) if thresh_net.number_of_nodes() > 1 else 0.0,
            "mean_correlation": corr_summary["mean_correlation"],
            "largest_eigenvalue": corr_summary["largest_eigenvalue"],
            "computation_time_s": round(window_elapsed, 4),
        })

    # ── Save all outputs ──
    logger.info(f"Saving {market_name} network data...")

    # MST edge lists
    mst_df = pd.concat(all_mst_edges, ignore_index=True)
    mst_df.to_parquet(output_dir / "mst_edges.parquet", index=False)
    logger.info(
        f"  MST edges: {len(mst_df)} total across {n_windows} windows "
        f"({output_dir / 'mst_edges.parquet'})"
    )

    # Threshold network edge lists
    thresh_df = pd.concat(all_threshold_edges, ignore_index=True)
    thresh_df.to_parquet(output_dir / "threshold_edges.parquet", index=False)
    logger.info(
        f"  Threshold edges: {len(thresh_df)} total across {n_windows} windows "
        f"({output_dir / 'threshold_edges.parquet'})"
    )

    # Correlation summaries (includes eigenvalues, mean correlation, etc.)
    corr_summary_df = pd.DataFrame(all_corr_summaries)
    corr_summary_df.to_parquet(output_dir / "correlation_summaries.parquet", index=False)
    logger.info(
        f"  Correlation summaries: {len(corr_summary_df)} windows "
        f"({output_dir / 'correlation_summaries.parquet'})"
    )

    # Construction log
    log_df = pd.DataFrame(construction_log)
    log_df.to_csv(output_dir / "construction_log.csv", index=False)
    logger.info(
        f"  Construction log: {output_dir / 'construction_log.csv'}"
    )

    # Print summary statistics
    if len(log_df) > 0:
        logger.info(f"\n{market_name} Network Construction Summary:")
        logger.info(f"  Windows constructed: {len(log_df)}")
        logger.info(f"  Date range: {log_df['start_date'].iloc[0]} to {log_df['end_date'].iloc[-1]}")
        logger.info(f"  Assets per window: {log_df['n_assets'].min()}-{log_df['n_assets'].max()}")
        logger.info(f"  MST edges per window: {log_df['mst_n_edges'].min()}-{log_df['mst_n_edges'].max()}")
        logger.info(f"  Threshold edges per window: {log_df['threshold_n_edges'].min()}-{log_df['threshold_n_edges'].max()}")
        logger.info(f"  Mean correlation range: {log_df['mean_correlation'].min():.3f} to {log_df['mean_correlation'].max():.3f}")
        logger.info(f"  Largest eigenvalue range: {log_df['largest_eigenvalue'].min():.2f} to {log_df['largest_eigenvalue'].max():.2f}")
        logger.info(f"  Total computation time: {log_df['computation_time_s'].sum():.1f}s")
        logger.info(f"  Mean time per window: {log_df['computation_time_s'].mean():.3f}s")

    return log_df



# SECTION 6: MAIN ENTRY POINT


def main():
    """
    Main entry point for Stage 2: Network Construction.

    Loads Stage 1 outputs, constructs rolling-window networks for both
    S&P 500 and cryptocurrency markets, and saves all results.
    """
    parser = argparse.ArgumentParser(
        description="Stage 2: Network Construction"
    )
    parser.add_argument("--sp500", action="store_true", help="S&P 500 only")
    parser.add_argument("--crypto", action="store_true", help="Crypto only")
    args = parser.parse_args()

    run_both = not args.sp500 and not args.crypto

    start_time = time.time()
    logger.info("=" * 70)
    logger.info("STAGE 2: NETWORK CONSTRUCTION")
    logger.info("=" * 70)

    np.random.seed(RANDOM_SEED)

    sp500_log = None
    crypto_log = None

    # S&P 500
    if args.sp500 or run_both:
        logger.info("Loading S&P 500 returns from Stage 1...")
        sp500_returns = pd.read_parquet(PROCESSED_DIR / "sp500_returns.parquet")
        logger.info(f"  Shape: {sp500_returns.shape}")

        sp500_log = construct_networks_for_market(
            returns=sp500_returns,
            window_size=SP500_WINDOW_SIZE,
            step_size=WINDOW_STEP,
            threshold=CORRELATION_THRESHOLD,
            market_name="S&P 500",
            output_dir=NETWORKS_DIR / "sp500",
        )

    # Cryptocurrency
    if args.crypto or run_both:
        logger.info("Loading cryptocurrency returns from Stage 1...")
        crypto_returns = pd.read_parquet(PROCESSED_DIR / "crypto_returns.parquet")
        logger.info(f"  Shape: {crypto_returns.shape}")

        crypto_log = construct_networks_for_market(
            returns=crypto_returns,
            window_size=CRYPTO_WINDOW_SIZE,
            step_size=WINDOW_STEP,
            threshold=CORRELATION_THRESHOLD,
            market_name="Crypto",
            output_dir=NETWORKS_DIR / "crypto",
        )

    elapsed = time.time() - start_time
    logger.info("=" * 70)
    logger.info(f"STAGE 2 COMPLETE in {elapsed:.1f} seconds ({elapsed / 60:.1f} minutes)")
    logger.info("=" * 70)

    # Print summary
    print("\n" + "=" * 70)
    print("STAGE 2 OUTPUT SUMMARY")
    print("=" * 70)

    output_files = [
        ("S&P 500 MST edges", NETWORKS_DIR / "sp500" / "mst_edges.parquet"),
        ("S&P 500 threshold edges", NETWORKS_DIR / "sp500" / "threshold_edges.parquet"),
        ("S&P 500 correlation summaries", NETWORKS_DIR / "sp500" / "correlation_summaries.parquet"),
        ("S&P 500 construction log", NETWORKS_DIR / "sp500" / "construction_log.csv"),
        ("Crypto MST edges", NETWORKS_DIR / "crypto" / "mst_edges.parquet"),
        ("Crypto threshold edges", NETWORKS_DIR / "crypto" / "threshold_edges.parquet"),
        ("Crypto correlation summaries", NETWORKS_DIR / "crypto" / "correlation_summaries.parquet"),
        ("Crypto construction log", NETWORKS_DIR / "crypto" / "construction_log.csv"),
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

    if sp500_log is not None and len(sp500_log) > 0:
        print(f"\nS&P 500: {len(sp500_log)} windows constructed")
        print(f"  Date range: {sp500_log['center_date'].iloc[0].date()} to {sp500_log['center_date'].iloc[-1].date()}")
        print(f"  Mean correlation range: {sp500_log['mean_correlation'].min():.3f} to {sp500_log['mean_correlation'].max():.3f}")

    if crypto_log is not None and len(crypto_log) > 0:
        print(f"\nCrypto: {len(crypto_log)} windows constructed")
        print(f"  Date range: {crypto_log['center_date'].iloc[0].date()} to {crypto_log['center_date'].iloc[-1].date()}")
        print(f"  Mean correlation range: {crypto_log['mean_correlation'].min():.3f} to {crypto_log['mean_correlation'].max():.3f}")

    print(f"\nTotal runtime: {elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
