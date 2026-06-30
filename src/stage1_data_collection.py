"""
src/stage1_data_collection.py
==============================
Stage 1: Data Collection and Preprocessing

This script handles the complete data acquisition and cleaning pipeline for
both the S&P 500 equity market and the cryptocurrency market.

Pipeline:
    1. Scrape current S&P 500 constituents (with GICS sector mapping)
    2. Download S&P 500 adjusted close prices via yfinance
    3. Download cryptocurrency prices via yfinance
    4. Compute log returns for both markets
    5. Apply quality filters (missing data thresholds, minimum history)
    6. Select the top-N most data-complete S&P 500 stocks
    7. Save processed datasets and generate a data quality report

Design Decisions (referenced in methodology chapter):
    - Log returns r_t = ln(P_t / P_{t-1}) are used rather than simple returns
      because they are additive over time and closer to normally distributed,
      which is a standard assumption in the correlation estimation literature
      (Mantegna, 1999; Onnela et al., 2003).
    - Adjusted close prices account for stock splits and dividends.
    - Forward-filling of gaps <= 5 days handles weekends/holidays in crypto
      and occasional missing data in equities without introducing artificial
      price changes.
    - Stocks with > 10% missing data are dropped to ensure reliable
      correlation estimates (a conservative threshold consistent with
      standard practice in financial network analysis).

Usage:
    python -m src.stage1_data_collection          # Run full pipeline
    python -m src.stage1_data_collection --sp500  # S&P 500 only
    python -m src.stage1_data_collection --crypto # Crypto only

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
import requests as http_requests
import yfinance as yf
from bs4 import BeautifulSoup
from tqdm import tqdm

# Add project root to path for config imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    RAW_DIR, PROCESSED_DIR, REPORTS_DIR,
    SP500_START, SP500_END, SP500_WIKI_URL,
    SP500_MAX_MISSING_PCT, SP500_MIN_HISTORY_DAYS, SP500_STOCK_SUBSET,
    CRYPTO_START, CRYPTO_END, CRYPTO_TICKERS,
    CRYPTO_MAX_MISSING_PCT, CRYPTO_MIN_HISTORY_DAYS,
    RANDOM_SEED,
)


# Logging Configuration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(REPORTS_DIR / "stage1_log.txt", mode="w"),
    ],
)
logger = logging.getLogger(__name__)



# SECTION 1: S&P 500 CONSTITUENT SCRAPING


def scrape_sp500_tickers() -> pd.DataFrame:
    """
    Scrape the current S&P 500 constituent list from Wikipedia.

    Returns a DataFrame with columns: ['Symbol', 'Security', 'GICS Sector',
    'GICS Sub-Industry'].

    Uses the requests library with a browser-like User-Agent header and
    BeautifulSoup for HTML parsing to avoid HTTP 403 errors from
    Wikipedia's bot-blocking policy and parsing issues with pd.read_html.

    """
    logger.info("Scraping S&P 500 constituents from Wikipedia...")

    try:
        # Use requests with a proper User-Agent to avoid Wikipedia's 403 block.
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }
        response = http_requests.get(SP500_WIKI_URL, headers=headers, timeout=30)
        response.raise_for_status()

        # Parse with BeautifulSoup — more reliable than pd.read_html for
        # Wikipedia's complex HTML structure.
        soup = BeautifulSoup(response.text, "lxml")
        table = soup.find("table", {"id": "constituents"})

        if table is None:
            raise ValueError(
                "Could not find the constituents table on the Wikipedia page."
            )

        rows = []
        for tr in table.find_all("tr")[1:]:  # Skip header row
            cells = [td.get_text(strip=True) for td in tr.find_all("td")]
            if len(cells) >= 4:
                rows.append({
                    "Symbol": cells[0].replace(".", "-"),
                    "Security": cells[1],
                    "GICS Sector": cells[2],
                    "GICS Sub-Industry": cells[3],
                })

        sp500_table = pd.DataFrame(rows)
        sp500_table["Symbol"] = sp500_table["Symbol"].str.strip()

        logger.info(
            f"Successfully scraped {len(sp500_table)} S&P 500 constituents."
        )

        # Cache the ticker list so future runs don't depend on Wikipedia
        sp500_table.to_csv(RAW_DIR / "sp500_tickers_cache.csv", index=False)
        logger.info("Cached ticker list to data/raw/sp500_tickers_cache.csv")

        return sp500_table

    except Exception as e:
        logger.error(f"Failed to scrape Wikipedia: {e}")
        logger.info("Falling back to cached ticker list if available...")

        cached_path = RAW_DIR / "sp500_tickers_cache.csv"
        if cached_path.exists():
            logger.info("Loading cached ticker list.")
            return pd.read_csv(cached_path)
        else:
            raise RuntimeError(
                "Cannot retrieve S&P 500 tickers. Check internet connection "
                "or provide a cached list at data/raw/sp500_tickers_cache.csv"
            )



# SECTION 2: PRICE DATA DOWNLOAD


def download_price_data(
    tickers: list[str],
    start: str,
    end: str,
    market_name: str = "market",
    max_retries: int = 3,
) -> pd.DataFrame:
    """
    Download adjusted close prices for a list of tickers via yfinance.

    Uses yfinance's bulk download mode for efficiency. Implements retry
    logic to handle transient network failures.

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols (e.g., ['AAPL', 'MSFT'] or ['BTC-USD', 'ETH-USD']).
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str
        End date in 'YYYY-MM-DD' format.
    market_name : str
        Label for logging purposes.
    max_retries : int
        Number of retry attempts for failed downloads.

    Returns
    -------
    pd.DataFrame
        DataFrame with DatetimeIndex and one column per ticker containing
        adjusted close prices. Columns with no data are dropped.
    """
    logger.info(
        f"Downloading {market_name} price data for {len(tickers)} tickers "
        f"({start} to {end})..."
    )

    for attempt in range(1, max_retries + 1):
        try:
            # yfinance bulk download — auto_adjust=True gives adjusted prices
            raw = yf.download(
                tickers=tickers,
                start=start,
                end=end,
                auto_adjust=True,
                threads=True,
                progress=True,
            )

            # yfinance returns MultiIndex columns when downloading multiple
            # tickers: (Price_Type, Ticker). We want only 'Close'.
            if isinstance(raw.columns, pd.MultiIndex):
                prices = raw["Close"].copy()
            else:
                # Single ticker case
                prices = raw[["Close"]].copy()
                prices.columns = tickers[:1]

            # Drop tickers that returned no data at all
            initial_count = prices.shape[1]
            prices = prices.dropna(axis=1, how="all")
            dropped = initial_count - prices.shape[1]

            if dropped > 0:
                logger.warning(
                    f"Dropped {dropped} tickers with no data available."
                )

            logger.info(
                f"Successfully downloaded {prices.shape[1]} tickers, "
                f"{prices.shape[0]} trading days."
            )
            return prices

        except Exception as e:
            logger.warning(
                f"Download attempt {attempt}/{max_retries} failed: {e}"
            )
            if attempt < max_retries:
                wait_time = 10 * attempt
                logger.info(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                raise RuntimeError(
                    f"Failed to download {market_name} data after "
                    f"{max_retries} attempts."
                )



# SECTION 3: DATA CLEANING AND PREPROCESSING


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute log returns from price data.

    Log returns are defined as r_t = ln(P_t / P_{t-1}).

    Advantages over simple returns (justified in methodology):
        1. Time-additivity: r(t, t+k) = sum of individual period returns
        2. Closer to normal distribution for daily data
        3. Standard in the financial network literature (Mantegna, 1999)

    The first row is NaN by construction and is dropped.
    """
    log_returns = np.log(prices / prices.shift(1))
    log_returns = log_returns.iloc[1:]  # Drop first NaN row
    return log_returns


def clean_price_data(
    prices: pd.DataFrame,
    max_missing_pct: float,
    min_history_days: int,
    market_name: str = "market",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clean price data by handling missing values and filtering low-quality stocks.

    Cleaning steps:
        1. Forward-fill gaps of <= 5 consecutive days (handles holidays,
           brief trading halts). Beyond 5 days suggests a genuine data issue.
        2. Calculate per-ticker missing data percentage AFTER forward-fill.
        3. Drop tickers exceeding the maximum missing data threshold.
        4. Drop tickers with insufficient history (fewer than min_history_days).
        5. Drop any remaining rows where ALL tickers are NaN.

    Parameters
    ----------
    prices : pd.DataFrame
        Raw price data.
    max_missing_pct : float
        Maximum allowable percentage of missing data per ticker.
    min_history_days : int
        Minimum number of non-null data points required.
    market_name : str
        Label for logging.

    Returns
    -------
    clean_prices : pd.DataFrame
        Cleaned price data.
    quality_report : pd.DataFrame
        Per-ticker quality statistics (for the data quality report).
    """
    logger.info(f"Cleaning {market_name} price data ({prices.shape[1]} tickers)...")

    total_days = len(prices)

    # Step 1: Forward-fill small gaps (<= 5 days)
    prices_filled = prices.ffill(limit=5)

    # Step 2: Compute per-ticker quality statistics
    quality_stats = []
    for ticker in prices_filled.columns:
        col = prices_filled[ticker]
        non_null = col.notna().sum()
        missing = col.isna().sum()
        missing_pct = (missing / total_days) * 100
        first_valid = col.first_valid_index()
        last_valid = col.last_valid_index()
        history_days = non_null

        quality_stats.append({
            "ticker": ticker,
            "total_days": total_days,
            "non_null_days": non_null,
            "missing_days": missing,
            "missing_pct": round(missing_pct, 2),
            "first_valid_date": first_valid,
            "last_valid_date": last_valid,
            "history_days": history_days,
            "passes_missing_filter": missing_pct <= max_missing_pct,
            "passes_history_filter": history_days >= min_history_days,
        })

    quality_report = pd.DataFrame(quality_stats)

    # Step 3: Filter by missing data threshold
    good_missing = quality_report[quality_report["passes_missing_filter"]]["ticker"]
    n_dropped_missing = prices_filled.shape[1] - len(good_missing)
    if n_dropped_missing > 0:
        logger.info(
            f"Dropped {n_dropped_missing} tickers exceeding "
            f"{max_missing_pct}% missing data threshold."
        )

    # Step 4: Filter by minimum history
    good_history = quality_report[quality_report["passes_history_filter"]]["ticker"]
    n_dropped_history = len(good_missing) - len(set(good_missing) & set(good_history))

    # Combine filters
    passing_tickers = sorted(set(good_missing) & set(good_history))

    if n_dropped_history > 0:
        logger.info(
            f"Dropped {n_dropped_history} tickers with fewer than "
            f"{min_history_days} days of history."
        )

    clean_prices = prices_filled[passing_tickers].copy()

    # Step 5: Drop any remaining rows where ALL tickers are NaN
    clean_prices = clean_prices.dropna(how="all")

    # Mark which tickers passed in the quality report
    quality_report["retained"] = quality_report["ticker"].isin(passing_tickers)

    logger.info(
        f"Retained {len(passing_tickers)}/{prices.shape[1]} tickers after cleaning."
    )

    return clean_prices, quality_report


def select_top_stocks(
    prices: pd.DataFrame,
    quality_report: pd.DataFrame,
    n_stocks: int,
    sector_info: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Select the top-N most data-complete S&P 500 stocks for network analysis.

    Selection criteria (in order of priority):
        1. Data completeness (lowest missing_pct)
        2. Sector diversity (ensure all 11 GICS sectors represented)

    This subset is used for the primary analysis. The full dataset is
    preserved for robustness testing (Stage 6) where we vary N.
    """
    logger.info(f"Selecting top {n_stocks} stocks for primary analysis...")

    # Merge quality report with sector information
    retained = quality_report[quality_report["retained"]].copy()
    retained = retained.merge(
        sector_info[["Symbol", "GICS Sector"]].rename(
            columns={"Symbol": "ticker", "GICS Sector": "sector"}
        ),
        on="ticker",
        how="left",
    )

    # Sort by data completeness (lowest missing percentage first)
    retained = retained.sort_values("missing_pct", ascending=True)

    # Ensure sector diversity: guarantee at least 2 stocks per sector
    # if possible, then fill remaining slots by data quality
    selected_tickers = []

    # First pass: pick the best 2 stocks from each sector
    for sector in retained["sector"].dropna().unique():
        sector_stocks = retained[retained["sector"] == sector]["ticker"].tolist()
        take = min(2, len(sector_stocks))
        selected_tickers.extend(sector_stocks[:take])

    # Second pass: fill remaining slots by overall data quality
    remaining_slots = n_stocks - len(selected_tickers)
    if remaining_slots > 0:
        candidates = retained[~retained["ticker"].isin(selected_tickers)]
        additional = candidates["ticker"].tolist()[:remaining_slots]
        selected_tickers.extend(additional)

    # Trim to exact n_stocks if we overshot
    selected_tickers = selected_tickers[:n_stocks]

    # Build selection report
    selection_report = retained[retained["ticker"].isin(selected_tickers)].copy()
    selection_report["selected"] = True

    # Sector distribution summary
    sector_counts = selection_report["sector"].value_counts()
    logger.info(
        f"Selected {len(selected_tickers)} stocks across "
        f"{len(sector_counts)} sectors:"
    )
    for sector, count in sector_counts.items():
        logger.info(f"  {sector}: {count} stocks")

    selected_prices = prices[selected_tickers].copy()

    return selected_prices, selection_report



# SECTION 4: DATA QUALITY REPORT GENERATION


def generate_quality_report(
    sp500_quality: pd.DataFrame | None,
    sp500_returns: pd.DataFrame | None,
    sp500_selection: pd.DataFrame | None,
    crypto_quality: pd.DataFrame | None,
    crypto_returns: pd.DataFrame | None,
) -> str:
    """
    Generate a comprehensive data quality report as an HTML file.

    This report documents the data collection process
    """
    logger.info("Generating data quality report...")

    html_parts = [
        "<!DOCTYPE html>",
        "<html><head>",
        "<title>Stage 1: Data Quality Report</title>",
        "<style>",
        "  body { font-family: 'Segoe UI', Arial, sans-serif; margin: 40px; "
        "         line-height: 1.6; color: #333; max-width: 1200px; }",
        "  h1 { color: #1a5276; border-bottom: 3px solid #1a5276; padding-bottom: 10px; }",
        "  h2 { color: #2c3e50; margin-top: 30px; }",
        "  h3 { color: #34495e; }",
        "  table { border-collapse: collapse; width: 100%; margin: 15px 0; font-size: 14px; }",
        "  th, td { padding: 8px 12px; text-align: left; border: 1px solid #ddd; }",
        "  th { background-color: #1a5276; color: white; }",
        "  tr:nth-child(even) { background-color: #f8f9fa; }",
        "  .metric { font-weight: bold; color: #1a5276; }",
        "  .warning { color: #e74c3c; }",
        "  .success { color: #27ae60; }",
        "  .summary-box { background: #eaf2f8; padding: 15px; border-radius: 5px; ",
        "                  margin: 15px 0; border-left: 4px solid #1a5276; }",
        "  .timestamp { color: #7f8c8d; font-size: 12px; }",
        "</style>",
        "</head><body>",
        f"<h1>Data Quality Report &mdash; Stage 1</h1>",
        f"<p class='timestamp'>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>",
    ]

    # S&P 500 Section
    if sp500_quality is not None and sp500_returns is not None:
        n_total = len(sp500_quality)
        n_retained = sp500_quality["retained"].sum()
        n_dropped = n_total - n_retained

        html_parts.append("<h2>S&amp;P 500 Equity Market</h2>")
        html_parts.append("<div class='summary-box'>")
        html_parts.append(f"<p><span class='metric'>Period:</span> {SP500_START} to {SP500_END}</p>")
        html_parts.append(f"<p><span class='metric'>Tickers scraped:</span> {n_total}</p>")
        html_parts.append(f"<p><span class='metric'>Tickers retained:</span> "
                         f"<span class='success'>{n_retained}</span></p>")
        html_parts.append(f"<p><span class='metric'>Tickers dropped:</span> "
                         f"<span class='warning'>{n_dropped}</span></p>")
        html_parts.append(f"<p><span class='metric'>Trading days:</span> {len(sp500_returns)}</p>")
        html_parts.append(f"<p><span class='metric'>Return matrix shape:</span> "
                         f"{sp500_returns.shape[0]} x {sp500_returns.shape[1]}</p>")

        if sp500_selection is not None:
            n_selected = len(sp500_selection)
            n_sectors = sp500_selection["sector"].nunique()
            html_parts.append(
                f"<p><span class='metric'>Stocks selected for primary analysis:</span> "
                f"{n_selected} across {n_sectors} GICS sectors</p>"
            )

        html_parts.append("</div>")

        # Sector distribution of selected stocks
        if sp500_selection is not None:
            html_parts.append("<h3>Sector Distribution (Selected Stocks)</h3>")
            sector_dist = sp500_selection["sector"].value_counts().reset_index()
            sector_dist.columns = ["GICS Sector", "Count"]
            html_parts.append("<table>")
            html_parts.append("<tr><th>GICS Sector</th><th>Count</th></tr>")
            for _, row in sector_dist.iterrows():
                html_parts.append(
                    f"<tr><td>{row['GICS Sector']}</td><td>{row['Count']}</td></tr>"
                )
            html_parts.append("</table>")

        # Return statistics
        html_parts.append("<h3>Log Return Summary Statistics</h3>")
        desc = sp500_returns.describe().T
        html_parts.append("<table>")
        html_parts.append(
            "<tr><th>Statistic</th><th>Mean</th><th>Std</th>"
            "<th>Min</th><th>Max</th></tr>"
        )
        for stat in ["mean", "std", "min", "max"]:
            row_data = desc[stat]
            html_parts.append(
                f"<tr><td>{stat} of log returns</td>"
                f"<td>{row_data.mean():.6f}</td>"
                f"<td>{row_data.std():.6f}</td>"
                f"<td>{row_data.min():.6f}</td>"
                f"<td>{row_data.max():.6f}</td></tr>"
            )
        html_parts.append("</table>")

        # Dropped tickers
        dropped_df = sp500_quality[~sp500_quality["retained"]].sort_values(
            "missing_pct", ascending=False
        )
        if len(dropped_df) > 0:
            html_parts.append(f"<h3>Dropped Tickers ({len(dropped_df)})</h3>")
            html_parts.append("<table>")
            html_parts.append(
                "<tr><th>Ticker</th><th>Missing %</th>"
                "<th>History Days</th><th>Reason</th></tr>"
            )
            for _, row in dropped_df.head(20).iterrows():
                reason_parts = []
                if not row["passes_missing_filter"]:
                    reason_parts.append(f"Missing > {SP500_MAX_MISSING_PCT}%")
                if not row["passes_history_filter"]:
                    reason_parts.append(f"History < {SP500_MIN_HISTORY_DAYS} days")
                reason = "; ".join(reason_parts)
                html_parts.append(
                    f"<tr><td>{row['ticker']}</td>"
                    f"<td class='warning'>{row['missing_pct']}%</td>"
                    f"<td>{row['history_days']}</td>"
                    f"<td>{reason}</td></tr>"
                )
            if len(dropped_df) > 20:
                html_parts.append(
                    f"<tr><td colspan='4'>... and {len(dropped_df) - 20} more</td></tr>"
                )
            html_parts.append("</table>")

    # Cryptocurrency Section
    if crypto_quality is not None and crypto_returns is not None:
        n_total_c = len(crypto_quality)
        n_retained_c = crypto_quality["retained"].sum()
        n_dropped_c = n_total_c - n_retained_c

        html_parts.append("<h2>Cryptocurrency Market</h2>")
        html_parts.append("<div class='summary-box'>")
        html_parts.append(f"<p><span class='metric'>Period:</span> {CRYPTO_START} to {CRYPTO_END}</p>")
        html_parts.append(f"<p><span class='metric'>Tickers attempted:</span> {n_total_c}</p>")
        html_parts.append(f"<p><span class='metric'>Tickers retained:</span> "
                         f"<span class='success'>{n_retained_c}</span></p>")
        html_parts.append(f"<p><span class='metric'>Tickers dropped:</span> "
                         f"<span class='warning'>{n_dropped_c}</span></p>")
        html_parts.append(f"<p><span class='metric'>Trading days:</span> {len(crypto_returns)}</p>")
        html_parts.append(f"<p><span class='metric'>Return matrix shape:</span> "
                         f"{crypto_returns.shape[0]} x {crypto_returns.shape[1]}</p>")
        html_parts.append("</div>")

        # Retained crypto tickers
        retained_crypto = crypto_quality[crypto_quality["retained"]].sort_values("missing_pct")
        html_parts.append("<h3>Retained Cryptocurrencies</h3>")
        html_parts.append("<table>")
        html_parts.append(
            "<tr><th>Ticker</th><th>Missing %</th>"
            "<th>History Days</th><th>First Date</th></tr>"
        )
        for _, row in retained_crypto.iterrows():
            html_parts.append(
                f"<tr><td>{row['ticker']}</td>"
                f"<td>{row['missing_pct']}%</td>"
                f"<td>{row['history_days']}</td>"
                f"<td>{row['first_valid_date']}</td></tr>"
            )
        html_parts.append("</table>")

        # Return statistics
        html_parts.append("<h3>Log Return Summary Statistics</h3>")
        desc_c = crypto_returns.describe().T
        html_parts.append("<table>")
        html_parts.append(
            "<tr><th>Statistic</th><th>Mean</th><th>Std</th>"
            "<th>Min</th><th>Max</th></tr>"
        )
        for stat in ["mean", "std", "min", "max"]:
            row_data = desc_c[stat]
            html_parts.append(
                f"<tr><td>{stat} of log returns</td>"
                f"<td>{row_data.mean():.6f}</td>"
                f"<td>{row_data.std():.6f}</td>"
                f"<td>{row_data.min():.6f}</td>"
                f"<td>{row_data.max():.6f}</td></tr>"
            )
        html_parts.append("</table>")

    # Survivorship Bias Note
    html_parts.append("<h2>Methodological Notes</h2>")
    html_parts.append("<div class='summary-box'>")
    html_parts.append(
        "<p><strong>Survivorship Bias:</strong> The S&amp;P 500 constituent list reflects "
        "the current composition as of the download date. Companies removed from the "
        "index (e.g., due to bankruptcy, acquisition, or declining market cap) are not "
        "included. This creates a potential upward bias in correlation estimates during "
        "historical crisis periods, as the most severely affected companies may be absent. "
        "This limitation is acknowledged and discussed in Section 6.4 of the dissertation. "
        "Robustness analysis (Stage 6) tests sensitivity to stock selection.</p>"
    )
    html_parts.append(
        "<p><strong>Crypto Data:</strong> Cryptocurrency markets trade 24/7 including "
        "weekends. The yfinance daily data uses UTC closing prices. Some tokens have "
        "limited history (post-2020 launch), which is handled by the minimum history "
        "filter. The crypto network will therefore contain fewer assets than the equity "
        "network, which is appropriate given the smaller market size.</p>"
    )
    html_parts.append("</div>")

    html_parts.extend(["</body>", "</html>"])

    report_html = "\n".join(html_parts)
    report_path = REPORTS_DIR / "data_quality_report.html"
    report_path.write_text(report_html, encoding="utf-8")
    logger.info(f"Data quality report saved to {report_path}")

    return str(report_path)



# SECTION 5: MAIN PIPELINE ORCHESTRATION


def run_sp500_pipeline() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Execute the complete S&P 500 data collection pipeline."""
    logger.info("=" * 70)
    logger.info("STARTING S&P 500 PIPELINE")
    logger.info("=" * 70)

    # Step 1: Scrape tickers
    sp500_table = scrape_sp500_tickers()
    tickers = sp500_table["Symbol"].tolist()

    # Step 2: Download prices
    prices = download_price_data(
        tickers=tickers,
        start=SP500_START,
        end=SP500_END,
        market_name="S&P 500",
    )
    prices.to_parquet(RAW_DIR / "sp500_prices_raw.parquet")
    logger.info(f"Raw prices saved: {prices.shape}")

    # Step 3: Clean prices
    clean_prices, quality_report = clean_price_data(
        prices=prices,
        max_missing_pct=SP500_MAX_MISSING_PCT,
        min_history_days=SP500_MIN_HISTORY_DAYS,
        market_name="S&P 500",
    )
    quality_report.to_csv(PROCESSED_DIR / "sp500_quality_report.csv", index=False)

    # Step 4: Select top stocks for primary analysis
    selected_prices, selection_report = select_top_stocks(
        prices=clean_prices,
        quality_report=quality_report,
        n_stocks=SP500_STOCK_SUBSET,
        sector_info=sp500_table,
    )
    selection_report.to_csv(PROCESSED_DIR / "sp500_selection_report.csv", index=False)

    # Step 5: Compute log returns
    returns_full = compute_log_returns(clean_prices)
    returns_selected = compute_log_returns(selected_prices)

    # Step 6: Drop any remaining NaN columns
    returns_full = returns_full.dropna(axis=1, how="all")
    returns_selected = returns_selected.dropna(axis=1, how="all")

    # Step 7: Create sector mapping for selected stocks
    sector_mapping = sp500_table[["Symbol", "GICS Sector", "GICS Sub-Industry"]].rename(
        columns={"Symbol": "ticker", "GICS Sector": "sector",
                 "GICS Sub-Industry": "sub_industry"}
    )
    sector_mapping = sector_mapping[
        sector_mapping["ticker"].isin(returns_selected.columns)
    ]

    # Step 8: Save processed data
    returns_full.to_parquet(PROCESSED_DIR / "sp500_returns_full.parquet")
    returns_selected.to_parquet(PROCESSED_DIR / "sp500_returns.parquet")
    sector_mapping.to_csv(PROCESSED_DIR / "sp500_sectors.csv", index=False)

    logger.info(f"S&P 500 returns (full): {returns_full.shape}")
    logger.info(f"S&P 500 returns (selected): {returns_selected.shape}")
    logger.info(f"S&P 500 sectors: {len(sector_mapping)} stocks mapped")
    logger.info("S&P 500 pipeline complete.")

    return returns_full, returns_selected, quality_report, selection_report


def run_crypto_pipeline() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the complete cryptocurrency data collection pipeline."""
    logger.info("=" * 70)
    logger.info("STARTING CRYPTOCURRENCY PIPELINE")
    logger.info("=" * 70)

    # Step 1: Download prices
    prices = download_price_data(
        tickers=CRYPTO_TICKERS,
        start=CRYPTO_START,
        end=CRYPTO_END,
        market_name="Cryptocurrency",
    )
    prices.to_parquet(RAW_DIR / "crypto_prices_raw.parquet")
    logger.info(f"Raw crypto prices saved: {prices.shape}")

    # Step 2: Clean prices
    clean_prices, quality_report = clean_price_data(
        prices=prices,
        max_missing_pct=CRYPTO_MAX_MISSING_PCT,
        min_history_days=CRYPTO_MIN_HISTORY_DAYS,
        market_name="Cryptocurrency",
    )
    quality_report.to_csv(PROCESSED_DIR / "crypto_quality_report.csv", index=False)

    # Step 3: Compute log returns
    crypto_returns = compute_log_returns(clean_prices)
    crypto_returns = crypto_returns.dropna(axis=1, how="all")

    # Step 4: Create metadata file
    crypto_meta = quality_report[quality_report["retained"]].copy()
    crypto_meta = crypto_meta[["ticker", "non_null_days", "missing_pct",
                                "first_valid_date", "last_valid_date"]]
    crypto_meta.to_csv(PROCESSED_DIR / "crypto_metadata.csv", index=False)

    # Step 5: Save processed data
    crypto_returns.to_parquet(PROCESSED_DIR / "crypto_returns.parquet")

    logger.info(f"Crypto returns: {crypto_returns.shape}")
    logger.info("Cryptocurrency pipeline complete.")

    return crypto_returns, quality_report


def main():
    """
    Main entry point for Stage 1.

    Orchestrates the full data collection pipeline and generates
    the quality report.
    """
    parser = argparse.ArgumentParser(
        description="Stage 1: Data Collection and Preprocessing"
    )
    parser.add_argument("--sp500", action="store_true", help="Run S&P 500 pipeline only")
    parser.add_argument("--crypto", action="store_true", help="Run crypto pipeline only")
    args = parser.parse_args()

    run_both = not args.sp500 and not args.crypto

    start_time = time.time()
    logger.info("=" * 70)
    logger.info("STAGE 1: DATA COLLECTION AND PREPROCESSING")
    logger.info("=" * 70)

    np.random.seed(RANDOM_SEED)

    sp500_quality = sp500_returns = sp500_selection = None
    crypto_quality = crypto_returns = None

    if args.sp500 or run_both:
        try:
            _, sp500_returns, sp500_quality, sp500_selection = run_sp500_pipeline()
        except Exception as e:
            logger.error(f"S&P 500 pipeline failed: {e}", exc_info=True)
            if not run_both:
                raise

    if args.crypto or run_both:
        try:
            crypto_returns, crypto_quality = run_crypto_pipeline()
        except Exception as e:
            logger.error(f"Crypto pipeline failed: {e}", exc_info=True)
            if not run_both:
                raise

    generate_quality_report(
        sp500_quality=sp500_quality,
        sp500_returns=sp500_returns,
        sp500_selection=sp500_selection,
        crypto_quality=crypto_quality,
        crypto_returns=crypto_returns,
    )

    elapsed = time.time() - start_time
    logger.info("=" * 70)
    logger.info(f"STAGE 1 COMPLETE in {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    logger.info("=" * 70)

    print("\n" + "=" * 70)
    print("STAGE 1 OUTPUT SUMMARY")
    print("=" * 70)

    output_files = [
        ("Raw S&P 500 prices", RAW_DIR / "sp500_prices_raw.parquet"),
        ("Raw crypto prices", RAW_DIR / "crypto_prices_raw.parquet"),
        ("S&P 500 returns (full)", PROCESSED_DIR / "sp500_returns_full.parquet"),
        ("S&P 500 returns (selected)", PROCESSED_DIR / "sp500_returns.parquet"),
        ("S&P 500 sectors", PROCESSED_DIR / "sp500_sectors.csv"),
        ("Crypto returns", PROCESSED_DIR / "crypto_returns.parquet"),
        ("Crypto metadata", PROCESSED_DIR / "crypto_metadata.csv"),
        ("S&P 500 quality report", PROCESSED_DIR / "sp500_quality_report.csv"),
        ("Crypto quality report", PROCESSED_DIR / "crypto_quality_report.csv"),
        ("S&P 500 selection report", PROCESSED_DIR / "sp500_selection_report.csv"),
        ("Data quality report (HTML)", REPORTS_DIR / "data_quality_report.html"),
        ("Pipeline log", REPORTS_DIR / "stage1_log.txt"),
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

    print("\nData Shapes:")
    if sp500_returns is not None:
        print(f"  S&P 500 returns (selected): {sp500_returns.shape[0]} days x {sp500_returns.shape[1]} stocks")
    if crypto_returns is not None:
        print(f"  Crypto returns: {crypto_returns.shape[0]} days x {crypto_returns.shape[1]} assets")

    print(f"\nTotal runtime: {elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
