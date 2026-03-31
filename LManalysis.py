"""
lm_analysis.py
==============
Extracts Loughran-McDonald (LM) sentiment signals and SBERT semantic similarity
from 10-K MD&A filings for SEC Disclosure Risk research.

Usage:
    python lm_analysis.py --input risk_mda_fixed.csv --output signals_final.csv

Dependencies:
    pip install pandas numpy sentence-transformers tqdm
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Loughran-McDonald Lexicons
# ---------------------------------------------------------------------------
NEGATIVE_LM: frozenset[str] = frozenset({
    "risk", "uncertain", "litigation", "loss", "decline", "impairment",
    "liability", "exposure", "volatility", "downturn", "recession",
    "bankruptcy", "default", "write-off", "charge", "provision", "lawsuit",
    "claim", "penalty", "fine", "violation", "breach", "adverse",
    "deteriorate", "weaken", "collapse", "fail",
})

POSITIVE_LM: frozenset[str] = frozenset({
    "growth", "profit", "gain", "income", "strong", "success", "expansion",
    "increase", "record", "beat", "exceed", "outperform", "improve",
    "enhance", "benefit", "favorable",
})

UNCERTAINTY_LM: frozenset[str] = frozenset({
    "may", "might", "could", "potential", "possible", "estimate", "assume",
    "believe", "expect", "anticipate", "project", "forecast", "outlook",
    "contingent", "subject",
})

# Regex compiled once at module level for efficiency
_WORD_RE = re.compile(r"\b\w+\b")
_SENTENCE_RE = re.compile(r"[.!?]+")

# Minimum sentence length (characters) for SBERT encoding
_MIN_SENTENCE_LEN: int = 20

# SBERT batch size – tune based on available RAM / GPU VRAM
_SBERT_BATCH_SIZE: int = 64


# ---------------------------------------------------------------------------
# Core signal computation
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    """Return non-trivial sentences from *text*."""
    return [s.strip() for s in _SENTENCE_RE.split(text) if len(s.strip()) > _MIN_SENTENCE_LEN]


def _semantic_similarity(sentences: list[str], model: SentenceTransformer) -> float:
    """
    Compute the mean cosine similarity between the first sentence and all
    subsequent sentences.  Returns 0.0 when fewer than two sentences exist.

    Args:
        sentences: Pre-tokenised sentences from a single MD&A section.
        model:     Loaded SentenceTransformer instance.

    Returns:
        Mean cosine similarity as a Python float.

    Raises:
        ValueError: If encoding produces an unexpected shape.
    """
    if len(sentences) < 2:
        return 0.0

    embeddings = model.encode(
        sentences,
        batch_size=_SBERT_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_tensor=True,
    )
    sim_matrix = util.cos_sim(embeddings[0:1], embeddings[1:])[0]
    return float(sim_matrix.mean().cpu().numpy())


def compute_signals_batch(
    df: pd.DataFrame,
    model: SentenceTransformer,
) -> pd.DataFrame:
    """
    Vectorised signal extraction over the full DataFrame.

    Replaces row-by-row ``iterrows()`` with:
    * Pandas vectorised string ops for LM word counts.
    * A single tqdm-tracked loop only for SBERT (inherently sequential per filing).

    Args:
        df:    DataFrame with at minimum columns ``ticker``, ``filename``,
               ``full_mda``.
        model: Loaded SentenceTransformer instance.

    Returns:
        DataFrame of extracted signals, one row per filing.
    """
    log.info("Normalising MD&A text…")
    mda_lower: pd.Series = df["full_mda"].fillna("").str.lower()

    # --- Vectorised word tokenisation -----------------------------------------
    log.info("Tokenising words (vectorised)…")
    tokenised: pd.Series = mda_lower.apply(lambda t: _WORD_RE.findall(t))
    total_words: pd.Series = tokenised.apply(len)

    # Filter rows with at least one word before computing frequencies
    valid_mask: pd.Series = total_words > 0

    # --- Vectorised LM counts --------------------------------------------------
    log.info("Computing LM lexicon frequencies…")

    def _count_hits(word_list: list[str], lexicon: frozenset[str]) -> int:
        return sum(1 for w in word_list if w in lexicon)

    neg_counts  = tokenised[valid_mask].apply(_count_hits, lexicon=NEGATIVE_LM)
    pos_counts  = tokenised[valid_mask].apply(_count_hits, lexicon=POSITIVE_LM)
    unc_counts  = tokenised[valid_mask].apply(_count_hits, lexicon=UNCERTAINTY_LM)
    tw_valid    = total_words[valid_mask]

    lm_neg_freq  = neg_counts  / tw_valid
    lm_pos_freq  = pos_counts  / tw_valid
    lm_unc_freq  = unc_counts  / tw_valid
    lm_net_sent  = (pos_counts - neg_counts) / tw_valid

    # --- SBERT semantic similarity (batched sentences per filing) --------------
    log.info("Computing SBERT semantic similarity (this may take a while)…")
    semantic_sims: list[float] = []

    valid_indices = df.index[valid_mask].tolist()
    for idx in tqdm(valid_indices, desc="SBERT similarity", unit="filing"):
        sentences = _split_sentences(mda_lower.loc[idx])
        try:
            sim = _semantic_similarity(sentences, model)
        except (RuntimeError, ValueError) as exc:
            log.warning("SBERT failed for index %d (%s): %s", idx, df.at[idx, "ticker"], exc)
            sim = 0.0
        semantic_sims.append(sim)

    # --- Assemble output DataFrame --------------------------------------------
    valid_df = df.loc[valid_mask, ["ticker", "filename"]].copy()
    valid_df["semantic_similarity"] = semantic_sims
    valid_df["lm_neg_freq"]         = lm_neg_freq.values
    valid_df["lm_pos_freq"]         = lm_pos_freq.values
    valid_df["lm_unc_freq"]         = lm_unc_freq.values
    valid_df["lm_net_sentiment"]    = lm_net_sent.values
    valid_df["mda_length"]          = mda_lower[valid_mask].str.len().values
    valid_df["total_words"]         = tw_valid.values

    return valid_df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def print_summary(signals_df: pd.DataFrame) -> None:
    """Log a concise summary of computed signals to stdout."""
    log.info("=" * 60)
    log.info("DISCLOSURE SIGNALS READY — %d filings processed", len(signals_df))

    top5 = signals_df.nlargest(5, "lm_unc_freq")[["ticker", "lm_unc_freq", "lm_neg_freq", "filename"]]
    log.info("\nTop 5 filings by uncertainty frequency:\n%s", top5.to_string(index=False))

    means = signals_df[["lm_unc_freq", "lm_neg_freq", "semantic_similarity"]].mean().round(4)
    log.info("\nMean signal values:\n%s", means.to_string())
    log.info("=" * 60)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract LM sentiment & SBERT signals from 10-K MD&A filings.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=Path("risk_mda_fixed.csv"),
        help="Path to input CSV with columns: ticker, filename, full_mda",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("signals_final.csv"),
        help="Path for the output signals CSV",
    )
    parser.add_argument(
        "--model",
        default="all-MiniLM-L6-v2",
        help="SentenceTransformer model name or local path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if not args.input.exists():
        log.error("Input file not found: %s", args.input)
        sys.exit(1)

    log.info("Loading input data from %s…", args.input)
    df = pd.read_csv(args.input)

    required_cols = {"ticker", "filename", "full_mda"}
    missing = required_cols - set(df.columns)
    if missing:
        log.error("Input CSV is missing required columns: %s", missing)
        sys.exit(1)

    log.info("Loading SentenceTransformer model: %s…", args.model)
    model = SentenceTransformer(args.model)

    signals_df = compute_signals_batch(df, model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    signals_df.to_csv(args.output, index=False)
    log.info("Signals saved to %s", args.output)

    print_summary(signals_df)


if __name__ == "__main__":
    main()