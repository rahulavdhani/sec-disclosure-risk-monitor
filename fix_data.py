from __future__ import annotations
import re, logging
import pandas as pd
import numpy as np
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

NEGATIVE_LM = frozenset({"risk","uncertain","litigation","loss","decline","impairment","liability","exposure","volatility","downturn","recession","bankruptcy","default","write-off","charge","provision","lawsuit","claim","penalty","fine","violation","breach","adverse","deteriorate","weaken","collapse","fail"})
POSITIVE_LM = frozenset({"growth","profit","gain","income","strong","success","expansion","increase","record","beat","exceed","outperform","improve","enhance","benefit","favorable"})
UNCERTAINTY_LM = frozenset({"may","might","could","potential","possible","estimate","assume","believe","expect","anticipate","project","forecast","outlook","contingent","subject"})
_WORD_RE = re.compile(r"\b\w+\b")

def lm_signals(text):
    words = _WORD_RE.findall(text.lower())
    n = len(words)
    if n == 0: return {}
    neg = sum(1 for w in words if w in NEGATIVE_LM)
    pos = sum(1 for w in words if w in POSITIVE_LM)
    unc = sum(1 for w in words if w in UNCERTAINTY_LM)
    return {"neg_freq":neg/n,"pos_freq":pos/n,"unc_freq":unc/n,"net_sentiment":(pos-neg)/n,"word_count":n}

def main():
    log.info("Loading risk_mda_fixed.csv ...")
    raw = pd.read_csv("risk_mda_fixed.csv")
    raw["mda_length_raw"] = raw["full_mda"].fillna("").str.len()
    raw["risk_length_raw"] = raw["full_risk"].fillna("").str.len()
    before = len(raw)
    raw = raw[(~raw["ticker"].isna())&(raw["ticker"]!="UNKNOWN")&(raw["mda_length_raw"]>100)&(raw["risk_length_raw"]>100)].copy()
    log.info("Dropped %d rows; %d remain", before-len(raw), len(raw))
    raw = raw.drop_duplicates(subset=["ticker"]).reset_index(drop=True)
    log.info("After dedup: %d unique tickers", len(raw))
    log.info("Computing LM signals ...")
    records = []
    for _, row in raw.iterrows():
        m = lm_signals(str(row["full_mda"]))
        r = lm_signals(str(row["full_risk"]))
        if not m or not r: continue
        records.append({"ticker":row["ticker"],"filename":row["filename"],"mda_net":m["net_sentiment"],"mda_unc":m["unc_freq"],"mda_neg":m["neg_freq"],"mda_pos":m["pos_freq"],"mda_words":m["word_count"],"risk_net":r["net_sentiment"],"risk_unc":r["unc_freq"],"risk_neg":r["neg_freq"],"risk_pos":r["pos_freq"],"risk_words":r["word_count"],"tone_gap":r["net_sentiment"]-m["net_sentiment"],"total_uncertainty":(r["unc_freq"]+m["unc_freq"])/2})
    df = pd.DataFrame(records)
    log.info("Signals computed for %d tickers", len(df))
    df["tone_gap_z"] = stats.zscore(df["tone_gap"].abs())
    df["uncertainty_z"] = stats.zscore(df["total_uncertainty"])
    df["anomaly_score"] = df["tone_gap_z"].abs() + df["uncertainty_z"].abs()
    try:
        orig = pd.read_csv("signals_final_orig.csv")
        mask = (~orig["ticker"].isna())&(orig["ticker"]!="UNKNOWN")
        if "total_words" in orig.columns: mask &= orig["total_words"]>10
        orig_clean = orig[mask][["ticker","semantic_similarity"]].drop_duplicates(subset=["ticker"])
        df = df.merge(orig_clean, on="ticker", how="left")
        df["semantic_similarity"] = df["semantic_similarity"].fillna(0.0)
        log.info("Merged semantic_similarity for %d tickers", df["semantic_similarity"].gt(0).sum())
    except FileNotFoundError:
        df["semantic_similarity"] = 0.0
    df[["ticker","filename","mda_words","risk_words","mda_net","mda_unc","mda_neg","mda_pos","risk_net","risk_unc","risk_neg","risk_pos","tone_gap","total_uncertainty","semantic_similarity"]].to_csv("signals_final.csv",index=False)
    log.info("Saved signals_final.csv")
    ano = df[["ticker","filename","risk_net","mda_net","risk_unc","mda_unc","tone_gap","total_uncertainty","tone_gap_z","uncertainty_z","anomaly_score"]].sort_values("anomaly_score",ascending=False).reset_index(drop=True)
    ano.to_csv("anomaly_scores_final.csv",index=False)
    log.info("Saved anomaly_scores_final.csv")
    log.info("\nTOP 5 ANOMALIES:")
    log.info("\n%s", ano.head(5)[["ticker","anomaly_score","tone_gap","total_uncertainty"]].to_string(index=False))

if __name__ == "__main__":
    main()
