# Monitoring Disclosure Risk in SEC Filings

This repository contains the data and Python pipeline for the research paper: **"Monitoring Disclosure Risk in SEC Filings: Narrative Inconsistency as a Proxy for Window Dressing."** (Submitted to *MDPI FinTech*).

## Overview
This project extracts the "Risk Factors" and "Management's Discussion and Analysis (MD&A)" sections from SEC 10-K/10-Q filings. It applies an NLP pipeline using Loughran-McDonald (LM) financial lexicons and SBERT (`all-MiniLM-L6-v2`) to detect narrative inconsistencies, tone divergence, and semantic fragmentation.

## Repository Structure
* `fetch_clean_50.py`: SEC EDGAR API extraction and HTML parsing script.
* `LManalysis.py`: Generates SBERT embeddings and computes baseline LM lexicon frequencies.
* `fix_data.py`: Computes the final Z-scores, Tone Divergence, and Composite Anomaly Scores.
* `app.py`: The Streamlit dashboard for visualizing the disclosure risk map.
* `signals_final.csv`: The intermediate dataset containing all raw NLP features.
* `anomaly_scores_final.csv`: The final dataset ranked by the composite anomaly score.

## How to Reproduce
To execute the pipeline locally, run the scripts in the following exact order:

1. **Extract Data:** `python fetch_clean_50.py`
2. **Compute Baseline Signals:** `python LManalysis.py`
3. **Stage Data:** Rename the output file `signals_final.csv` to `signals_final_orig.csv`.
4. **Compute Anomaly Scores:** `python fix_data.py`
5. **Launch Dashboard:** `streamlit run app.py`

## Author
Rahul Avdhani