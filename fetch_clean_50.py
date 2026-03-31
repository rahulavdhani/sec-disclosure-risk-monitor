import os
import re
import pandas as pd
from bs4 import BeautifulSoup
from sec_edgar_downloader import Downloader

print("Initializing SEC EDGAR Downloader (Aggressive Mode)...")

# EDGAR requires your name and email to access their API
# CHANGE THE EMAIL BELOW TO YOUR ACTUAL EMAIL
dl = Downloader("Rahul Avdhani", "ra8475@srmist.edu.in")

# Massive net: 200+ tickers to guarantee we hit 50, even if some fail.
# Included your critical ones: HOV, AVIR, CYCN
tickers = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "BRK-B", "UNH", "JNJ", "JPM",
    "V", "PG", "NVDA", "HD", "CVX", "LLY", "MA", "ABBV", "PFE", "MRK", 
    "PEP", "KO", "BAC", "TMO", "WMT", "COST", "CSCO", "MCD", "DIS", "ADBE",
    "WFC", "CRM", "VZ", "NFLX", "ABT", "DHR", "TXN", "NKE", "PM", "NEE",
    "LIN", "RTX", "BMY", "AMD", "SNY", "HON", "INTC", "QCOM", "C", "IBM",
    "AMGN", "SBUX", "BA", "GE", "NOW", "CAT", "GS", "ISRG", "T", "SPGI",
    "PLD", "BLK", "MDLZ", "INTU", "GILD", "CB", "SYK", "TJX", "AMC", "GME",
    "HOV", "AVIR", "CYCN", "RIOT", "MARA", "UBER", "ABNB", "COIN", "PLTR",
    "PYPL", "SQ", "ROKU", "ZM", "DOCU", "PTON", "Z", "WBA", "CVS", "RAD",
    "F", "GM", "HMC", "TM", "LCID", "RIVN", "DAL", "UAL", "AAL", "LUV",
    "MAR", "HLT", "CCL", "RCL", "NCLH", "MGM", "WYNN", "LVS", "PENN", "DKNG",
    "EA", "TTWO", "ATVI", "CHTR", "CMCSA", "TMUS", "VZ", "T", "DISH", "SIRI",
    "SPOT", "LYV", "WM", "RSG", "URI", "CAT", "DE", "PCAR", "CMI", "ROK",
    "MMM", "HON", "GE", "RTX", "LMT", "GD", "NOC", "LHX", "HWM", "TDG"
]

clean_data = []
target_count = 50

def clean_html(html_text):
    soup = BeautifulSoup(html_text, "html.parser")
    # SEC uses weird non-breaking spaces (\xa0). We must replace them with normal spaces.
    text = soup.get_text(separator=" ", strip=True).replace('\xa0', ' ')
    return text

def extract_sections(text):
    # Standardize all spaces
    text = re.sub(r'\s+', ' ', text)
    
    # BULLETPROOF REGEX: Ignores missing periods, weird dashes, and extra spaces
    risk_pattern = re.compile(r'(?i)item\s+1a[.\-—\s]+risk\s+factors(.*?)item\s+(?:1b|2)[.\-—\s]')
    mda_pattern = re.compile(r'(?i)item\s+7[.\-—\s]+management[\'’]?s?\s+discussion\s+and\s+analysis(.*?)item\s+(?:7a|8)[.\-—\s]')
    
    risk_match = risk_pattern.search(text)
    mda_match = mda_pattern.search(text)
    
    risk_text = risk_match.group(1) if risk_match else ""
    mda_text = mda_match.group(1) if mda_match else ""
    
    # If it grabbed the Table of Contents instead of the real section, find the longest match instead
    if len(risk_text) < 1500:
        all_risks = risk_pattern.findall(text)
        risk_text = max(all_risks, key=len) if all_risks else ""
        
    if len(mda_text) < 1500:
        all_mdas = mda_pattern.findall(text)
        mda_text = max(all_mdas, key=len) if all_mdas else ""
        
    return risk_text, mda_text

print(f"Hunting for {target_count} clean 10-K filings...\n")

for ticker in tickers:
    if len(clean_data) >= target_count:
        break
        
    print(f"Fetching {ticker}...")
    try:
        # Download the single most recent 10-K
        dl.get("10-K", ticker, limit=1, download_details=True)
        
        # Locate the downloaded HTML file on your Mac
        download_dir = os.path.join("sec-edgar-filings", ticker, "10-K")
        if not os.path.exists(download_dir): continue
            
        accession_folder = os.listdir(download_dir)[0]
        html_file_path = os.path.join(download_dir, accession_folder, "primary-document.html")
        
        if not os.path.exists(html_file_path): continue
            
        with open(html_file_path, 'r', encoding='utf-8') as file:
            raw_html = file.read()
            
        clean_text = clean_html(raw_html)
        risk_text, mda_text = extract_sections(clean_text)
        
        # QUALITY CONTROL: Only accept if both sections are substantial (>1500 chars)
        if len(risk_text) > 1500 and len(mda_text) > 1500:
            print(f" [SUCCESS] {ticker} extracted smoothly.")
            clean_data.append({
                'filename': f"{ticker}_10-K",
                'ticker': ticker,
                'risk_length': len(risk_text),
                'risk_preview': risk_text[:100] + "...",
                'mda_length': len(mda_text),
                'mda_preview': mda_text[:100] + "...",
                'full_risk': risk_text,
                'full_mda': mda_text
            })
        else:
            print(f" [FAILED] {ticker}: Sections too messy/short. Skipping.")
            
    except Exception as e:
        print(f" [ERROR] {ticker}: {e}")

# Save the pristine dataset
df = pd.DataFrame(clean_data)
df.to_csv("risk_mda_fixed.csv", index=False)

print("\n" + "="*50)
print(f"EXTRACTION COMPLETE! Saved {len(df)} perfect rows to risk_mda_fixed.csv")
print("="*50)