from sec_api import QueryApi
import pandas as pd
import json
import time

api_key = "16fbccf1343e803228070b6525455b80367aee97a7afb1a269b1591a300852fe"
api = QueryApi(api_key=api_key)

# YOUR 24 COMPANIES - LOCKED DATASET
tickers = ['AAPL','MSFT','GOOGL','AMZN','NVDA','META','JPM','V','MA','BAC','WFC','JNJ','UNH','PFE','ABBV','HD','PG','KO','MCD','XOM','CVX','GE','CAT','UNP']

query_dict = {
    "query": f"({' OR '.join(tickers)}) AND (formType:\"10-K\" OR formType:\"10-Q\") AND filedAt:[2020-01-01 TO 2025-12-31]",
    "from": "0",
    "size": "100",
    "sort": [{"filedAt": {"order": "desc"}}]
}

# PAGINATION LOOP - GET ALL 700+
print("🔍 Fetching FULL dataset...")
all_filings = []
from_param = 0

while True:
    query_dict["from"] = str(from_param)
    batch = api.get_filings(query_dict)
    if not batch['filings']:
        break
    all_filings.extend(batch['filings'])
    from_param += 100
    print(f"Got {len(all_filings)} filings so far...")
    time.sleep(1)  # Free API friendly

df = pd.DataFrame(all_filings)
df.to_csv('full_filings.csv', index=False)
print(f"🎉 COMPLETE! {len(df)} total filings saved to full_filings.csv")
print("Sample:")
print(df[['ticker', 'companyName', 'formType', 'filedAt']].head())
