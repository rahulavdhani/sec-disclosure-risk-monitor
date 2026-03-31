from sec_api import RenderApi
import pandas as pd
import os
import time
import ast

api_key = "16fbccf1343e803228070b6525455b80367aee97a7afb1a269b1591a300852fe"
render_api = RenderApi(api_key=api_key)

df = pd.read_csv('filings.csv')
print(f"🚀 Resuming from 10k_reports/ folder...")

# Skip already downloaded files
existing_files = set(os.listdir('10k_reports/') if os.path.exists('10k_reports/') else [])
print(f"📁 Found {len(existing_files)} existing files")

os.makedirs('10k_reports', exist_ok=True)
success_count = len(existing_files)

for index, row in df.iterrows():
    if success_count >= 50:  # SAFETY LIMIT
        break
        
    ticker = str(row.get('ticker', 'UNKNOWN')).strip()
    if pd.isna(row['ticker']) or ticker == 'nan':
        ticker = 'UNKNOWN'
    
    cik = row['cik']
    accession_no = str(row['accessionNo']).replace('-', '')
    filed_at = row['filedAt'][:10]
    form_type = row['formType']
    
    filename = f"10k_reports/{ticker}_{filed_at}_{form_type}.html"
    if filename.split('/')[-1] in existing_files:
        continue
        
    try:
        doc_files = ast.literal_eval(row['documentFormatFiles'])
        primary_doc = None
        for doc in doc_files:
            if '10-K' in str(doc.get('description', '')) or '10-Q' in str(doc.get('description', '')):
                primary_doc = doc['documentUrl'].split('/')[-1]
                break
    except:
        primary_doc = f"{ticker.lower()}-{filed_at.replace('-','')}.htm"
    
    if not primary_doc:
        primary_doc = f"{ticker.lower()}-{filed_at.replace('-','')}.htm"
    
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession_no}/{primary_doc}"
    
    try:
        print(f"[{success_count+1}/50] {ticker} {form_type}...")
        html = render_api.get_filing(url)
        with open(filename, 'w') as f:
            f.write(html)
        success_count += 1
        print(f"   ✅ {filename}")
        time.sleep(2)  # Slower for stability
    except Exception as e:
        print(f"   ❌ {str(e)[:100]}...")
        time.sleep(5)  # Longer retry delay

print(f"\n🎉 FINAL: {success_count} files ready for MD&A extraction!")
