from bs4 import BeautifulSoup
import pandas as pd
import os
import re

sections_data = []
reports_dir = '10k_reports'

for filename in os.listdir(reports_dir):
    if filename.endswith('.html'):
        filepath = os.path.join(reports_dir, filename)
        with open(filepath, 'r') as f:
            html = f.read()
        
        soup = BeautifulSoup(html, 'html.parser')
        
        # Get ALL text content (better source)
        text = soup.get_text(separator=' ', strip=True)
        
        # Item 1A: Risk Factors (more flexible pattern)
        risk_patterns = [
            r'Item\s+1A[\.\s:]*Risk Factors?\s*([^\n\r]{100,})?(?=Item\s+1B|Item\s+2|\Z)',
            r'Risk Factors?\s*(?=(?:Part\s+1|Item\s+1B|\Z))',
            r'(?i)risk factors?\s*([a-zA-Z\s\.,;:\(\)\-\d]{500,})'
        ]
        
        risk_text = "No Risk Factors found"
        for pattern in risk_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match and len(match.group()) > 200:
                risk_text = match.group()[:20000]
                break
        
        # Item 7: MD&A (expanded pattern)
        mda_patterns = [
            r'Item\s+7[\.\s:]*Management\'?s? Discussion.*?Analysis[^\n\r]*([^\n\r]{500,})?(?=Item\s+7A|Item\s+8|\Z)',
            r'Management\'?s? Discussion.*?Analysis[^\n\r]*([^\n\r]{500,})(?=Quantitative|Liquidity|\Z)',
            r'(?i)(?:management.*?discussion.*?analysis|md&a).*?(?=results of operations|financial condition|\Z)'
        ]
        
        mda_text = "No MD&A found"
        for pattern in mda_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match and len(match.group()) > 500:
                mda_text = match.group()[:20000]
                break
        
        sections_data.append({
            'filename': filename,
            'ticker': filename.split('_')[0],
            'risk_length': len(risk_text),
            'risk_preview': risk_text[:300] + '...' if len(risk_text) > 300 else risk_text,
            'mda_length': len(mda_text),
            'mda_preview': mda_text[:300] + '...' if len(mda_text) > 300 else mda_text,
            'full_risk': risk_text,
            'full_mda': mda_text
        })

df = pd.DataFrame(sections_data)
df.to_csv('risk_mda_fixed.csv', index=False)
print(f"✅ FIXED extraction from {len(df)} filings!")
print("Sample lengths (expect 1000s chars now):")
print(df[['ticker', 'risk_length', 'mda_length']].head(10))
print("\n✅ Preview NVDA MD&A:")
print(df[df['ticker']=='NVDA']['mda_preview'].iloc[0][:500] if 'NVDA' in df.ticker.values else "NVDA not found")
