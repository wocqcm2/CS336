"""
Reddit Trust & Fear Index分析脚本
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests
import re
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-darkgrid')

# 关键词
TRUST_KEYWORDS = [
    'trust', 'believe', 'stable', 'safe', 'confidence',
    'recovery', 'optimistic', 'optimism', 'bullish', 'growth',
    'strong', 'solid', 'reliable', 'secure', 'positive'
]

FEAR_KEYWORDS = [
    'fear', 'panic', 'collapse', 'crash', 'scam', 'uncertain',
    'risk', 'volatility', 'recession', 'crisis', 'worry',
    'anxious', 'scared', 'terrified', 'nightmare', 'disaster',
    'catastrophe', 'bubble', 'correction', 'selloff', 'bearish',
    'downturn', 'fraud', 'dump', 'rug', 'ponzi'
]

EVENTS = {
    'Russia': {
        'name': 'Russia Invasion of Ukraine',
        'start': '2022-02-15',
        'end': '2022-03-14',
        'folder': 'Russia'
    },
    'Global': {
        'name': '2024 Global Market Sell-off',
        'start': '2024-07-25',
        'end': '2024-08-24',
        'folder': 'Global'
    },
    'Tarrif': {
        'name': 'US Tariff-triggered Crash',
        'start': '2025-04-01',
        'end': '2025-04-30',
        'folder': 'Tarrif'
    }
}

SUBREDDITS = ['Finance', 'Investing', 'WallStreetBets']

def load_jsonl(filepath):
    data = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data.append(json.loads(line.strip()))
                except:
                    continue
    except:
        return []
    return data

def extract_text_from_posts(posts):
    texts = []
    for post in posts:
        title = post.get('title', '')
        selftext = post.get('selftext', '')
        created_utc = post.get('created_utc', 0)
        combined_text = f"{title} {selftext}".strip()
        if combined_text and created_utc:
            texts.append({
                'text': combined_text,
                'timestamp': created_utc,
                'date': datetime.fromtimestamp(created_utc).date()
            })
    return texts

def extract_text_from_comments(comments):
    texts = []
    for comment in comments:
        body = comment.get('body', '')
        created_utc = comment.get('created_utc', 0)
        if body and created_utc and body not in ['[deleted]', '[removed]']:
            texts.append({
                'text': body,
                'timestamp': created_utc,
                'date': datetime.fromtimestamp(created_utc).date()
            })
    return texts

def load_event_data(event_folder, subreddit):
    base_path = Path(event_folder)
    posts = load_jsonl(base_path / f'r_{subreddit}_posts.jsonl')
    comments = load_jsonl(base_path / f'r_{subreddit}_comments.jsonl')
    all_texts = extract_text_from_posts(posts) + extract_text_from_comments(comments)
    print(f"  {subreddit}: {len(posts)} posts, {len(comments)} comments")
    return all_texts

def calculate_indices(texts, trust_keywords, fear_keywords):
    if not texts:
        return pd.DataFrame()
    
    df = pd.DataFrame(texts)
    daily_stats = []
    
    for date, group in df.groupby('date'):
        all_text = ' '.join(group['text'].tolist()).lower()
        words = re.findall(r'\b\w+\b', all_text)
        total_words = len(words)
        
        trust_count = sum(1 for word in words if word in trust_keywords)
        fear_count = sum(1 for word in words if word in fear_keywords)
        
        trust_index = trust_count / total_words if total_words > 0 else 0
        fear_index = fear_count / total_words if total_words > 0 else 0
        net_sentiment = trust_index - fear_index
        
        daily_stats.append({
            'date': date,
            'trust_count': trust_count,
            'fear_count': fear_count,
            'total_words': total_words,
            'trust_index': trust_index,
            'fear_index': fear_index,
            'net_sentiment': net_sentiment
        })
    
    stats_df = pd.DataFrame(daily_stats).sort_values('date')
    stats_df['trust_index_smooth'] = stats_df['trust_index'].rolling(7, min_periods=1, center=True).mean()
    stats_df['fear_index_smooth'] = stats_df['fear_index'].rolling(7, min_periods=1, center=True).mean()
    stats_df['net_sentiment_smooth'] = stats_df['net_sentiment'].rolling(7, min_periods=1, center=True).mean()
    
    return stats_df

def load_vix_data(vix_file='VIX_History.csv'):
    df = pd.read_csv(vix_file)
    df['DATE'] = pd.to_datetime(df['DATE'], format='%m/%d/%Y')
    df = df.rename(columns={'DATE': 'date', 'CLOSE': 'vix'})
    df['date'] = df['date'].dt.date
    # 使用VIX水平（绝对值），不是变化率
    return df[['date', 'vix']].sort_values('date')

def merge_data(indices_df, vix_df, start, end):
    start = pd.to_datetime(start).date()
    end = pd.to_datetime(end).date()
    
    indices_filtered = indices_df[(indices_df['date'] >= start) & (indices_df['date'] <= end)].copy()
    vix_filtered = vix_df[(vix_df['date'] >= start) & (vix_df['date'] <= end)].copy()
    
    merged = pd.merge(indices_filtered, vix_filtered, on='date', how='outer').sort_values('date')
    
    for col in ['trust_index_smooth', 'fear_index_smooth', 'net_sentiment_smooth']:
        if col in merged.columns:
            merged[col] = merged[col].fillna(method='ffill').fillna(method='bfill')
    
    return merged.dropna(subset=['vix'])

def cross_correlation(merged_df, col, max_lag=10):
    x = merged_df[col].values
    y = merged_df['vix'].values
    x_norm = (x - np.mean(x)) / np.std(x)
    y_norm = (y - np.mean(y)) / np.std(y)
    
    ccf_values = []
    lags = range(-max_lag, max_lag + 1)
    
    for lag in lags:
        if lag < 0:
            ccf_val = np.corrcoef(x_norm[:lag], y_norm[-lag:])[0, 1]
        elif lag > 0:
            ccf_val = np.corrcoef(x_norm[lag:], y_norm[:-lag])[0, 1]
        else:
            ccf_val = np.corrcoef(x_norm, y_norm)[0, 1]
        ccf_values.append(ccf_val)
    
    return list(lags), ccf_values

def plot_timeseries(merged_df, event_name, subreddit, output_dir='plots'):
    Path(output_dir).mkdir(exist_ok=True)
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    
    axes[0].plot(merged_df['date'], merged_df['trust_index_smooth'], 'g-', linewidth=2, label='Trust')
    axes[0].set_ylabel('Trust Index', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(f'{event_name} - {subreddit}', fontweight='bold')
    
    axes[1].plot(merged_df['date'], merged_df['fear_index_smooth'], 'r-', linewidth=2, label='Fear')
    axes[1].set_ylabel('Fear Index', fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(merged_df['date'], merged_df['vix'], 'b-', linewidth=2, label='VIX')
    axes[2].set_ylabel('VIX', fontweight='bold')
    axes[2].set_xlabel('Date', fontweight='bold')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/timeseries_{event_name}_{subreddit}.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_ccf(lags_trust, ccf_trust, lags_fear, ccf_fear, event_name, subreddit, output_dir='plots'):
    Path(output_dir).mkdir(exist_ok=True)
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    ci = 1.96 / np.sqrt(len(ccf_trust))
    
    axes[0].bar(lags_trust, ccf_trust, color='green', alpha=0.7)
    axes[0].axhline(0, color='black', linewidth=0.8)
    axes[0].axvline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    axes[0].axhline(ci, color='green', linestyle='--', alpha=0.5)
    axes[0].axhline(-ci, color='green', linestyle='--', alpha=0.5)
    axes[0].set_ylabel('CCF', fontweight='bold')
    axes[0].set_title(f'Trust CCF: {event_name} - {subreddit}', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].bar(lags_fear, ccf_fear, color='red', alpha=0.7)
    axes[1].axhline(0, color='black', linewidth=0.8)
    axes[1].axvline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
    axes[1].axhline(ci, color='green', linestyle='--', alpha=0.5)
    axes[1].axhline(-ci, color='green', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Lag (days)', fontweight='bold')
    axes[1].set_ylabel('CCF', fontweight='bold')
    axes[1].set_title(f'Fear CCF: {event_name} - {subreddit}', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/ccf_{event_name}_{subreddit}.png', dpi=300, bbox_inches='tight')
    plt.close()

def analyze_event(event_key, event_info, vix_df):
    print(f"\n{'='*60}")
    print(f"Event: {event_info['name']}")
    print(f"{'='*60}")
    
    results = {}
    
    for subreddit in SUBREDDITS:
        print(f"\nProcessing r/{subreddit}...")
        
        texts = load_event_data(event_info['folder'], subreddit)
        if not texts:
            continue
        
        indices_df = calculate_indices(texts, TRUST_KEYWORDS, FEAR_KEYWORDS)
        merged_df = merge_data(indices_df, vix_df, event_info['start'], event_info['end'])
        
        if len(merged_df) < 10:
            print(f"  Warning: Not enough data")
            continue
        
        trust_corr = merged_df[['trust_index_smooth', 'vix']].corr().iloc[0, 1]
        fear_corr = merged_df[['fear_index_smooth', 'vix']].corr().iloc[0, 1]
        
        print(f"  Trust-VIX corr: {trust_corr:.4f}")
        print(f"  Fear-VIX corr: {fear_corr:.4f}")
        
        lags_trust, ccf_trust = cross_correlation(merged_df, 'trust_index_smooth')
        lags_fear, ccf_fear = cross_correlation(merged_df, 'fear_index_smooth')
        
        best_lag_trust = lags_trust[np.argmax(np.abs(ccf_trust))]
        best_lag_fear = lags_fear[np.argmax(np.abs(ccf_fear))]
        
        print(f"  Trust best lag: {best_lag_trust} days")
        print(f"  Fear best lag: {best_lag_fear} days")
        
        plot_timeseries(merged_df, event_key, subreddit)
        plot_ccf(lags_trust, ccf_trust, lags_fear, ccf_fear, event_key, subreddit)
        
        results[subreddit] = {
            'merged_df': merged_df,
            'trust_corr': trust_corr,
            'fear_corr': fear_corr,
            'best_lag_trust': best_lag_trust,
            'best_lag_fear': best_lag_fear
        }
    
    return results

def save_summary(all_results, output_file='results/summary.csv'):
    Path('results').mkdir(exist_ok=True)
    
    rows = []
    for event_key, event_results in all_results.items():
        for subreddit, res in event_results.items():
            rows.append({
                'Event': EVENTS[event_key]['name'],
                'Subreddit': f'r/{subreddit}',
                'Trust_VIX_Corr': res['trust_corr'],
                'Fear_VIX_Corr': res['fear_corr'],
                'Trust_Best_Lag': res['best_lag_trust'],
                'Fear_Best_Lag': res['best_lag_fear']
            })
    
    pd.DataFrame(rows).to_csv(output_file, index=False)
    print(f"\nSummary saved: {output_file}")

def main():
    import sys
    
    print("="*60)
    print("Reddit Trust & Fear Analysis")
    print("="*60)
    
    # 选择事件
    print("\nAvailable events:")
    print("1. Russia (2022-02-15 to 2022-03-14)")
    print("2. Global (2024-07-25 to 2024-08-24)")
    print("3. Tarrif (2025-04-01 to 2025-04-30)")
    print("4. All events")
    
    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        choice = input("\nSelect event (1/2/3/4): ").strip()
    
    event_map = {
        '1': ['Russia'],
        '2': ['Global'],
        '3': ['Tarrif'],
        '4': list(EVENTS.keys())
    }
    
    selected_events = event_map.get(choice, ['Russia'])
    
    print(f"\nAnalyzing: {', '.join(selected_events)}")
    print("="*60)
    
    vix_df = load_vix_data('VIX_History.csv')
    print(f"VIX data loaded: {len(vix_df)} days")
    
    all_results = {}
    for event_key in selected_events:
        if event_key in EVENTS:
            try:
                results = analyze_event(event_key, EVENTS[event_key], vix_df)
                all_results[event_key] = results
            except Exception as e:
                print(f"Error in {event_key}: {e}")
    
    save_summary(all_results)
    
    print("\n" + "="*60)
    print("Analysis Complete!")
    print("Check plots/ and results/ folders")
    print("="*60)

if __name__ == "__main__":
    main()

