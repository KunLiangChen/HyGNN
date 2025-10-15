import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from collections import defaultdict
import seaborn as sns
import pickle
import os

def read_checkin_data(file_path):
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 5:
                user_id = int(parts[0])
                timestamp = datetime.strptime(parts[1], '%Y-%m-%d %H:%M:%S')
                latitude = float(parts[2])
                longitude = float(parts[3])
                poi_id = int(parts[4])
                data.append([user_id, timestamp, latitude, longitude, poi_id])
    df = pd.DataFrame(data, columns=['user_id', 'timestamp', 'latitude', 'longitude', 'poi_id'])
    return df

def build_simple_hypergraph_from_original(df, time_window_minutes=150):
    hyperedges_complete = []
    hyperedge_id = 0
    for poi_id, group in df.groupby('poi_id'):
        if len(group) < 2:
            continue
        group = group.sort_values('timestamp').reset_index(drop=True)
        records = group.to_dict('records')
        unique_timestamps = sorted(list(set([r['timestamp'] for r in records])))
        processed_combinations = set()
        for start_time in unique_timestamps:
            end_time = start_time + timedelta(minutes=time_window_minutes)
            window_users = []
            for record in records:
                if start_time <= record['timestamp'] <= end_time:
                    window_users.append(record['user_id'])
            unique_users = sorted(list(set(window_users)))
            if len(unique_users) >= 2:
                combination_key = (poi_id, start_time, tuple(unique_users))
                if combination_key not in processed_combinations:
                    hyperedges_complete.append({
                        'hyperedge_id': hyperedge_id,
                        'poi_id': poi_id,
                        'start_time': start_time,
                        'end_time': end_time,
                        'users': unique_users,
                        'user_count': len(unique_users)
                    })
                    processed_combinations.add(combination_key)
                    hyperedge_id += 1
    simple_hyperedges = {}
    for hyperedge in hyperedges_complete:
        simple_hyperedges[hyperedge['hyperedge_id']] = hyperedge['users']
    return simple_hyperedges

def save_simple_hypergraph_to_pkl(hyperedges, save_path):
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump(hyperedges, f)
        return True
    except Exception:
        return False

def load_simple_hypergraph_from_pkl(file_path):
    try:
        with open(file_path, 'rb') as f:
            hyperedges = pickle.load(f)
        return hyperedges
    except Exception:
        return None

def analyze_simple_hypergraph(hyperedges):
    if not hyperedges:
        return
    user_counts = [len(users) for users in hyperedges.values()]
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.hist(user_counts, bins=range(1, max(user_counts) + 2), alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Number of Users per Hyperedge')
    plt.ylabel('Count')
    plt.title('Hyperedge Size Distribution')
    plt.grid(True, alpha=0.3)
    plt.subplot(1, 2, 2)
    unique_counts, counts = np.unique(user_counts, return_counts=True)
    plt.bar(unique_counts, counts, alpha=0.7, color='lightcoral')
    plt.xlabel('Number of Users per Hyperedge')
    plt.ylabel('Count')
    plt.title('Hyperedge Size Distribution (Bar)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def main():
    file_path = './data/nyc/checkins_index.txt'
    try:
        df = read_checkin_data(file_path)
    except Exception:
        return
    hyperedges = build_simple_hypergraph_from_original(df, time_window_minutes=150)
    analyze_simple_hypergraph(hyperedges)
    if hyperedges:
        save_path = './data/nyc/hyper/hyperedges.pkl'
        if save_simple_hypergraph_to_pkl(hyperedges, save_path):
            loaded_hyperedges = load_simple_hypergraph_from_pkl(save_path)
            if loaded_hyperedges:
                pass

if __name__ == "__main__":
    main()
