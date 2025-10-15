import pickle
import numpy as np
import pandas as pd
import os
from datetime import datetime
from collections import defaultdict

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

def get_all_user_ids(checkin_df):
    return sorted(checkin_df['user_id'].unique())

def load_hypergraph_from_pkl(file_path):
    try:
        with open(file_path, 'rb') as f:
            hyperedges = pickle.load(f)
        return hyperedges
    except Exception as e:
        return None

def build_complete_user_features(checkin_df, all_user_ids, save_dir='./data/tky/hyper/'):
    print(f"All users: {len(all_user_ids)}")
    num_users = len(all_user_ids)
    user_to_idx = {user_id: idx for idx, user_id in enumerate(all_user_ids)}
    features = np.zeros((num_users, 6))
    for idx, user_id in enumerate(all_user_ids):
        user_data = checkin_df[checkin_df['user_id'] == user_id]
        if len(user_data) == 0:
            features[idx] = [0, 0, 0, 0, 0, 0]
            continue
        total_checkins = len(user_data)
        unique_pois = len(user_data['poi_id'].unique())
        avg_visits_per_poi = total_checkins / unique_pois if unique_pois > 0 else 0
        longitude_std = user_data['longitude'].std() if len(user_data) > 1 else 0
        latitude_std = user_data['latitude'].std() if len(user_data) > 1 else 0
        poi_diversity = unique_pois / total_checkins if total_checkins > 0 else 0
        features[idx] = [
            total_checkins, unique_pois, avg_visits_per_poi,
            longitude_std, latitude_std, poi_diversity
        ]
    features_normalized = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
    os.makedirs(save_dir, exist_ok=True)
    feature_path = os.path.join(save_dir, 'features_complete.pickle')
    with open(feature_path, 'wb') as f:
        pickle.dump(features_normalized, f)
    print(f"Save to: {feature_path}")
    print(f"shape: {features_normalized.shape}")
    return features_normalized, user_to_idx, all_user_ids

def build_complete_overlappness(hyperedges, user_to_idx, all_user_ids, save_dir='./data/tky/hyper/'):
    num_users = len(all_user_ids)
    overlappness_vector = np.zeros(num_users)
    hypergraph_nodes = set()
    for hyperedge_id, users in hyperedges.items():
        hypergraph_nodes.update(users)
        for user_id in users:
            if user_id in user_to_idx:
                user_idx = user_to_idx[user_id]
                overlappness_vector[user_idx] += 1
    max_value = np.max(overlappness_vector)
    overlappness_normalized = overlappness_vector / (max_value + 1e-8) if max_value > 0 else overlappness_vector
    overlappness_path = os.path.join(save_dir, 'overlappness_complete.pickle')
    with open(overlappness_path, 'wb') as f:
        pickle.dump(overlappness_normalized, f)
    return overlappness_normalized

def build_user_cooccurrence_matrix(hyperedges, user_to_idx):
    num_users = len(user_to_idx)
    co_occurrence = np.zeros((num_users, num_users))
    for hyperedge_id, users in hyperedges.items():
        user_indices = [user_to_idx[user_id] for user_id in users if user_id in user_to_idx]
        for i in range(len(user_indices)):
            for j in range(i + 1, len(user_indices)):
                user1_idx = user_indices[i]
                user2_idx = user_indices[j]
                co_occurrence[user1_idx, user2_idx] += 1
                co_occurrence[user2_idx, user1_idx] += 1
    return co_occurrence

def user_similarity(user1_idx, user2_idx, co_occurrence_matrix):
    if user1_idx == user2_idx:
        return 1.0
    return co_occurrence_matrix[user1_idx, user2_idx]

def build_complete_homogeneity(hyperedges, user_to_idx, save_dir='./data/tky/hyper/'):
    co_occurrence_matrix = build_user_cooccurrence_matrix(hyperedges, user_to_idx)
    num_hyperedges = len(hyperedges)
    homogeneity_vector = np.zeros(num_hyperedges)
    for idx, (hyperedge_id, users) in enumerate(hyperedges.items()):
        user_indices = [user_to_idx[user_id] for user_id in users if user_id in user_to_idx]
        if len(user_indices) < 2:
            homogeneity_vector[idx] = 0
            continue
        total_similarity = 0
        pair_count = 0
        for i in range(len(user_indices)):
            for j in range(i + 1, len(user_indices)):
                similarity = user_similarity(user_indices[i], user_indices[j], co_occurrence_matrix)
                total_similarity += similarity
                pair_count += 1
        homogeneity_vector[idx] = total_similarity / pair_count if pair_count > 0 else 0
    max_value = np.max(homogeneity_vector)
    homogeneity_normalized = homogeneity_vector / (max_value + 1e-8) if max_value > 0 else homogeneity_vector
    homogeneity_path = os.path.join(save_dir, 'homogeneity_complete.pickle')
    with open(homogeneity_path, 'wb') as f:
        pickle.dump(homogeneity_normalized, f)
    return homogeneity_normalized

def analyze_completeness(features, overlappness, homogeneity, all_user_ids, hyperedges):
    hypergraph_nodes = set()
    for users in hyperedges.values():
        hypergraph_nodes.update(users)
    print("\n=== Data Completeness Analysis ===")
    print(f"Total users: {len(all_user_ids)}")
    print(f"Users appearing in hypergraph: {len(hypergraph_nodes)}")
    print(f"Missing users: {len(all_user_ids) - len(hypergraph_nodes)}")
    print(f"\nFeature matrix shape: {features.shape}")
    print(f"Overlappness vector shape: {overlappness.shape}")
    print(f"Homogeneity vector shape: {homogeneity.shape}")
    missing_users = set(all_user_ids) - hypergraph_nodes
    if missing_users:
        missing_indices = [all_user_ids.index(user_id) for user_id in list(missing_users)[:10]]
        print(f"\nSample missing users (first 10):")
        missing_features = features[missing_indices]
        print(f"  Mean: {np.mean(missing_features, axis=0)}")
        print(f"  Std: {np.std(missing_features, axis=0)}")

def main():
    checkin_file = './data/tky/checkins_index.txt'
    checkin_df = read_checkin_data(checkin_file)
    all_user_ids = get_all_user_ids(checkin_df)
    hypergraph_file = './data/tky/hyper/hypergraph.pkl'
    hyperedges = load_hypergraph_from_pkl(hypergraph_file)
    if hyperedges is None:
        return
    if isinstance(hyperedges, list):
        simple_hyperedges = {}
        for hyperedge in hyperedges:
            simple_hyperedges[hyperedge['hyperedge_id']] = hyperedge['users']
        hyperedges = simple_hyperedges
    user_to_idx = {user_id: idx for idx, user_id in enumerate(all_user_ids)}
    features, user_to_idx_map, all_users_list = build_complete_user_features(checkin_df, all_user_ids)
    overlappness = build_complete_overlappness(hyperedges, user_to_idx, all_user_ids)
    homogeneity = build_complete_homogeneity(hyperedges, user_to_idx)
    analyze_completeness(features, overlappness, homogeneity, all_user_ids, hyperedges)

if __name__ == "__main__":
    main()
