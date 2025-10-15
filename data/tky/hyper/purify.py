import pickle
import os
import numpy as np

def load_hypergraph_from_pkl(file_path):
    try:
        with open(file_path, 'rb') as f:
            hyperedges = pickle.load(f)
        return hyperedges
    except Exception:
        return None

def save_hypergraph_to_pkl(hyperedges, save_path):
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump(hyperedges, f)
        return True
    except Exception:
        return False

def filter_hyperedges_simple_format(hyperedges, max_nodes=5):
    filtered_hyperedges = {}
    for hyperedge_id, users in hyperedges.items():
        if len(users) <= max_nodes:
            filtered_hyperedges[hyperedge_id] = users
    return filtered_hyperedges

def analyze_filtered_hypergraph_simple(original_hyperedges, filtered_hyperedges):
    original_user_counts = [len(users) for users in original_hyperedges.values()]
    filtered_user_counts = [len(users) for users in filtered_hyperedges.values()]
    _ = np.mean(original_user_counts), np.mean(filtered_user_counts)
    _ = max(original_user_counts), min(original_user_counts)
    _ = max(filtered_user_counts), min(filtered_user_counts)

def reindex_hyperedges(hyperedges):
    reindexed_hyperedges = {}
    for new_id, (old_id, users) in enumerate(hyperedges.items()):
        reindexed_hyperedges[new_id] = users
    return reindexed_hyperedges

def main():
    input_file = './data/tky/hyper/hyperedges.pkl'
    hyperedges = load_hypergraph_from_pkl(input_file)
    if hyperedges is None:
        return
    if isinstance(hyperedges, list):
        simple_format = {}
        for hyperedge in hyperedges:
            simple_format[hyperedge['hyperedge_id']] = hyperedge['users']
        hyperedges = simple_format
    filtered_hyperedges = filter_hyperedges_simple_format(hyperedges, max_nodes=5)
    analyze_filtered_hypergraph_simple(hyperedges, filtered_hyperedges)
    reindexed_hyperedges = reindex_hyperedges(filtered_hyperedges)
    output_file = './data/tky/hyper/hypergraph.pkl'
    if save_hypergraph_to_pkl(reindexed_hyperedges, output_file):
        loaded_filtered = load_hypergraph_from_pkl(output_file)
        if loaded_filtered:
            user_counts = [len(users) for users in loaded_filtered.values()]
            _ = np.unique(user_counts, return_counts=True)

if __name__ == "__main__":
    main()
