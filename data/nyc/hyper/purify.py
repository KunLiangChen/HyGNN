import pickle
import os
import numpy as np

def load_hypergraph_from_pkl(file_path):
    try:
        with open(file_path, 'rb') as f:
            hyperedges = pickle.load(f)
        print(f"Loaded hypergraph from {file_path}")
        print(f"Loaded {len(hyperedges)} hyperedges")
        return hyperedges
    except Exception as e:
        print(f"Error loading hypergraph: {e}")
        return None

def save_hypergraph_to_pkl(hyperedges, save_path):
    try:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump(hyperedges, f)
        print(f"Hypergraph saved to: {save_path}")
        return True
    except Exception as e:
        print(f"Error saving hypergraph: {e}")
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
    
    print("=== Hypergraph Filter Analysis ===")
    print(f"Original hyperedges: {len(original_hyperedges)}")
    print(f"Filtered hyperedges: {len(filtered_hyperedges)}")
    print(f"Removed hyperedges: {len(original_hyperedges) - len(filtered_hyperedges)}")
    
    print(f"\nOriginal hyperedge user count stats:")
    print(f"  Mean: {np.mean(original_user_counts):.2f}")
    print(f"  Max: {max(original_user_counts)}")
    print(f"  Min: {min(original_user_counts)}")
    
    print(f"\nFiltered hyperedge user count stats:")
    print(f"  Mean: {np.mean(filtered_user_counts):.2f}")
    print(f"  Max: {max(filtered_user_counts)}")
    print(f"  Min: {min(filtered_user_counts)}")

def reindex_hyperedges(hyperedges):
    reindexed_hyperedges = {}
    for new_id, (old_id, users) in enumerate(hyperedges.items()):
        reindexed_hyperedges[new_id] = users
    return reindexed_hyperedges

def main():
    input_file = './data/nyc/hyper/hyperedges.pkl'
    hyperedges = load_hypergraph_from_pkl(input_file)
    
    if hyperedges is None:
        print("Failed to load original hypergraph.")
        return
    
    if isinstance(hyperedges, list):
        print("Detected full-format hypergraph, converting to simplified format.")
        simple_format = {}
        for hyperedge in hyperedges:
            simple_format[hyperedge['hyperedge_id']] = hyperedge['users']
        hyperedges = simple_format
    
    print("\nFiltering hyperedges...")
    filtered_hyperedges = filter_hyperedges_simple_format(hyperedges, max_nodes=25)
    
    analyze_filtered_hypergraph_simple(hyperedges, filtered_hyperedges)
    
    print(f"\nReindexing hyperedges...")
    reindexed_hyperedges = reindex_hyperedges(filtered_hyperedges)
    
    print(f"Reindexed hyperedge ID range: 0 - {len(reindexed_hyperedges)-1}")
    
    output_file = './data/nyc/hyper/hypergraph.pkl'
    if save_hypergraph_to_pkl(reindexed_hyperedges, output_file):
        print(f"\nFiltered simplified hypergraph saved to: {output_file}")
        print(f"Saved {len(reindexed_hyperedges)} hyperedges")
        
        loaded_filtered = load_hypergraph_from_pkl(output_file)
        if loaded_filtered:
            print(f"Verification successful: loaded {len(loaded_filtered)} hyperedges")
            
            user_counts = [len(users) for users in loaded_filtered.values()]
            unique_counts, counts = np.unique(user_counts, return_counts=True)
            
            print(f"\nFiltered hyperedge size distribution:")
            for size, count in zip(unique_counts, counts):
                print(f"  Hyperedges with {size} users: {count}")

if __name__ == "__main__":
    main()
