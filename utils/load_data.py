
import glob
import numpy as np
from collections import defaultdict
import scipy.sparse as sp
import torch as th
import torch
from sklearn.preprocessing import OneHotEncoder
from torch_geometric.data import HeteroData
import random
import os
from datetime import datetime, timedelta 
import pandas as pd
from datetime import datetime
import itertools
from collections import defaultdict
import pickle
# import networkx as nx 
data_folder = "data/"


def prepare_time_contrastive_samples_gpu_fast(uu_f, uu, meeting_details, num_neg_samples=5):
    uu_f_indices = uu_f.coalesce().indices().cpu().numpy()
    friend_edges = uu_f_indices[:, uu_f_indices[0] < uu_f_indices[1]].T
    uu_indices = uu.coalesce().indices().cpu().numpy()
    meeting_edges = uu_indices[:, uu_indices[0] < uu_indices[1]].T
    meeting_edge_set = {tuple(sorted(edge)) for edge in meeting_edges}
    friend_edge_set = {tuple(sorted(edge)) for edge in friend_edges}
    pos_user_pairs = [edge for edge in friend_edge_set if tuple(sorted(edge)) in meeting_edge_set]
    pos_time_pairs = []
    edge_keys_with_timestamps = []
    for u1, u2 in pos_user_pairs:
        edge_key = tuple(sorted([u1, u2]))
        if edge_key in meeting_details and len(meeting_details[edge_key]) >= 2:
            edge_keys_with_timestamps.append((edge_key, meeting_details[edge_key]))
    for edge_key, timestamps in edge_keys_with_timestamps:
        if len(timestamps) <= 8: 
            for i in range(len(timestamps)):
                for j in range(i+1, len(timestamps)):
                    pos_time_pairs.append((timestamps[i], timestamps[j]))
        else:  
            num_combinations = len(timestamps) * (len(timestamps) - 1) // 2
            target_samples = min(15, num_combinations)
            sampled_indices = set()
            while len(sampled_indices) < target_samples:
                i, j = random.sample(range(len(timestamps)), 2)
                if i > j:
                    i, j = j, i
                sampled_indices.add((i, j))
            for i, j in sampled_indices:
                pos_time_pairs.append((timestamps[i], timestamps[j]))
    if len(pos_time_pairs) == 0:
        return [], []
    valid_negative_edges = []
    for edge_key, timestamps in meeting_details.items():
        if len(timestamps) >= 2 and edge_key not in friend_edge_set:
            valid_negative_edges.append((edge_key, timestamps))
    if len(valid_negative_edges) == 0:
        return pos_time_pairs[:100], [[] for _ in range(min(100, len(pos_time_pairs[:100])))]
    batch_size = min(500, len(pos_time_pairs))
    sampled_pos_indices = random.sample(range(len(pos_time_pairs)), batch_size) if len(pos_time_pairs) > batch_size else list(range(len(pos_time_pairs)))
    batch_pos_time_pairs = [pos_time_pairs[i] for i in sampled_pos_indices]
    neg_time_pairs_list = []
    for _ in batch_pos_time_pairs:
        neg_samples = []
        sampled_neg_edges = random.sample(valid_negative_edges, min(num_neg_samples, len(valid_negative_edges)))
        for edge_key, timestamps in sampled_neg_edges:
            t1, t2 = random.sample(timestamps, 2)
            neg_samples.append((t1, t2))
        while len(neg_samples) < num_neg_samples:
            neg_samples.append(neg_samples[0] if neg_samples else batch_pos_time_pairs[0])
        neg_time_pairs_list.append(neg_samples)
    return batch_pos_time_pairs, neg_time_pairs_list

def encode_onehot(labels):
    labels = labels.reshape(-1, 1)
    enc = OneHotEncoder()
    enc.fit(labels)
    labels_onehot = enc.transform(labels).toarray()
    return labels_onehot


def preprocess_features(features):
    """Row-normalize feature matrix and convert to tuple representation"""
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    if isinstance(features, np.ndarray):
        return features
    else:
        return features.todense()


def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = th.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = th.from_numpy(sparse_mx.data)
    shape = th.Size(sparse_mx.shape)
    return th.sparse.FloatTensor(indices, values, shape)


def process_data_in_pyg(neigs):
    d = defaultdict(dict)
    metapaths = []
    for mp_i, nei1 in enumerate(neigs):
        dst_array_concat = np.concatenate(nei1)
        src_array_concat = []
        for src_id, dst_array in enumerate(nei1):
            src_array_concat.extend([src_id] * len(dst_array))
        src_array_concat = np.array(src_array_concat)
        src_name = f"target"
        dst_name = f"dst_{mp_i}"
        relation = f"relation_{mp_i}"
        d[(src_name, relation + "-->", dst_name)]["edge_index"] = th.LongTensor(np.vstack([src_array_concat, dst_array_concat]))
        metapaths.append((src_name, relation + "-->", dst_name))
        d[(dst_name, "<--" + relation, src_name)]["edge_index"] = th.LongTensor(np.vstack([dst_array_concat, src_array_concat]))
        metapaths.append((dst_name, "<--" + relation, src_name))
    g = HeteroData(d)
    return g, metapaths



def load_data(type_num, num_pos_sample, walk_len, num_walks, num_pos_sample_ulu, walk_len_ulu,num_walks_ulu):
    # Change it with different dataset.
    path = "./data/nyc/"
    print(path)
    feat_u = sp.eye(type_num[0])
    uu = sp.load_npz(path+"/uu.npz")
    uu_f = sp.load_npz(path+"/uu_f.npz")
    ulu = sp.load_npz(path+"/ulu_top4.npz")
    ullu = sp.load_npz(path+"/ullu_top10.npz")
    train_f = sample_semi_supervised_context(uu_f, num_pos_sample)
    train = sample_context(
        uu,
        type_num[0],
        walk_len,
        num_walks,
        num_pos_sample
    )
    train_ulu = sample_context(
        ulu,
        type_num[0],
        walk_len_ulu,
        num_walks_ulu,
        num_pos_sample_ulu
    )
    train_ullu = sample_context(
        ullu,
        type_num[0],
        walk_len_ulu,
        num_walks_ulu,
        num_pos_sample_ulu
    )
    feat_u = th.FloatTensor(preprocess_features(feat_u))
    uu = sparse_mx_to_torch_sparse_tensor(normalize_adj(uu))
    uu_f = sparse_mx_to_torch_sparse_tensor(normalize_adj(uu_f))
    ulu = sparse_mx_to_torch_sparse_tensor(normalize_adj(ulu))
    ullu = sparse_mx_to_torch_sparse_tensor(normalize_adj(ullu))

    val = np.load(path + "/val_edge.npy")
    test = np.load(path + "/test_edge.npy")
    val_false = np.load(path + "/val_edge_false.npy")
    test_false = np.load(path + "/test_edge_false.npy")
    hyper = fetch_data(path+"/hyper")
    uu_t = load_adj_matrices(path+"monthly_meeting_graphs", pattern="meeting_adj_*.npz")
    X_seq,A_seq = make_full_sequence_inputs(uu_t, add_self_loop=True, device=None)
    return [feat_u], [hyper,uu_f,ulu, ullu], val, val_false, test, test_false, train_f, train, train_ulu, train_ullu,X_seq,A_seq

def convert_to_adj_list(graph):
    adj_list = {}
    rows = graph.row
    cols = graph.col
    for row, col in zip(rows, cols):
        adj_list.setdefault(row, [])
        adj_list[row].append(col)
    print('number of isolated nodes:', graph.shape[0] - len(adj_list)) #the shape of sparse matrix(like csc) is a normal matrix
    return adj_list

def sample_semi_supervised_context(partial_social_graph, num_pos_sample):
    num_users = partial_social_graph.shape[0]
    partial_social_graph = convert_to_adj_list(partial_social_graph)
    samples = np.zeros((num_users, num_pos_sample), dtype=int)
    for u in range(num_users):
        if u not in partial_social_graph:
            samples[u] = u * np.ones(num_pos_sample, dtype=int)
            continue
        context = []
        for v in partial_social_graph[u]:
            context.append(v)
        samples[u] = np.random.choice(context, num_pos_sample, replace=True)
    return samples

def neg_sample(neg_sample_size, num_users):
    neg_samples = np.random.randint(0, num_users,
                 (num_users, neg_sample_size), dtype=int)
    #neg_samples = np.vstack((neg_samples,(num_users) * np.ones((1, neg_sample_size), dtype=int)))
    return neg_samples


def sample_context(graph, num_users,walk_len, num_walks, num_pos_sample):
    graph = convert_to_adj_list(graph)
    num_nodes = num_users
    homo_samples = dict()

    for node in range(num_nodes):
        if node not in graph:
            continue
        for v in graph[node]:
            homo_samples.setdefault(node, [])
            homo_samples[node].append(v)

    homo_samples_walk = dict()
    for node in range(num_nodes):
        if node not in graph:
            continue
        for _ in range(num_walks):
            curr_node = node
            for _ in range(walk_len):
                next_node = random.choice(graph[curr_node])
                if curr_node != node:
                    homo_samples_walk.setdefault(node, [])
                    homo_samples_walk[node].append(curr_node)
                curr_node = next_node
        if node % 1000 == 0:
            print("finish random walk for", node, "nodes")

    # fill blanks in positive sample:

    homo_samples_matrix = np.zeros((num_nodes, num_pos_sample))
    for node in range(num_nodes):
        if node in homo_samples and node in homo_samples_walk:
            num_samples = len(homo_samples_walk[node])
            samples = np.random.choice(homo_samples[node], num_pos_sample // 2, replace=True)
            if num_samples >= num_pos_sample:
                samples = np.concatenate((
                    samples,
                    np.random.choice(homo_samples_walk[node], num_pos_sample // 2, replace=False)
                ))
                homo_samples_matrix[node] = samples
            else:
                samples = np.concatenate((samples,
                          np.random.choice(homo_samples_walk[node], num_pos_sample // 2, replace=True)))
                homo_samples_matrix[node] = samples

    del homo_samples
    return homo_samples_matrix



def construct_idx_to_user_from_sparse(sparse_tensor, user_to_idx):
    indices = sparse_tensor.indices()
    unique_indices = torch.unique(indices.flatten())
    idx_to_user = {}
    for idx in unique_indices:
        idx = idx.item()
        for user, user_idx in user_to_idx.items():
            if user_idx == idx:
                idx_to_user[idx] = user
                break
    
    return idx_to_user

def fetch_data(path):
    hypergraph_path = os.path.join(path, 'hypergraph.pkl')
    features_path = os.path.join(path, 'features_complete.pickle')
    overlappness_path = os.path.join(path, 'overlappness_complete.pickle')
    homogeneity_path = os.path.join(path, 'homogeneity_complete.pickle')
    missing_files = []
    for file_path in [hypergraph_path, features_path, overlappness_path, homogeneity_path]:
        if not os.path.exists(file_path):
            missing_files.append(os.path.basename(file_path))
    
    if missing_files:
        raise FileNotFoundError(f"Not found: {missing_files}")
    
    try:
        with open(hypergraph_path, 'rb') as f:
            G = pickle.load(f)
        with open(features_path, 'rb') as f:
            X_data = pickle.load(f)
            X = torch.FloatTensor(X_data)
        with open(overlappness_path, 'rb') as f:
            overlappness_data = pickle.load(f)
            overlappness = torch.FloatTensor(overlappness_data)
        with open(homogeneity_path, 'rb') as f:
            homogeneity_data = pickle.load(f)
            homogeneity = torch.FloatTensor(homogeneity_data)
        return {
        'hypergraph': G,
        'features': X,
        'overlappness': overlappness,
        'homogeneity': homogeneity
    }
        
    except Exception as e:
        raise RuntimeError(f"Error: {e}")


def load_adj_matrices(data_dir, pattern="meeting_adj_*.npz"):
    
    path_pattern = os.path.join(data_dir, pattern)
    files = sorted(glob.glob(path_pattern))
    print("Looking for files in:", path_pattern)
    print("Found adj files:", files)
    mats = []
    for p in files:
        try:
            m = sp.load_npz(p).tocoo()
            mats.append((p, m))
        except Exception as e:
            print(f"WARN: failed to load {p}: {e}")
    print(f"Loaded {len(mats)} adjacency files.")
    return mats

def make_full_sequence_inputs(adj_pairs, add_self_loop=True, device=None):
    deg_features = []
    adj_torch_list = []
    for (p, coo) in adj_pairs:
        n = coo.shape[0]
        coo = coo.tocoo().astype(np.float32)
        if add_self_loop:
            coo_with_loop = coo + sp.eye(n, dtype=np.float32)
        else:
            coo_with_loop = coo
        deg = np.array(coo_with_loop.sum(axis=1)).flatten().astype(np.float32)
        A_norm = normalize_adj_time(coo, add_self_loop=add_self_loop)
        adj_t = scipy_coo_to_torch_sparse(A_norm, device="cuda")
        deg_features.append(deg)
        adj_torch_list.append(adj_t)
    X_seq = np.stack(deg_features, axis=0)  # (T, N)
    return X_seq, adj_torch_list

def scipy_coo_to_torch_sparse(coo, device=None):
    A = sp.coo_matrix(coo)    # accepts coo/csr/csc/dense
    A = A.tocoo()
    values = A.data.astype(np.float32)
    indices = np.vstack((A.row, A.col)).astype(np.int64)
    i = torch.LongTensor(indices)
    v = torch.FloatTensor(values)
    shape = A.shape
    t = torch.sparse_coo_tensor(i, v, torch.Size(shape)).coalesce()
    if device is not None:
        t = t.to(device)
    return t
def normalize_adj_time(matrix, add_self_loop=True, eps=1e-12):
    A = sp.coo_matrix(matrix).astype(np.float32)
    n = A.shape[0]
    if add_self_loop:
        A = A + sp.eye(n, dtype=np.float32, format='coo')
    A = A.tocoo()
    deg = np.array(A.sum(axis=1)).flatten().astype(np.float32)
    inv_sqrt = 1.0 / np.sqrt(deg + eps)

    rows = A.row
    cols = A.col
    vals = A.data.astype(np.float32) * inv_sqrt[rows] * inv_sqrt[cols]
    A_norm = sp.coo_matrix((vals, (rows, cols)), shape=A.shape)
    return A_norm
