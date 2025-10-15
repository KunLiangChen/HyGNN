import random
from tqdm import tqdm
import yaml
import logging
from functools import partial
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
from torch import optim as optim
import scipy.sparse as sp
import torch.nn.functional as F
import torch_sparse
logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.determinstic = True


def get_current_lr(optimizer):
    return optimizer.state_dict()["param_groups"][0]["lr"]


def create_activation(name):
    if name == "relu":
        return nn.ReLU()
    elif name == "gelu":
        return nn.GELU()
    elif name == "prelu":
        return nn.PReLU()
    elif name is None:
        return nn.Identity()
    elif name == "elu":
        return nn.ELU()
    else:
        raise NotImplementedError(f"{name} is not implemented.")


def create_norm(name):
    if name == "layernorm":
        return nn.LayerNorm
    elif name == "batchnorm":
        return nn.BatchNorm1d
    elif name == "graphnorm":
        return partial(NormLayer, norm_type="groupnorm")
    else:
        return None


def create_optimizer(opt, model, lr, weight_decay, get_num_layer=None, get_layer_scale=None):
    opt_lower = opt.lower()

    parameters = model.parameters()
    opt_args = dict(lr=lr, weight_decay=weight_decay)

    opt_split = opt_lower.split("_")
    opt_lower = opt_split[-1]
    if opt_lower == "adam":
        optimizer = optim.Adam(parameters, **opt_args)
    elif opt_lower == "adamw":
        optimizer = optim.AdamW(parameters, **opt_args)
    elif opt_lower == "adadelta":
        optimizer = optim.Adadelta(parameters, **opt_args)
    elif opt_lower == "radam":
        optimizer = optim.RAdam(parameters, **opt_args)
    elif opt_lower == "sgd":
        opt_args["momentum"] = 0.9
        return optim.SGD(parameters, **opt_args)
    else:
        assert False and "Invalid optimizer"

    return optimizer


def load_best_configs(args, path):
    with open(path, "r") as f:
        configs = yaml.load(f, yaml.FullLoader)

    if args.dataset not in configs:
        logging.info("Best args not found")
        return args

    configs = configs[args.dataset]

    for k, v in configs.items():
        if "lr" in k or "weight_decay" in k:
            v = float(v)
        setattr(args, k, v)
    print("------ Use best configs ------")
    return args


class NormLayer(nn.Module):
    def __init__(self, hidden_dim, norm_type):
        super().__init__()
        if norm_type == "batchnorm":
            self.norm = nn.BatchNorm1d(hidden_dim)
        elif norm_type == "layernorm":
            self.norm = nn.LayerNorm(hidden_dim)
        elif norm_type == "graphnorm":
            self.norm = norm_type
            self.weight = nn.Parameter(torch.ones(hidden_dim))
            self.bias = nn.Parameter(torch.zeros(hidden_dim))

            self.mean_scale = nn.Parameter(torch.ones(hidden_dim))
        else:
            raise NotImplementedError

    def forward(self, graph, x):
        tensor = x
        if self.norm is not None and type(self.norm) != str:
            return self.norm(tensor)
        elif self.norm is None:
            return tensor

        batch_list = graph.batch_num_nodes
        batch_size = len(batch_list)
        batch_list = torch.Tensor(batch_list).long().to(tensor.device)
        batch_index = torch.arange(batch_size).to(tensor.device).repeat_interleave(batch_list)
        batch_index = batch_index.view((-1,) + (1,) * (tensor.dim() - 1)).expand_as(tensor)
        mean = torch.zeros(batch_size, *tensor.shape[1:]).to(tensor.device)
        mean = mean.scatter_add_(0, batch_index, tensor)
        mean = (mean.T / batch_list).T
        mean = mean.repeat_interleave(batch_list, dim=0)

        sub = tensor - mean * self.mean_scale

        std = torch.zeros(batch_size, *tensor.shape[1:]).to(tensor.device)
        std = std.scatter_add_(0, batch_index, sub.pow(2))
        std = ((std.T / batch_list).T + 1e-6).sqrt()
        std = std.repeat_interleave(batch_list, dim=0)
        return self.weight * sub / std + self.bias


def metapath2vec_train(args, model, epoch, device):
    for e in tqdm(range(epoch), desc="Metapath2vec Training"):
        loader = model.loader(batch_size=args.mps_batch_size, shuffle=True)
        optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=args.mps_lr)
        model.to(device)
        model.train()

        total_loss = 0
        for i, (pos_rw, neg_rw) in enumerate(loader):
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
    return model


def normalized_sum(embedding):
    # rw_embedding : num_nodes x num_dim
    # --> result.sum(axis=1) == 1
    return torch.matmul(torch.diag(1 / embedding.sum(axis=1)), embedding)


def normalized_unit_sphere(embedding):
    return torch.matmul(torch.diag(1 / embedding.sum(axis=1) ** 2), embedding)


# Standardize the feature
def standardize(embedding):
    mean = embedding.mean(dim=0).expand_as(embedding)
    std = torch.std(embedding, dim=0).expand_as(embedding)
    embedding = (embedding - mean) / (std + 1e-12)
    return embedding

def get_roc_score(edges_pos, edges_neg, emb):
    if not emb.is_cuda:
        emb = emb.cuda()

    adj_rec = torch.matmul(emb, emb.T)
    preds = adj_rec[edges_pos[:, 0], edges_pos[:, 1]]
    preds_neg = adj_rec[edges_neg[:, 0], edges_neg[:, 1]]
    def sigmoid(x):
        return 1 / (1 + torch.exp(-x))

    preds = sigmoid(preds)
    preds_neg = sigmoid(preds_neg)
    preds_all = torch.cat([preds, preds_neg]).cpu().numpy()
    labels_all = torch.cat([
        torch.ones_like(preds), 
        torch.zeros_like(preds_neg)
    ]).cpu().numpy()
    roc_score = roc_auc_score(labels_all, preds_all)
    ap_score = average_precision_score(labels_all, preds_all)

    return roc_score, ap_score


def contrastNCE(nodes, allEmbeds, allEmbeds2=None):

    if allEmbeds2 is not None:
        pckEmbeds = allEmbeds[nodes]
        pckEmbeds2 = allEmbeds2[nodes]
        scores = torch.log(torch.exp(pckEmbeds * pckEmbeds2).sum(-1)).mean()


    return scores

def info_nce_loss(features1, features2, temperature=0.1):
    """
    Calculates the InfoNCE loss for contrastive learning.
    Args:
        features1 (torch.Tensor): Embeddings from the first view (e.g., anchor/query).
                                 Shape: (batch_size, feature_dim)
        features2 (torch.Tensor): Embeddings from the second view (e.g., positive).
                                 Shape: (batch_size, feature_dim)
        temperature (float): Temperature scaling factor.
    Returns:
        torch.Tensor: The InfoNCE loss.
    """
    # Normalize features to prevent issues with large dot products
    features1 = F.normalize(features1, dim=1)
    features2 = F.normalize(features2, dim=1)

    batch_size = features1.shape[0]
    device = features1.device

    # Calculate cosine similarity
    # logits[i, j] is the similarity between features1[i] and features2[j]
    logits = torch.matmul(features1, features2.T) / temperature

    # Create labels for positive pairs (diagonal elements)
    labels = torch.arange(batch_size, device=device)

    # Calculate cross-entropy loss
    # The loss for features1 as queries and features2 as keys/values
    loss1 = F.cross_entropy(logits, labels)
    # The loss for features2 as queries and features1 as keys/values (symmetric loss)
    loss2 = F.cross_entropy(logits.T, labels)

    return (loss1 + loss2) / 2

def getinput(H):


    (V,E), value = torch_sparse.from_scipy(H)

    return V.cuda(),E.cuda()


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))#numpy转成torch
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def normalise(M):


    d = np.array(M.sum(1))

    di = np.power(d, -1).flatten()
    di[np.isinf(di)] = 0.
    DI = sp.diags(di)  # D inverse i.e. D^{-1}

    return DI.dot(M)


def initialise(X,G):


    G = G.copy()





    N, M = X.shape[0], len(G)
    indptr, indices, data = [0], [], []
    for e, vs in G.items():
        indices += vs 
        data += [1] * len(vs)
        indptr.append(len(indices))
    H = sp.csc_matrix((data, indices, indptr), shape=(N, M), dtype=int).tocsr()  # V x E
    V, E = getinput(H)
    H = sparse_mx_to_torch_sparse_tensor(H).to_dense()
    # f = '/CHGNN/aug/origin'
    # torch.save(H.numpy(),f)
    H = H.bool().cuda()


    return H,V,E

def sample_link_pairs(hypergraph_list, num_pos=1024, num_neg=2048, alpha=0.75, device="cuda"):

    G = hypergraph_list['hypergraph']   
    num_nodes = hypergraph_list['overlappness'].size(0)  

    node2hedges = {i: set() for i in range(num_nodes)}
    for eid, hedge in G.items():
        for n in hedge:
            node2hedges[n].add(eid)


    pos_pairs = []
    hyperedges = list(G.values())
    while len(pos_pairs) < num_pos:
        hedge = random.choice(hyperedges)
        if len(hedge) < 2:
            continue
        u, v = random.sample(hedge, 2)
        pos_pairs.append((u, v))


    degrees = np.array([len(node2hedges[n]) for n in range(num_nodes)], dtype=np.float32)
    probs = degrees ** alpha
    probs = probs / probs.sum()

    neg_pairs = []
    while len(neg_pairs) < num_neg:
        u = np.random.choice(num_nodes, p=probs)
        v = np.random.choice(num_nodes, p=probs)
        if u == v:
            continue

        if node2hedges[u].isdisjoint(node2hedges[v]):
            neg_pairs.append((u, v))

    pos_edges = torch.tensor(pos_pairs, dtype=torch.long, device=device).t()
    neg_edges = torch.tensor(neg_pairs, dtype=torch.long, device=device).t()

    return pos_edges, neg_edges

def debug_sample_quality(hypergraph_list, pos_edges, neg_edges, num_check=10):

    overlappness = hypergraph_list['overlappness']   
    homogeneity  = hypergraph_list['homogeneity']    

    def get_value(mat, u, v):
        if mat.dim() == 2:
            return mat[u, v].item()
        elif mat.dim() == 1:
            return ((mat[u] + mat[v]) / 2.0).item()
        else:
            return float('nan')

    for i in range(min(num_check, pos_edges.size(1))):
        u, v = pos_edges[:, i].tolist()
        ov = get_value(overlappness, u, v)
        hm = get_value(homogeneity, u, v)
        print(f"Pos {i}: ({u}, {v}) | overlappness={ov:.4f}, homogeneity={hm:.4f}")

    for i in range(min(num_check, neg_edges.size(1))):
        u, v = neg_edges[:, i].tolist()
        ov = get_value(overlappness, u, v)
        hm = get_value(homogeneity, u, v)
        print(f"Neg {i}: ({u}, {v}) | overlappness={ov:.4f}, homogeneity={hm:.4f}")
