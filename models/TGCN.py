import torch
import torch.nn as nn
class LightGCNLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, adj, embeds):
        # adj: torch.sparse_coo_tensor (N x N)
        # embeds: (N, dim)
        if embeds.dim() == 2:
            return torch.sparse.mm(adj, embeds)
        else:
            raise ValueError("embeds must be 2D tensor (no batch)")


class TGCNCell(nn.Module):
    def __init__(self, num_nodes: int, hidden_dim: int):
        super().__init__()
        self._input_dim = num_nodes
        self._hidden_dim = hidden_dim
        self.graph_conv = LightGCNLayer()
        self.W_r = nn.Linear(hidden_dim, hidden_dim)
        self.W_u = nn.Linear(hidden_dim, hidden_dim)
        self.W_c = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, inputs, hidden_state, adj):
        # inputs: (num_nodes,) or (num_nodes, input_dim)
        # hidden_state: (num_nodes, hidden_dim)
        num_nodes = self._input_dim
        if inputs.dim() == 1:
            # (num_nodes,) -> (num_nodes, hidden_dim) (scalar特征复制)
            x = inputs.unsqueeze(-1).repeat(1, self._hidden_dim)
        else:
            x = inputs  # (num_nodes, hidden_dim) or (num_nodes, input_dim)
        h = hidden_state  # (num_nodes, hidden_dim)

        # 图卷积
        x_gcn = self.graph_conv(adj, x)
        h_gcn = self.graph_conv(adj, h)

        r = torch.sigmoid(self.W_r(h_gcn))
        u = torch.sigmoid(self.W_u(h_gcn))
        c = torch.tanh(self.W_c(x_gcn + r * h_gcn))
        new_h = u * h_gcn + (1 - u) * c

        # 返回 (num_nodes, hidden_dim)
        return new_h, new_h


class DynamicTGCN(nn.Module):
    def __init__(self, num_nodes: int, hidden_dim: int):
        super().__init__()
        self._input_dim = num_nodes
        self._hidden_dim = hidden_dim
        self.tgcn_cell = TGCNCell(num_nodes, hidden_dim)

    def forward(self, inputs, adj_list):
        # inputs: (seq_len, num_nodes)
        # adj_list: list of length seq_len, each is torch.sparse_coo_tensor (N x N)
        seq_len, num_nodes = inputs.shape
        # print(num_nodes)
        # print(self._input_dim)
        assert num_nodes == self._input_dim
        hidden_state = torch.zeros(num_nodes, self._hidden_dim, device=inputs.device, dtype=inputs.dtype)
        output = None
        outputs= []
        for t in range(seq_len):
            adj = adj_list[t]
            output, hidden_state = self.tgcn_cell(inputs[t, :], hidden_state, adj)
            outputs.append(output)
        # output: (num_nodes, hidden_dim) for最后一个时间片
        return output,outputs