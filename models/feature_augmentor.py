import torch
import torch.nn as nn

class FeatureAugmentor(nn.Module):
    def __init__(self, args):
        super(FeatureAugmentor, self).__init__()
        self.args = args
        self.feature_aug_mask_rate = getattr(args, 'feature_aug_mask_rate', 0.0)

    def forward(self, embeddings):
        if not self.training or self.feature_aug_mask_rate == 0.0:
            return embeddings
        mask = torch.bernoulli(torch.full_like(embeddings, 1.0 - self.feature_aug_mask_rate)).to(embeddings.device)
        
        augmented_embeddings = embeddings * mask
        return augmented_embeddings

import torch
import torch.nn as nn
import torch.nn.functional as F

class FusionModule(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1, proj_dim=None):
        super().__init__()
        proj_dim = proj_dim or hidden_dim
        # projection heads ->
        self.proj1 = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
            nn.LayerNorm(proj_dim),
            nn.Dropout(dropout)
        )
        self.proj2 = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
            nn.LayerNorm(proj_dim),
            nn.Dropout(dropout)
        )

        # small cross-attention (query from main channel out1; keys/vals from emb_t)
        self.q_proj = nn.Linear(proj_dim, proj_dim)
        self.k_proj = nn.Linear(proj_dim, proj_dim)
        self.v_proj = nn.Linear(proj_dim, proj_dim)
        self.scale = proj_dim ** -0.5

        # fusion MLP + residual path
        self.fusion_mlp = nn.Sequential(
            nn.Linear(proj_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # learnable gating scalar per-dimension
        self.gate = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.Sigmoid()
        )

        # final layer norm for stability
        self.out_ln = nn.LayerNorm(hidden_dim)

        # optional small predictor (BYOL style) to avoid collapse when using alignment loss
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim)
        )

    def forward(self, out1, emb_t, return_proj=False):
        """
        out1, emb_t: [N, D]
        returns fused [N, D]
        """
        # project
        p1 = self.proj1(out1)  # [N, P]
        p2 = self.proj2(emb_t)  # [N, P]

        # cross-attention (one-head, lightweight)
        q = self.q_proj(p1)  # [N, P]
        k = self.k_proj(p2)
        v = self.v_proj(p2)
        attn = torch.softmax(torch.matmul(q, k.T) * self.scale, dim=-1)  # [N, N]
        attn_out = torch.matmul(attn, v)  # [N, P]

        # gated residual in projection space
        gate = self.gate(torch.cat([p1, p2], dim=-1))  # [N, P]
        p_res = p1 + gate * attn_out  # [N, P]

        # prepare fused MLP input (use detached p2 optionally to control gradient flow)
        fused = self.fusion_mlp(torch.cat([p_res, p2], dim=-1))  # [N, D]
        out = self.out_ln(out1 + fused)  # residual combine in original D

        # predictor output for BYOL-style losses (if needed)
        pred = self.predictor(p1)

        if return_proj:
            # return also projection vectors for contrastive/alignment losses
            return out, p1, p2, pred
        return out

class FusionModuleWithActivity(FusionModule):
    def __init__(self, hidden_dim, dropout=0.1, proj_dim=None, activity_dim=1):
        super().__init__(hidden_dim, dropout, proj_dim)
        P = proj_dim or hidden_dim
        # replace gate to accept activity
        self.gate = nn.Sequential(
            nn.Linear(P * 2 + activity_dim, P),
            nn.Sigmoid()
        )

    def forward(self, out1, emb_t, activity_feat=None, return_proj=False):
        # activity_feat: [N, activity_dim], already normalized (e.g., log+minmax)
        p1 = self.proj1(out1)
        p2 = self.proj2(emb_t)

        q = self.q_proj(p1)
        k = self.k_proj(p2)
        v = self.v_proj(p2)
        attn = torch.softmax(torch.matmul(q, k.T) * self.scale, dim=-1)
        attn_out = torch.matmul(attn, v)

        if activity_feat is None:
            # zeros if not provided
            activity_feat = torch.zeros(p1.size(0), 1, device=p1.device)

        gate_input = torch.cat([p1, p2, activity_feat], dim=-1)  # [N, 2P+act]
        gate = self.gate(gate_input)  # [N, P]
        p_res = p1 + gate * attn_out

        fused = self.fusion_mlp(torch.cat([p_res, p2], dim=-1))
        out = self.out_ln(out1 + fused)
        pred = self.predictor(p1)
        if return_proj:
            return out, p1, p2, pred
        return out
