import itertools
# from functools import partial
import torch
from models.TGCN import DynamicTGCN
from models.han import SemanticAttention
import torch as t
import torch.nn as nn
# import dgl
import scipy.sparse as sp
import numpy as np
from utils.utils import create_norm
from utils.utils import initialise
from models.han import HAN
from models.feature_augmentor import FeatureAugmentor
import torch.nn.functional as F
from models.feature_augmentor import FusionModule
from models.hyview import HypergraphViewGenerator
from models.hhygnn import HHyperGNN

init = nn.init.xavier_uniform_
uniformInit = nn.init.uniform


class PreModel(nn.Module):
    def __init__(
            self,
            args,
            num_metapath: int,
            focused_feature_dim: int,
            homogeneity
    ):
        super(PreModel, self).__init__()
        self.args_inner = args
        self.users = args.type_num[0]
        self.device = args.gpu
        self.w_hyper = args.w_hyper
        self.tempreutre = args.tempreture
        self.dy_w = args.dy_w
        self.differ = args.differ
        self.mend = args.mend
        self.tgcn = DynamicTGCN(num_nodes=self.users, hidden_dim=args.hidden_dim).to(self.device)
        self.uEmbeds = nn.Parameter(init(t.empty(self.users, args.hidden_dim)))
        self.gcnLayers = nn.Sequential(*[GCNLayer() for i in range(args.gcn_layer)])
        self.feature_augmentor = FeatureAugmentor(args)
        self.view_gen1 = HypergraphViewGenerator(self.users, 3)
        self.view_gen2 = HypergraphViewGenerator(self.users, 3)
        self.hyperGNN = HHyperGNN(args, self.users, args.hidden_dim // 8, args.nlayer, args.nhead, args.nproj,
                                  homogeneity, args.tau, args.epcc, args.epec)
        self.gcnLayer = GCNLayer()
        self.num_metapath = num_metapath
        self.focused_feature_dim = focused_feature_dim
        self.hidden_dim = args.hidden_dim
        self.num_layers = args.num_layers
        self.num_heads = args.num_heads
        self.num_out_heads = args.num_out_heads
        self.activation = args.activation
        self.feat_drop = args.feat_drop
        self.attn_drop = args.attn_drop
        self.negative_slope = args.negative_slope
        self.residual = args.residual
        self.norm = args.norm
        self.feat_mask_rate = args.feat_mask_rate
        self.encoder_type = args.encoder
        self.decoder_type = args.decoder
        self.loss_fn = args.loss_fn
        self.enc_dec_input_dim = self.focused_feature_dim
        self.true_1_weight = args.true_1_weight
        self.true_2_weight = args.true_2_weight
        self.true_3_weight = args.true_3_weight
        self.true_4_weight = args.true_4_weight
        self.neg_weight = args.neg_weight
        self.ncearg = args.ncearg
        self.allign = args.allign
        self.neg_sample_size = args.neg_sample_size
        assert self.hidden_dim % self.num_heads == 0
        assert self.hidden_dim % self.num_out_heads == 0
        self.att = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        # num head: encoder
        if self.encoder_type in ("gat", "dotgat", "han"):
            enc_num_hidden = self.hidden_dim // self.num_heads
            enc_nhead = self.num_heads
        else:
            enc_num_hidden = self.hidden_dim
            enc_nhead = 1

        # num head: decoder
        if self.decoder_type in ("gat", "dotgat", "han"):
            dec_num_hidden = self.hidden_dim // self.num_out_heads
            dec_nhead = self.num_out_heads
        else:
            dec_num_hidden = self.hidden_dim
            dec_nhead = 1
        dec_in_dim = self.hidden_dim

        # encoder
        self.encoder = setup_module(
            num_metapath=self.num_metapath,
            m_type=self.encoder_type,
            enc_dec="encoding",
            in_dim=256,
            num_hidden=enc_num_hidden,
            out_dim=enc_num_hidden,
            num_layers=self.num_layers,
            nhead=enc_nhead,
            nhead_out=enc_nhead,
            concat_out=True,
            activation=self.activation,
            dropout=self.feat_drop,
            attn_drop=self.attn_drop,
            negative_slope=self.negative_slope,
            residual=self.residual,
            norm=self.norm,
        )

        # decoder
        self.decoder = setup_module(
            num_metapath=self.num_metapath,
            m_type=self.decoder_type,
            enc_dec="decoding",
            in_dim=dec_in_dim,
            num_hidden=dec_num_hidden,
            out_dim=self.enc_dec_input_dim,
            num_layers=1,
            nhead=enc_nhead,
            nhead_out=dec_nhead,
            activation=self.activation,
            dropout=self.feat_drop,
            attn_drop=self.attn_drop,
            negative_slope=self.negative_slope,
            residual=self.residual,
            norm=self.norm,
            concat_out=True,
        )

        self.__cache_gs = None
        self.gtw = args.gtw
        self.use_mp_edge_recon = args.use_mp_edge_recon
        self.mp_edge_recon_loss_weight = args.mp_edge_recon_loss_weight
        self.mp_edge_mask_rate = args.mp_edge_mask_rate
        self.mp_edge_alpha_l = args.mp_edge_alpha_l
        self.semantic_attention = SemanticAttention(in_size=enc_num_hidden * enc_nhead)
        self.encoder_to_decoder_edge_recon = nn.Linear(dec_in_dim, dec_in_dim, bias=False)
        self.ctra = args.ctra
        self.reg = args.reg
        self.mlps = FusionModule(self.hidden_dim)

    @property
    def output_hidden_dim(self):
        return self.hidden_dim

    def get_mask_rate(self, input_mask_rate, get_min=False, epoch=None):
        try:
            return float(input_mask_rate)
        except ValueError:
            if "~" in input_mask_rate:  # 0.6~0.8 Uniform sample
                mask_rate = [float(i) for i in input_mask_rate.split('~')]
                assert len(mask_rate) == 2
                if get_min:
                    return mask_rate[0]
                else:
                    return torch.empty(1).uniform_(mask_rate[0], mask_rate[1]).item()
            elif "," in input_mask_rate:  # 0.6,-0.1,0.4 stepwise increment/decrement
                mask_rate = [float(i) for i in input_mask_rate.split(',')]
                assert len(mask_rate) == 3
                start = mask_rate[0]
                step = mask_rate[1]
                end = mask_rate[2]
                if get_min:
                    return min(start, end)
                else:
                    cur_mask_rate = start + epoch * step
                    if cur_mask_rate < min(start, end) or cur_mask_rate > max(start, end):
                        return end
                    return cur_mask_rate
            else:
                raise NotImplementedError

    # models/edcoder.py

    def forward(self, feats, mps, X_seq, A_seq,
                train_edge_false_index, train_edge_f_index, train_edge_ulu_index, train_edge_ullu_index,
                train_edge_hyber_index, train_edge_hyber_false_index,
                **kwargs):

        origin_feat = feats[0]

        loss = 0.

        if self.use_mp_edge_recon:
            edge_recon_loss = self.mask_mp_edge_reconstruction(
                origin_feat, mps, X_seq, A_seq, train_edge_false_index,
                train_edge_f_index,
                train_edge_ulu_index, train_edge_ullu_index,
                train_edge_hyber_index, train_edge_hyber_false_index,
                kwargs.get("epoch", None)
            )
            loss += self.mp_edge_recon_loss_weight * edge_recon_loss

        return loss, loss.item()

    def affinity(self, inputs1, inputs2):
        # element-wise production
        # 1-D tensor of shape (batch_size, )
        result = torch.sum(inputs1 * inputs2, dim=1)
        return result

    def neg_cost(self, inputs1, neg_samples):
        # return torch.sum(inputs1 * neg_samples, dim=1)  # (batch_size,)
        # neg sample size: (batch_size, num_neg_samples, input_dim)
        # (batch_size, 1, input_dim)
        inputs1_reshaped = torch.unsqueeze(inputs1, dim=1)
        # tensor of shape (batch_size, 1, num_neg_samples)
        neg_aff = torch.matmul(inputs1_reshaped, torch.transpose(neg_samples, 1, 2))
        # squeeze
        neg_aff = torch.squeeze(neg_aff)
        return neg_aff

    def neg_cost_t(self, inputs1, neg_samples):
        # inputs1: (batch_size, D)
        # neg_samples: (batch_size, D)
        return torch.sum(inputs1 * neg_samples, dim=1)  # (batch_size,)

    def train_embeds(self, sub, cmp, encoderAdj):
        embeds = self.uEmbeds
        embedsLst = [embeds]
        cList = [embeds, self.gtw * embeds]
        subList = [embeds, self.gtw * embeds]
        for i, gcn in enumerate(self.gcnLayers):
            embeds = gcn(encoderAdj, embedsLst[-1])
            embeds2 = gcn(sub, embedsLst[-1])
            embeds3 = gcn(cmp, embedsLst[-1])
            subList.append(embeds2)
            embedsLst.append(embeds)
            cList.append(embeds3)
        embeds = sum(embedsLst)
        cList = sum(cList)
        subList = sum(subList)
        return embeds, cList, subList

    def loss_link_prediction(self, Z, pos_edges, neg_edges):
        pos_scores = (Z[pos_edges[0]] * Z[pos_edges[1]]).sum(dim=1)
        neg_scores = (Z[neg_edges[0]] * Z[neg_edges[1]]).sum(dim=1)

        # BCE Loss
        pos_loss = F.binary_cross_entropy_with_logits(pos_scores, torch.ones_like(pos_scores))
        neg_loss = F.binary_cross_entropy_with_logits(neg_scores, torch.zeros_like(neg_scores))

        return pos_loss + neg_loss

    def hyper_train(self, X, G, overlappness, train_edge_hyber_index, train_edge_hyber_false_index):
        H, V, E = initialise(X, G)
        edge_index = torch.cat((V.view(1, -1), E.view(1, -1)), dim=0).to(self.device)
        sample1, edge_index1 = self.view_gen1(X, edge_index, overlappness, self.args_inner)
        Z = self.hyperGNN(X, edge_index1[0], edge_index1[1])
        loss_lp = self.hyperGNN.loss_lp_triplet(Z, train_edge_hyber_index, train_edge_hyber_false_index)
        loss = loss_lp
        return loss, Z

    def multi_mix(self, subs, cmps, encoders, hyper, emb_t, feat, train_edge_hyper_index, train_edge_hyper_false_index,
                  epoch=None):
        semantic_embeddings_sub, semantic_embeddings_cmp, semantic_embeddings, semantic_embeddings_time \
            = [], [], [], []

        for i in range(len(subs)):
            embeds, sub_embeds, cmp_embeds = self.train_embeds(subs[i], cmps[i], encoders[i])
            semantic_embeddings.append(embeds)
            semantic_embeddings_sub.append(sub_embeds)
            semantic_embeddings_cmp.append(cmp_embeds)
            semantic_embeddings_time.append(embeds)
        loss, Z = self.hyper_train(feat, hyper['hypergraph'], hyper['overlappness'], train_edge_hyper_index,
                                   train_edge_hyper_false_index)
        semantic_embeddings.append(Z)
        semantic_embeddings_sub.append(Z)
        semantic_embeddings_cmp.append(Z)
        semantic_embeddings_sub.append(Z)
        semantic_embeddings_time.append(emb_t)
        semantic_embeddings = torch.stack(semantic_embeddings, dim=1)  # (N, M, D * K)
        semantic_embeddings_sub = torch.stack(semantic_embeddings_sub, dim=1)
        semantic_embeddings_cmp = torch.stack(semantic_embeddings_cmp, dim=1)
        semantic_embeddings_time = torch.stack(semantic_embeddings_time, dim=1)
        out1, att_mp = self.semantic_attention(semantic_embeddings)  # (N, D * K)
        out2, att_mp2 = self.semantic_attention(semantic_embeddings_sub)
        out3, att_mp3 = self.semantic_attention(semantic_embeddings_cmp)
        emb_t, att_mp4 = self.semantic_attention(semantic_embeddings_time)

        outs, attmps = [], []
        outs.append(out1)
        outs.append(out2)
        outs.append(out3)

        attmps.append(att_mp)
        attmps.append(att_mp2)
        attmps.append(att_mp3)
        return outs, attmps, loss, emb_t

    def calcRegLoss(self):
        ret = 0
        for W in self.parameters():
            ret += W.norm(2).square()
        return ret

    def scipy_coo_to_torch_sparse(self, coo, device=None):
        A = sp.coo_matrix(coo)  # accepts coo/csr/csc/dense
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

    def dynamic_train(self, X_seq, A_seq):
        out_emb, all_embs = self.tgcn(torch.from_numpy(X_seq).to(self.device), A_seq)
        out_emb = all_embs
        if isinstance(out_emb, list):
            out_emb = torch.stack(out_emb, dim=0)  # (T, N, D)
        out_emb = out_emb.permute(1, 0, 2)  # (N, T, D)
        out_emb = out_emb.mean(dim=1)
        return out_emb, all_embs

    def contrastive_guidance_loss(self, h1, h2, temperature):
        h1 = F.normalize(h1, dim=-1)
        h2 = F.normalize(h2, dim=-1)

        sim_matrix = torch.matmul(h1, h2.T) / temperature

        labels = torch.arange(h1.size(0)).to(h1.device)

        loss12 = F.cross_entropy(sim_matrix, labels)

        loss21 = F.cross_entropy(sim_matrix.T, labels)

        return (loss12 + loss21) / 2

    def decorrelation_loss(self, out1, emb_t):
        N, D = out1.shape
        out1 = out1 - out1.mean(dim=0, keepdim=True)
        emb_t = emb_t - emb_t.mean(dim=0, keepdim=True)

        cov = (out1.T @ emb_t) / (N - 1)  # [D, D]
        loss = torch.norm(cov, p='fro') ** 2  # Frobenius norm
        return loss / (D * D)

    def mutual_info_contrastive_loss(self, out1, emb_t, beta, gamma, tem):
        guide_loss = self.contrastive_guidance_loss(out1, emb_t, tem)
        decor_loss = self.decorrelation_loss(out1, emb_t)
        return beta * guide_loss + gamma * decor_loss

    def contrastive_time_loss(self, pos_sim, neg_sims, temperature=0.5):
        pos_exp = torch.exp(pos_sim / temperature)  # [B]
        neg_exp = torch.exp(neg_sims / temperature)  # [B, K]
        denom = neg_exp.sum(dim=1) + pos_exp  # [B]
        loss = -torch.log(pos_exp / denom)  # [B]
        return loss.mean()

    def dynamic_pattern_loss(self, all_embs, pos_index, neg_index, margin=1.0, alpha=0.5):
        if isinstance(all_embs, list):
            all_embs = torch.stack(all_embs, dim=0)  # (T, N, D)
        all_embs = all_embs.permute(1, 0, 2)  # (N, T, D)

        def get_pairs(index):
            if index.dim() == 1:
                src = torch.arange(index.shape[0], device=all_embs.device)
                dst = index
            else:
                src = torch.arange(index.shape[0], device=all_embs.device).unsqueeze(1).expand_as(index).reshape(-1)
                dst = index.reshape(-1)
            return src, dst

        src, dst = get_pairs(pos_index)
        hi, hj = all_embs[src], all_embs[dst]  # (num_pos, T, D)

        pos_dist_pos = (hi - hj).norm(dim=2).mean(dim=1) ** 2

        diff_hi, diff_hj = hi[:, 1:] - hi[:, :-1], hj[:, 1:] - hj[:, :-1]
        pos_dist_trend = (diff_hi - diff_hj).norm(dim=2).mean(dim=1) ** 2

        pos_loss = alpha * pos_dist_pos.mean() + (1 - alpha) * pos_dist_trend.mean()
        src_n, dst_n = get_pairs(neg_index)
        hi_n, hk = all_embs[src_n], all_embs[dst_n]

        neg_dist = (hi_n - hk).norm(dim=2).mean(dim=1)
        neg_loss = torch.clamp(margin - neg_dist, min=0) ** 2
        neg_loss = neg_loss.mean()

        return pos_loss + neg_loss

    def mask_mp_edge_reconstruction(self, feat, mps, X_seq, A_seq, train_edge_false_index, train_edge_f_index,
                                    train_edge_ulu_index, train_edge_ullu_index, train_edge_hyber_index,
                                    train_edge_hyber_false_index, epoch=None):
        encoders, decoders, subs, cmps = [], [], [], []
        for i in range(len(mps)):
            if i != 0:
                encoderAdj = decoderAdj = mps[i]
                sub = cmp = mps[i]
                encoders.append(encoderAdj)
                decoders.append(decoderAdj)
                subs.append(sub)
                cmps.append(cmp)
        emb_t, all_embs = self.dynamic_train(X_seq, A_seq)
        feat_recons, _, loss_hyper, emb_t = self.multi_mix(subs, cmps, encoders, mps[0], emb_t,feat, train_edge_hyber_index,
                                                           train_edge_hyber_false_index, epoch=epoch)
        feat_recon = feat_recons[1]  # Use the main fused embedding for the first set of BCE losses
        neg_samples_list = []
        for i in range(self.neg_sample_size):
            neg_samples_list.append(feat_recon[train_edge_false_index[:, i]])
        neg_samples = torch.stack(neg_samples_list, dim=1)
        neg_af = self.neg_cost(feat_recon, neg_samples)
        input_u_1 = feat_recon[train_edge_f_index]
        af1 = self.affinity(feat_recon, input_u_1)
        del input_u_1
        input_u3 = feat_recon[train_edge_ulu_index]
        af2 = self.affinity(feat_recon, input_u3)
        del input_u3
        input_u4 = feat_recon[train_edge_ullu_index]
        af3 = self.affinity(feat_recon, input_u4)
        del input_u4
        true_1_xent = torch.binary_cross_entropy_with_logits(input=af1, target=torch.ones_like(af1))
        true_2_xent = torch.binary_cross_entropy_with_logits(input=af2, target=torch.ones_like(af2))
        true_3_xent = torch.binary_cross_entropy_with_logits(input=af3, target=torch.ones_like(af3))
        neg_xent = torch.binary_cross_entropy_with_logits(input=neg_af, target=torch.zeros_like(neg_af))
        loss = self.true_1_weight * torch.mean(true_1_xent) + self.neg_weight * torch.mean(neg_xent) + (
                self.true_3_weight * torch.mean(true_2_xent) + self.true_4_weight * torch.mean(
            true_3_xent)) * self.allign
        feat_recon = feat_recons[0]
        input_u_1 = feat_recon[train_edge_f_index]

        af1 = self.affinity(feat_recon, input_u_1)
        del input_u_1
        input_u3 = feat_recon[train_edge_ulu_index]
        af2 = self.affinity(feat_recon, input_u3)
        del input_u3
        input_u4 = feat_recon[train_edge_ullu_index]
        af3 = self.affinity(feat_recon, input_u4)
        del input_u4
        true_1_xent = torch.binary_cross_entropy_with_logits(input=af1, target=torch.ones_like(af1))
        true_2_xent = torch.binary_cross_entropy_with_logits(input=af2, target=torch.ones_like(af2))
        true_3_xent = torch.binary_cross_entropy_with_logits(input=af3, target=torch.ones_like(af3))
        loss += self.true_1_weight * torch.mean(true_1_xent) * \
                +(self.true_3_weight * torch.mean(true_2_xent) + self.true_4_weight * torch.mean(
                    true_3_xent)) * self.allign
        input_u_1 = emb_t[train_edge_f_index]
        af1 = self.affinity(emb_t, input_u_1)
        del input_u_1
        true_1_xent = torch.binary_cross_entropy_with_logits(input=af1, target=torch.ones_like(af1))
        neg_samples = emb_t[train_edge_f_index]
        neg_af = self.neg_cost_t(emb_t, neg_samples)
        neg_xent = torch.binary_cross_entropy_with_logits(input=neg_af, target=torch.zeros_like(neg_af))
        loss += (self.true_1_weight * torch.mean(true_1_xent) + self.neg_weight * torch.mean(neg_xent)) * self.dy_w
        loss += self.mutual_info_contrastive_loss(feat_recons[2], emb_t, self.mend, self.differ, self.tempreutre)
        loss += self.w_hyper * loss_hyper
        loss += self.calcRegLoss() * self.reg
        return loss

    def get_embeds(self, subs, cmps, encoders, feat, X_seq, A_seq, *varg):
        # return self.dynamic_train(X_seq,A_seq)
        H, V, E = initialise(self.uEmbeds, subs[0]['hypergraph'])
        semantic_embeddings_sub, semantic_embeddings_cmp, semantic_embeddings, time \
            = [], [], [], []
        emb_t, _ = self.dynamic_train(X_seq, A_seq)
        for i in range(len(subs)):
            if i != 0:
                embeds, sub_embeds, cmp_embeds = self.train_embeds(subs[i], cmps[i], encoders[i])
                semantic_embeddings.append(embeds)
                semantic_embeddings_sub.append(sub_embeds)
                semantic_embeddings_cmp.append(cmp_embeds)
                time.append(embeds)
        edge_index = torch.cat((V.view(1, -1), E.view(1, -1)), dim=0).to(self.device)
        Z = self.hyperGNN(feat, edge_index[0], edge_index[1])
        semantic_embeddings.append(Z)
        semantic_embeddings_sub.append(Z)
        semantic_embeddings_cmp.append(Z)
        semantic_embeddings = torch.stack(semantic_embeddings, dim=1)  # (N, M, D * K)
        semantic_embeddings_sub = torch.stack(semantic_embeddings_sub, dim=1)
        semantic_embeddings_cmp = torch.stack(semantic_embeddings_cmp, dim=1)
        time.append(emb_t)
        time = torch.stack(time, dim=1)
        out1, att_mp = self.semantic_attention(semantic_embeddings)  # (N, D * K)
        out2, att_mp2 = self.semantic_attention(semantic_embeddings_sub)
        out3, att_mp3 = self.semantic_attention(semantic_embeddings_cmp)
        emb_t, att_mp4 = self.semantic_attention(time)
        h = self.mlps(out1, emb_t)
        outs, attmps = [], []
        outs.append(h)
        outs.append(emb_t)
        outs.append(out1)
        attmps.append(att_mp)
        attmps.append(att_mp2)
        attmps.append(att_mp3)
        return outs, attmps

    @property
    def enc_params(self):
        return self.encoder.parameters()

    @property
    def dec_params(self):
        return itertools.chain(*[self.encoder_to_decoder.parameters(), self.decoder.parameters()])


def setup_module(m_type, num_metapath, enc_dec, in_dim, num_hidden, out_dim, num_layers, dropout, activation, residual,
                 norm, nhead, nhead_out, attn_drop, negative_slope=0.2, concat_out=True) -> nn.Module:
    if m_type == "han":
        mod = HAN(
            num_metapath=num_metapath,
            in_dim=in_dim,
            num_hidden=num_hidden,
            out_dim=out_dim,
            num_layers=num_layers,
            nhead=nhead,
            nhead_out=nhead_out,
            concat_out=concat_out,
            activation=activation,
            feat_drop=dropout,
            attn_drop=attn_drop,
            negative_slope=negative_slope,
            residual=residual,
            norm=create_norm(norm),
            encoding=(enc_dec == "encoding"),
        )
    else:
        raise NotImplementedError

    return mod


class GCNLayer(nn.Module):
    def __init__(self):
        super(GCNLayer, self).__init__()

    def forward(self, adj, embeds):
        return torch.spmm(adj, embeds)
