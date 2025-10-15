import argparse

datasets_args = {
    "austin": {
        "type_num": [7897]
    },
    "sf_la": {
        "type_num": [5695]
    },
    "nyc": {
        "type_num": [9088]
    },
    "tky":{
        "type_num":[8443]
    }
}


def build_args():
    parser = argparse.ArgumentParser(description="GAT")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--true_1_weight", type=float, default=3.0)
    parser.add_argument("--true_2_weight", type=float, default=1.0)
    parser.add_argument("--true_3_weight", type=float, default=0.2)
    parser.add_argument("--true_4_weight", type=float, default=0.1)
    parser.add_argument("--neg_weight", type=float, default=0.1)
    parser.add_argument("--ncearg",type=float,default=0.0)
    parser.add_argument("--file_name", type=str, default='default_res.txt')
    parser.add_argument("--lr", type=float, default=0.03,
                        help="learning rate")
    # parser.add_argument('--emb_dim', type=int, default=32,
    #                 help="POI embedding dimension")
    parser.add_argument('--batch_size', type=int, default=384,
                    help="Batch size for training")
    parser.add_argument('--hidden_dim', type=int, default=128)  # 128
    parser.add_argument('--num_pos_samples', type=int, default=40)
    parser.add_argument('--num_pos_samples_ulu', type=int, default=4)
    parser.add_argument('--neg_sample_size', type=int, default=4)
    parser.add_argument('--walk_len', type=int, default=5)
    parser.add_argument('--num_walks', type=int, default=100)
    parser.add_argument('--walk_len_ulu', type=int, default=5)
    parser.add_argument('--num_walks_ulu', type=int, default=100)
    # from GraphMAE
    parser.add_argument("--num_heads", type=int, default=4,
                        help="number of hidden attention heads")
    parser.add_argument("--num_out_heads", type=int, default=1,
                        help="number of output attention heads")
    parser.add_argument("--num_layers", type=int, default=2,
                        help="number of hidden layers")
    parser.add_argument("--residual", action="store_true", default=False,
                        help="use residual connection")
    parser.add_argument("--feat_drop", type=float, default=0.1,
                        help="input feature dropout")
    parser.add_argument("--attn_drop", type=float, default=0.2,
                        help="attention dropout")
    parser.add_argument("--norm", type=str, default='batchnorm')
    parser.add_argument('--latdim', default=128, type=int, help='embedding size')
    parser.add_argument("--negative_slope", type=float, default=0.2,
                        help="the negative slope of leaky relu for GAT")
    parser.add_argument("--activation", type=str, default="prelu")
    parser.add_argument("--feat_mask_rate", type=str, default="0.5,0.005,0.8",
                        help="""The mask rate. If provide a float like '0.5', mask rate is static over the training. 
                        If provide two number connected by '~' like '0.4~0.9', mask rate is uniformly sampled over the training.
                        If Provide '0.7,-0.1,0.5', mask rate starts from 0.7, ends at 0.5 and reduce 0.1 for each epoch.""")
    parser.add_argument("--replace_rate", type=float, default=0.3,
                        help="The replace rate. The ratio of nodes that is replaced by random nodes.")
    parser.add_argument("--leave_unchanged", type=float, default=0.3,
                        help="The ratio of nodes left unchanged (no mask), but is asked to reconstruct.")

    parser.add_argument("--encoder", type=str, default="han")
    parser.add_argument("--decoder", type=str, default="han")
    parser.add_argument("--loss_fn", type=str, default="sce")
    parser.add_argument("--alpha_l", type=float, default=1, help="pow index for sce loss")
    parser.add_argument("--optimizer", type=str, default="adam")
    parser.add_argument("--scheduler", action="store_true", default=True)
    parser.add_argument("--scheduler_gamma", type=float, default=0.99,
                        help="decay the lr by gamma for ExponentialLR scheduler")

    parser.add_argument('--dataset', type=str, default="nyc")
    parser.add_argument('--ratio', type=int, default=[20, 40, 60])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--mae_epochs', type=int, default=200)

    # The parameters of evaluation
    parser.add_argument('--eva_lr', type=float, default=0.64)  # 0.05
    parser.add_argument('--eva_wd', type=float, default=7, help="weight decay")

    # The parameters of learning process
    parser.add_argument('--patience', type=int,
                        default=50)  # 5. we can change the value. this might impact the performance.
    parser.add_argument('--l2_coef', type=float, default=0)

    # The parameters of metapath2vec
    parser.add_argument("--use_mp2vec_feat_pred", action="store_true", default=False, help="Set to True to use the mp2vec feature regularization.")
    parser.add_argument("--mps_lr", type=float, default=1e-3, help="mp2vec learning rate")
    parser.add_argument('--mps_embedding_dim', type=int, default=128)
    parser.add_argument('--mps_walk_length', type=int, default=10)
    parser.add_argument('--mps_context_size', type=int, default=5)
    parser.add_argument('--mps_walks_per_node', type=int, default=1)
    parser.add_argument('--mps_num_negative_samples', type=int, default=3)
    parser.add_argument('--mps_batch_size', type=int, default=256)
    parser.add_argument('--mps_epoch', type=int, default=20)
    parser.add_argument('--mp2vec_feat_pred_loss_weight', type=float, default=0.1)
    parser.add_argument("--mp2vec_feat_alpha_l", type=float, default=1, help="pow index for sce loss in edge reconstruction")
    parser.add_argument("--mp2vec_feat_drop", type=float, default=.1, help="input feature dropout")
    parser.add_argument('--head', default=4, type=int, help='number of heads in attention')
    # read config
    parser.add_argument("--use_cfg", action="store_true", help="Set to True to read config file")

    # meta-path edge reconstruction
    parser.add_argument("--use_mp_edge_recon", action="store_true", default=True,
                        help="Set to True to use the meta-path edge reconstruction.")
    parser.add_argument('--mp_edge_recon_loss_weight', type=float, default=0.5)
    parser.add_argument("--mp_edge_mask_rate", type=str, default="0.0",
                        help="""The mask rate. If provide a float like '0.5', mask rate is static over the training. 
                        If provide two number connected by '~' like '0.4~0.9', mask rate is uniformly sampled over the training.
                        If Provide '0.7,-0.1,0.5', mask rate starts from 0.7, ends at 0.5 and reduce 0.1 for each epoch.""")
    parser.add_argument("--mp_edge_alpha_l", type=float, default=3, help="pow index for sce loss in edge reconstruction")
    parser.add_argument('--gtw', default=0.1, type=float, help='learning rate')
    parser.add_argument("--task", type=str, default="classification", choices=["classification", "clustering"])

    # Adaptive meta-path fusion parameters
    parser.add_argument("--adaptive_fusion", action="store_true", default=False,
                        help="Enable adaptive meta-path fusion.")
    parser.add_argument("--adaptive_fusion_mode", type=str, default="epoch_mlp", choices=["epoch_mlp", "fixed", "learned"],
                        help="Mode for adaptive fusion weight generation.")
    parser.add_argument("--adaptive_fusion_layers", type=int, default=2,
                        help="Number of layers for the epoch-based MLP for adaptive fusion.")
    parser.add_argument("--adaptive_fusion_hidden_dim", type=int, default=32,
                        help="Hidden dimension for the epoch-based MLP for adaptive fusion.")

    #EXTRA PARAM FOR GFORMER AND PNN
    parser.add_argument('--anchor_set_num', default=32, type=int, help='anchorset_num')
    parser.add_argument('--addRate', default=0.12, type=float, help='ratio of nodes to keep')
    parser.add_argument('--sub', default=0.3, type=float, help='sub maxtrix')
    parser.add_argument('--keepRate', default=0.9, type=float, help='ratio of nodes to keep')
    parser.add_argument('--keepRate2', default=0.9, type=float, help='ratio of nodes to keep')
    parser.add_argument('--ext', default=0.5, type=float, help='learning rate')
    parser.add_argument('--reRate', default=0.8, type=float, help='ratio of nodes to keep')
    # parser.add_argument('--addRate', default=0.01, type=float, help='ratio of nodes to keep')
    parser.add_argument('--addNoise', default=0.01, type=float, help='ratio of nodes to keep')
    parser.add_argument('--gcn_layer', default=3, type=int, help='number of gcn layers')
    parser.add_argument('--ctra', default=0.03, type=float, help='sub maxtrix')
    parser.add_argument('--reg', default=1e-4, type=float, help='weight decay regularizer')
    parser.add_argument('--feature_aug_mask_rate', type=float, default=0.1,
                        help='Rate for feature augmentation masking.')
    parser.add_argument('--loc_num',default=43632,type=int)
    #Param for hyper
    parser.add_argument('--nlayer',default=2,type=int)
    parser.add_argument('--nhead', type=int, default=8, help='number of conv heads')
    parser.add_argument('--nproj', type=int, default=32, help='number of projection')
    parser.add_argument('--tau', type=float, default=0.5, help='tau')
    parser.add_argument('--epcc', type=float, default=0.2, help='epcc')
    parser.add_argument('--epec', type=float, default=0.2, help='epec')
    parser.add_argument('--input-drop', type=float, default=0.6, help='dropout probability for input layer')
    parser.add_argument('--dropout', type=float, default=0.6, help='dropout probability after UniConv layer')
    parser.add_argument('--hyperlr', type=float, default=4e-3, help='learning rate')
    parser.add_argument('--hyperwd', type=float, default=5e-4, help='weight decay')
    parser.add_argument('--cut_off_node', type=float, default=0.8, help='node dropping cut-off probability')
    parser.add_argument('--cut_off_edge', type=float, default=0.8, help='edge perturbation cut-off probability')
    parser.add_argument('--node_dropping_rate', type=float, default=0.2, help='node dropping rate')
    parser.add_argument('--edge_perturbation_rate', type=float, default=0.1, help='edge perturbation rate')
    parser.add_argument('--first-aggregate', type=str, default='mean', help='aggregation for hyperedge h_e: max, sum, mean')
    parser.add_argument('--second-aggregate', type=str, default='sum', help='aggregation for node x_i: max, sum, mean')
    parser.add_argument('--use-norm', action="store_true", help='use norm in the final layer')
    # parser.add_argument('--activation', type=str, default='relu', help='activation layer between UniConvs')
    parser.add_argument('--tempo_lr', type=float, default=3e-3, help='learning rate')
    parser.add_argument('--dy_w', type=float, default=1.0, help='w_crosscl_ne')
    parser.add_argument('--w_hyper', type=float, default=1.0, 
                        help='weight of hypergraph')
    parser.add_argument('--differ', type=float, default=0.02, help='differ of two embeds')
    parser.add_argument('--mend', type=float, default=0.01, help='mend')
    parser.add_argument('--tempreture',type=float,default=2.56)
    parser.add_argument('--allign',type=float,default=0.3)
    args, _ = parser.parse_known_args()
    for key, value in datasets_args[args.dataset].items():
        setattr(args, key, value)
    return args
args = build_args()
