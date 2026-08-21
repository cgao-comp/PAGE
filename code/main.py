import argparse
import os
import random
import warnings

import numpy as np
import torch

from run import Run


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FakingRecipe Runner (baseline + RL gate)")
    # ---- core ----
    parser.add_argument('--dataset', default='fakett', choices=['fakett', 'fakesv'], help='dataset name')
    parser.add_argument('--mode', default='train', choices=['train', 'test', 'inference_test'],
                        help='train / test / inference_test')
    parser.add_argument('--epoches', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--early_stop', type=int, default=5)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--gpu', default='0', help='CUDA_VISIBLE_DEVICES, e.g. "0" or "0,1"')

    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--alpha', type=float, default=0.01, help='aux loss weight beta_c (content)')
    parser.add_argument('--beta', type=float, default=0.01, help='aux loss weight beta_n (narrative)')

    parser.add_argument('--inference_ckp', default='', help='checkpoint path for test/inference_test')
    parser.add_argument('--path_ckp', default='./checkpoints/')
    parser.add_argument('--path_tb', default='./tensorboard/')

    parser.add_argument('--best_metric', default='acc', choices=['acc', 'f1', 'auc', 'precision', 'recall'],
                        help='metric to select best checkpoint (default: acc)')

    # ---- model gate ----
    parser.add_argument('--use_policy_gate', action='store_true',
                        help='enable PolicyGateModule in model (required for RL)')
    parser.add_argument('--policy_hidden', type=int, default=256, help='hidden size for policy gate')
    parser.add_argument('--stochastic_train', type=int, default=1,
                        help='1: sample actions in train; 0: deterministic actions in train')

    # ---- RL config ----
    parser.add_argument('--rl_enabled', action='store_true', help='enable RL loss in Trainer')
    parser.add_argument('--rl_method', default='ppo', choices=['reinforce', 'ppo'],
                        help='policy optimization method')
    parser.add_argument('--rl_warmup_epochs', type=int, default=0,
                        help='epochs of pure supervised warmup before enabling RL')
    parser.add_argument('--rl_policy_loss_weight', type=float, default=1.0,
                        help='weight for policy loss added into total loss')
    parser.add_argument('--rl_entropy_coef', type=float, default=0.01, help='entropy bonus coef (eta)')
    parser.add_argument('--rl_baseline_momentum', type=float, default=0.9, help='moving average baseline momentum')

    # PPO
    parser.add_argument('--rl_clip_range', type=float, default=0.2, help='PPO clip range')

    # reward terms
    parser.add_argument('--rl_reward_gamma_faith', type=float, default=0.1, help='faithfulness reward weight')
    parser.add_argument('--rl_reward_beta_reg', type=float, default=0.05, help='gate regularization weight')
    parser.add_argument('--rl_reward_mode', default='robust', choices=['robust', 'efficient'],
                        help='robust: penalize extreme gate; efficient: encourage extreme gate')

    # ablations / knobs
    parser.add_argument('--rl_freeze_backbone', action='store_true',
                        help='freeze backbone, train policy gate only (ablation)')
    parser.add_argument('--rl_warmup_soft_fusion', action='store_true',
                        help='during warmup, force model.soft_fusion_pretrain=True (reduce variance)')
    parser.add_argument('--rl_log_action_hist', action='store_true', help='log action histogram to tensorboard')

    # ---- analysis / dump ----
    parser.add_argument('--dump_policy_csv',action='store_true',help='dump per-sample action_prob to csv during test/inference')

    # ---- data split variant ----
    parser.add_argument('--split_variant', default='', choices=['', 'cost_sensitive'],
                        help='data split variant: empty=original, cost_sensitive=cost-sensitive 70%%->40%%(7:3)+10%%+20%%')

    return parser


def main():
    warnings.filterwarnings("ignore")
    parser = build_parser()
    args = parser.parse_args()

    # CUDA selection
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'

    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # unified config
    config = {
        'dataset': args.dataset,
        'mode': args.mode,
        'epoches': args.epoches,
        'batch_size': args.batch_size,
        'early_stop': args.early_stop,
        'device': device,
        'num_workers': args.num_workers,
        'lr': args.lr,
        'alpha': args.alpha,
        'beta': args.beta,
        'inference_ckp': args.inference_ckp,
        'path_ckp': args.path_ckp,
        'path_tb': args.path_tb,

        'best_metric': args.best_metric,

        # model flags
        'use_policy_gate': bool(args.use_policy_gate),
        'policy_hidden': int(args.policy_hidden),
        'stochastic_train': bool(int(args.stochastic_train)),
        # analysis
        'dump_policy_csv': bool(args.dump_policy_csv),
        # data split
        'split_variant': args.split_variant,
    }

    # RL config in config['rl'] so Trainer can consume it
    config['rl'] = {
        'rl_enabled': bool(args.rl_enabled),
        'rl_method': args.rl_method,
        'rl_warmup_epochs': int(args.rl_warmup_epochs),
        'rl_policy_loss_weight': float(args.rl_policy_loss_weight),
        'rl_entropy_coef': float(args.rl_entropy_coef),
        'rl_baseline_momentum': float(args.rl_baseline_momentum),
        'rl_clip_range': float(args.rl_clip_range),

        'rl_reward_gamma_faith': float(args.rl_reward_gamma_faith),
        'rl_reward_beta_reg': float(args.rl_reward_beta_reg),
        'rl_reward_mode': args.rl_reward_mode,

        'rl_freeze_backbone': bool(args.rl_freeze_backbone),
        'rl_warmup_soft_fusion': bool(args.rl_warmup_soft_fusion),
        'rl_log_action_hist': bool(args.rl_log_action_hist),
    }

    # keep args for Trainer auto-reading if needed
    config['_args'] = args

    print("========== RUN ARGS ==========")
    print(args)
    print("========== RUN CONFIG ==========")
    print({k: v for k, v in config.items() if k != '_args'})

    Run(config=config).main()


if __name__ == '__main__':
    main()
