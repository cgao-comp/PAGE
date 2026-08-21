import glob
import os
import time
from typing import Dict, Any, Optional

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from utils.dataloader import FakingRecipe_Dataset, collate_fn_FakeingRecipe
from utils.Trainer import Trainer, Inferencer
from model.FakingRecipe import FakingRecipe_Model


DATASET_MAP = {
    "fakesv": {
        "split_dir": "./data/FakeSV/data-split/",
        "predict_dir": "./predict_result/FakeSV/",
    },
    "fakett": {
        "split_dir": "./data/FakeTT/data-split/",
        "predict_dir": "./predict_result/FakeTT/",
    },
}

COST_SENSITIVE_SPLIT_MAP = {
    "fakesv": {
        "split_dir": "./data/FakeSV/data-split_cost_sensitive/",
        "predict_dir": "./predict_result/FakeSV_cost_sensitive/",
    },
    "fakett": {
        "split_dir": "./data/FakeTT/data-split_cost_sensitive/",
        "predict_dir": "./predict_result/FakeTT_cost_sensitive/",
    },
}


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _pick_best_ckpt(ckp_dir: str) -> Optional[str]:
    """
    默认从 save_param_path 中自动找到最新的 *best*.pt
    """
    patterns = [
        os.path.join(ckp_dir, "*_best_epoch*.pt"),
        os.path.join(ckp_dir, "*best*.pt"),
        os.path.join(ckp_dir, "*.pt"),
    ]
    candidates = []
    for p in patterns:
        candidates.extend(glob.glob(p))
    if not candidates:
        return None
    candidates = sorted(candidates, key=lambda x: os.path.getmtime(x), reverse=True)
    return candidates[0]


class Run:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.dataset = config['dataset'].lower()
        self.mode = config['mode'].lower()
        self.epoches = int(config['epoches'])
        self.batch_size = int(config['batch_size'])
        self.early_stop = int(config['early_stop'])
        self.device = config['device']
        self.num_workers = int(config.get('num_workers', 0))
        self.lr = float(config['lr'])
        self.alpha = float(config.get('alpha', 0.0))
        self.beta = float(config.get('beta', 0.0))
        self.path_ckp = config.get('path_ckp', './checkpoints/')
        self.path_tb = config.get('path_tb', './tensorboard/')
        self.inference_ckp = config.get('inference_ckp', '')

        # RL config dict
        self.rl_cfg = config.get('rl', {})

        # model flags
        self.use_policy_gate = bool(config.get('use_policy_gate', True))
        self.policy_hidden = int(config.get('policy_hidden', 256))
        self.stochastic_train = bool(config.get('stochastic_train', True))

        if self.dataset not in DATASET_MAP:
            raise ValueError(f"Unknown dataset: {self.dataset}, choose from {list(DATASET_MAP.keys())}")

        # cost-sensitive split variant support
        self.split_variant = config.get('split_variant', '')
        if self.split_variant == 'cost_sensitive':
            print(f"[SPLIT] Using cost-sensitive split (70%->40%(7:3)+10%+20%)")

    def get_dataloader(self, data_path: str, shuffle: bool) -> DataLoader:
        dataset = FakingRecipe_Dataset(data_path, self.dataset)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=collate_fn_FakeingRecipe,
            drop_last=False,
        )
        return dataloader

    def build_model(self) -> torch.nn.Module:
        model = FakingRecipe_Model(
            self.dataset,
            use_policy_gate=self.use_policy_gate,
            policy_hidden=self.policy_hidden,
            stochastic_train=self.stochastic_train,
            # 初始值无所谓，Trainer 会在 warmup/RL 阶段自动切换（如果存在该属性）
            soft_fusion_pretrain=True,
        )
        return model

    def main(self):
        if self.split_variant == 'cost_sensitive':
            cfg = COST_SENSITIVE_SPLIT_MAP[self.dataset]
        else:
            cfg = DATASET_MAP[self.dataset]
        split_dir = cfg["split_dir"]
        predict_dir = cfg["predict_dir"]

        # dirs
        save_ckp_dir = os.path.join(self.path_ckp, self.dataset)
        save_tb_dir = os.path.join(self.path_tb, self.dataset)
        _ensure_dir(save_ckp_dir)
        _ensure_dir(save_tb_dir)
        _ensure_dir(predict_dir)

        # model
        self.model = self.build_model()

        if self.mode == 'train':
            train_data_path = os.path.join(split_dir, 'vid_time3_train.txt')
            val_data_path = os.path.join(split_dir, 'vid_time3_val.txt')
            test_data_path = os.path.join(split_dir, 'vid_time3_test.txt')

            t0 = time.time()
            train_loader = self.get_dataloader(train_data_path, shuffle=True)
            val_loader = self.get_dataloader(val_data_path, shuffle=False)
            test_loader = self.get_dataloader(test_data_path, shuffle=False)
            dataloaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}
            print('data load time: %.2f' % (time.time() - t0))

            writer = SummaryWriter(save_tb_dir)

            trainer = Trainer(
                model=self.model,
                device=self.device,
                lr=self.lr,
                dataloaders=dataloaders,
                num_epochs=self.epoches,
                early_stop=self.early_stop,
                save_param_path=save_ckp_dir,
                save_predict_result_path=predict_dir,
                model_name="FakingRecipe",
                writer=writer,
                beta_c=self.alpha,
                beta_n=self.beta,
                config=self.rl_cfg,          # Trainer 会从这里读 rl_*（也支持 args）
                args=self.config.get('_args', None),
                rl_cfg=self.rl_cfg,
            )
            best_ckp = trainer.train()
            print(f"[TRAIN DONE] best_ckp={best_ckp}")

            # evaluate best ckpt on test set
            if best_ckp:
                trainer.test(best_ckp)

        elif self.mode == 'test':
            test_data_path = os.path.join(split_dir, 'vid_time3_test.txt')
            test_loader = self.get_dataloader(test_data_path, shuffle=False)
            dataloaders = {'test': test_loader}

            ckp_path = self.inference_ckp.strip()
            if not ckp_path:
                ckp_path = _pick_best_ckpt(save_ckp_dir)
                if not ckp_path:
                    raise FileNotFoundError(
                        f"No checkpoint found. Provide --inference_ckp or ensure ckpts exist in {save_ckp_dir}"
                    )

            trainer = Trainer(
                model=self.model,
                device=self.device,
                lr=self.lr,
                dataloaders=dataloaders,
                num_epochs=1,
                early_stop=1,
                save_param_path=save_ckp_dir,
                save_predict_result_path=predict_dir,
                model_name="FakingRecipe",
                writer=None,
                beta_c=self.alpha,
                beta_n=self.beta,
                config=self.rl_cfg,
                args=self.config.get('_args', None),
                rl_cfg=self.rl_cfg,
            )
            trainer.test(ckp_path)

        elif self.mode == 'inference_test':
            test_data_path = os.path.join(split_dir, 'vid_time3_test.txt')
            test_loader = self.get_dataloader(test_data_path, shuffle=False)

            ckp_path = self.inference_ckp.strip()
            if not ckp_path:
                ckp_path = _pick_best_ckpt(save_ckp_dir)
                if not ckp_path:
                    raise FileNotFoundError(
                        f"No checkpoint found. Provide --inference_ckp or ensure ckpts exist in {save_ckp_dir}"
                    )

            inferencer = Inferencer(
                model=self.model,
                device=self.device,
                model_name="FakingRecipe",
                dataset=self.dataset,
                dataloader=test_loader,
                save_predict_result_path=predict_dir,
            )
            inferencer.inference(ckp_path)

        else:
            raise ValueError(f"Unknown mode: {self.mode}")
