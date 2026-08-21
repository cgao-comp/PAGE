import os
import time
import copy
from typing import Any, Dict, Optional, Tuple, Union, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from utils.metrics import metrics, get_confusionmatrix_fnd


def _to_device(x: Any, device: torch.device):
    """Move tensors (and nested structures) to device; keep non-tensors unchanged."""
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        t = [_to_device(v, device) for v in x]
        return type(x)(t)
    return x


class Trainer:
    """
    ✅ RL 训练增强版 Trainer（REINFORCE / PPO-lite），支持：
    - 从 args / config / rl_cfg / kwargs 自动读取 RL 超参
    - warmup -> RL 两阶段训练（warmup 期间可选软融合/确定性策略）
    - PPO clipped surrogate（PPO-lite：old_log_prob 使用 detach 快照）
    ✅ best checkpoint 监控指标可配置：best_metric = 'acc' / 'f1' / 'auc' ...

    ✅ 重要修复：
    - --rl_freeze_backbone 不再“全程冻结”，而是：
      warmup(训全模型) -> warmup结束后才切换为只训policy_gate
    """

    def __init__(
        self,
        model: nn.Module,
        device: Union[str, torch.device] = "cuda",
        lr: float = 1e-4,
        dataloaders: Optional[Dict[str, Any]] = None,
        num_epochs: Optional[int] = None,
        epoches: Optional[int] = None,
        early_stop: int = 5,
        save_param_path: str = "./checkpoint/",
        save_predict_result_path: str = "./predict_result/",
        model_name: str = "FakingRecipe",
        writer=None,
        beta_c: float = 0.0,
        beta_n: float = 0.0,
        scheduler_option: bool = False,
        save_threshold: float = 0.0,
        start_epoch: int = 0,
        config: Optional[Dict[str, Any]] = None,
        args: Optional[Any] = None,
        rl_cfg: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        self.model = model
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.dataloaders = dataloaders or {}
        if num_epochs is None:
            num_epochs = epoches if epoches is not None else 30
        self.num_epochs = int(num_epochs)
        self.early_stop = int(early_stop)
        self.model_name = model_name
        self.writer = writer
        self.beta_c = float(beta_c)
        self.beta_n = float(beta_n)
        self.scheduler_option = bool(scheduler_option)
        self.save_threshold = float(save_threshold)
        self.start_epoch = int(start_epoch)

        self.config = config or {}
        self.args = args
        cfg_rl = None
        if isinstance(self.config, dict):
            cfg_rl = self.config.get("rl", None)
        self.rl_cfg = rl_cfg or cfg_rl or {}

        os.makedirs(save_param_path, exist_ok=True)
        os.makedirs(save_predict_result_path, exist_ok=True)
        self.save_param_path = save_param_path
        self.save_predict_result_path = save_predict_result_path

        self.lr = float(lr)
        self.CEloss = nn.CrossEntropyLoss()

        def cfg_get(key: str, default):
            if key in kwargs:
                return kwargs[key]
            if isinstance(self.rl_cfg, dict) and key in self.rl_cfg:
                return self.rl_cfg[key]
            if isinstance(self.config, dict) and key in self.config:
                return self.config[key]
            if self.args is not None and hasattr(self.args, key):
                return getattr(self.args, key)
            return default

        # ✅ best metric
        self.best_metric_name = str(cfg_get("best_metric", "acc")).lower()

        # ===== RL hyperparams =====
        self.rl_enabled = bool(cfg_get("rl_enabled", False))
        self.rl_method = str(cfg_get("rl_method", "reinforce")).lower()
        self.rl_warmup_epochs = int(cfg_get("rl_warmup_epochs", 0))

        self.rl_policy_loss_weight = float(cfg_get("rl_policy_loss_weight", 1.0))
        self.rl_entropy_coef = float(cfg_get("rl_entropy_coef", 0.01))
        self.rl_baseline_momentum = float(cfg_get("rl_baseline_momentum", 0.9))
        self.rl_clip_range = float(cfg_get("rl_clip_range", 0.2))

        self.reward_gamma_faith = float(cfg_get("rl_reward_gamma_faith", 0.1))
        self.reward_beta_reg = float(cfg_get("rl_reward_beta_reg", 0.05))
        self.reward_mode = str(cfg_get("rl_reward_mode", "robust"))

        self.rl_freeze_backbone = bool(cfg_get("rl_freeze_backbone", False))
        self.rl_warmup_soft_fusion = bool(cfg_get("rl_warmup_soft_fusion", True))
        self.rl_log_action_hist = bool(cfg_get("rl_log_action_hist", True))

        self.rl_baseline = float(cfg_get("rl_baseline_init", 0.0))

        # ===== remember initial stochastic flag (avoid Trainer overriding user intent blindly) =====
        self._init_stochastic_train = bool(getattr(self.model, "stochastic_train", True))

        # ===== policy params cache =====
        self._policy_params = self._get_policy_params()
        self._policy_param_ids = set(id(p) for p in self._policy_params)

        # ===== optimizer(s) =====
        # always create full optimizer (warmup needs it)
        self.optimizer_full = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # create policy optimizer if possible
        if self.rl_enabled and len(self._policy_params) > 0:
            self.optimizer_policy = torch.optim.Adam(self._policy_params, lr=self.lr)
        else:
            self.optimizer_policy = self.optimizer_full

        # start with full optimizer by default
        self.optimizer = self.optimizer_full

        # ===== scheduler(s) =====
        self.scheduler_full = None
        self.scheduler_policy = None
        if self.scheduler_option:
            self.scheduler_full = torch.optim.lr_scheduler.StepLR(self.optimizer_full, step_size=10, gamma=0.5)
            # if policy optimizer is different, give it its own scheduler
            if self.optimizer_policy is not self.optimizer_full:
                self.scheduler_policy = torch.optim.lr_scheduler.StepLR(self.optimizer_policy, step_size=10, gamma=0.5)
            else:
                self.scheduler_policy = self.scheduler_full

        self._print_rl_summary()

    # --------------------------- util helpers ---------------------------

    def _iter_optim_params(self) -> Iterable[torch.nn.Parameter]:
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                yield p

    def _set_requires_grad_all(self, flag: bool = True):
        for p in self.model.parameters():
            p.requires_grad = bool(flag)

    def _set_requires_grad_policy_only(self):
        # if no policy params, fallback to all trainable
        if len(self._policy_params) == 0:
            self._set_requires_grad_all(True)
            return
        for p in self.model.parameters():
            p.requires_grad = (id(p) in self._policy_param_ids)

    def _maybe_switch_optimizer_and_freeze(self, epoch: int):
        """
        ✅ 正确语义：
        - warmup阶段(epoch < warmup_epochs)：全参数训练
        - warmup之后：如果 rl_freeze_backbone=True，则只训练policy_gate
        """
        if not (self.rl_enabled and self.rl_freeze_backbone):
            # no freezing at all
            self._set_requires_grad_all(True)
            self.optimizer = self.optimizer_full
            return

        if len(self._policy_params) == 0:
            # can't freeze if policy not found
            self._set_requires_grad_all(True)
            self.optimizer = self.optimizer_full
            return

        if epoch < self.rl_warmup_epochs:
            # warmup: train everything
            self._set_requires_grad_all(True)
            self.optimizer = self.optimizer_full
        else:
            # after warmup: train policy only
            self._set_requires_grad_policy_only()
            self.optimizer = self.optimizer_policy

    # --------------------------- RL helpers ---------------------------

    def _print_rl_summary(self):
        print(f"[Trainer] best_metric: {self.best_metric_name}")
        if not self.rl_enabled:
            print("[Trainer] RL disabled.")
            return
        print("[Trainer] RL enabled.")
        print(f"  - method: {self.rl_method}")
        print(f"  - warmup_epochs: {self.rl_warmup_epochs} (warmup_soft_fusion={self.rl_warmup_soft_fusion})")
        print(f"  - policy_loss_weight: {self.rl_policy_loss_weight}")
        print(f"  - entropy_coef: {self.rl_entropy_coef}")
        print(f"  - baseline_momentum: {self.rl_baseline_momentum} (init={self.rl_baseline:.4f})")
        print(f"  - reward_gamma_faith: {self.reward_gamma_faith}, reward_beta_reg: {self.reward_beta_reg}, reward_mode: {self.reward_mode}")
        if self.rl_method == "ppo":
            print(f"  - ppo_clip_range: {self.rl_clip_range}")
        if self.rl_freeze_backbone:
            if len(self._policy_params) == 0:
                print("  - freeze_backbone: True, BUT policy params not found -> fallback to full training")
            else:
                print("  - freeze_backbone: True (warmup full -> then optimize policy_gate only)")

    def _get_policy_params(self):
        cand = []
        for name in ["policy_gate", "gate", "rl_gate", "policy"]:
            if hasattr(self.model, name):
                mod = getattr(self.model, name)
                if isinstance(mod, nn.Module):
                    cand += list(mod.parameters())
        return cand

    def _set_model_phase_mode(self, rl_active: bool):
        # stochastic_train: only force deterministic in warmup if warmup_soft_fusion=True
        if hasattr(self.model, "stochastic_train"):
            try:
                if rl_active:
                    self.model.stochastic_train = True
                else:
                    self.model.stochastic_train = (False if self.rl_warmup_soft_fusion else self._init_stochastic_train)
            except Exception:
                pass

        # soft fusion pretrain flag (best-effort)
        if hasattr(self.model, "soft_fusion_pretrain"):
            try:
                self.model.soft_fusion_pretrain = bool((not rl_active) and self.rl_warmup_soft_fusion)
            except Exception:
                pass

    def _compute_rl_reward(
        self,
        logits_fused: torch.Tensor,
        logits_msam: Optional[torch.Tensor],
        logits_meam: Optional[torch.Tensor],
        y: torch.Tensor,
        policy_info: Optional[Dict[str, Any]],
    ) -> torch.Tensor:
        ce = F.cross_entropy(logits_fused, y, reduction="none")
        r_cls = -ce

        r_faith = torch.zeros_like(r_cls)
        if logits_msam is not None and logits_meam is not None and policy_info is not None:
            p_msam = F.softmax(logits_msam, dim=-1).gather(1, y[:, None]).squeeze(1)
            p_meam = F.softmax(logits_meam, dim=-1).gather(1, y[:, None]).squeeze(1)

            pref = torch.zeros_like(r_cls)
            action = policy_info.get("action", None)
            gate_w = policy_info.get("gate_weight", None)

            if action is not None:
                a = action.detach()
                pref = torch.where(a == 1, torch.ones_like(pref) * 1.0, pref)      # msam_only
                pref = torch.where(a == 2, torch.ones_like(pref) * 1.0, pref)     # meam_only
                if gate_w is not None:
                    gw = gate_w
                    if torch.is_tensor(gw) and gw.dim() > 1:
                        gw = gw.squeeze(-1)
                    pref = torch.where(a == 3, gw * 2 - 1, pref)              # weighted_sum

            r_faith = torch.tanh((p_msam - p_meam) * pref)

        r_reg = torch.zeros_like(r_cls)
        if policy_info is not None and "gate_weight" in policy_info:
            gw = policy_info["gate_weight"]
            if torch.is_tensor(gw) and gw.dim() > 1:
                gw = gw.squeeze(-1)
            if self.reward_mode == "robust":
                r_reg = (gw - 0.5).abs()
            elif self.reward_mode == "efficient":
                r_reg = -(gw - 0.5).abs()
            else:
                r_reg = torch.zeros_like(r_cls)

        r = (r_cls + self.reward_gamma_faith * r_faith - self.reward_beta_reg * r_reg).detach()
        return r

    def _compute_policy_loss(self, policy_info: Dict[str, Any], reward: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        log_prob = policy_info.get("log_prob", None)
        entropy = policy_info.get("entropy", None)
        if log_prob is None:
            raise ValueError("policy_info must contain 'log_prob' for RL.")

        r_mean = reward.mean().item()
        self.rl_baseline = self.rl_baseline_momentum * self.rl_baseline + (1 - self.rl_baseline_momentum) * r_mean

        baseline = self.rl_baseline
        advantage = reward - baseline

        if self.rl_method == "ppo":
            old_log_prob = log_prob.detach()
            ratio = torch.exp(log_prob - old_log_prob)
            clip = self.rl_clip_range
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * advantage
            pol_loss = -torch.min(surr1, surr2).mean()
        else:
            pol_loss = -(advantage * log_prob).mean()

        ent_loss = torch.tensor(0.0, device=pol_loss.device)
        ent_mean = 0.0
        if entropy is not None:
            ent_loss = -self.rl_entropy_coef * entropy.mean()
            ent_mean = float(entropy.mean().item())

        total = pol_loss + ent_loss
        stats = {
            "reward_mean": float(r_mean),
            "baseline": float(baseline),
            "adv_mean": float(advantage.mean().item()),
            "policy_loss": float(pol_loss.item()),
            "entropy": ent_mean,
        }
        return total, stats

    # --------------------------- core loops ---------------------------

    def _forward_batch(self, batch: Dict[str, Any]):
        labels = batch["label"].long().to(self.device)
        inputs = {k: v for k, v in batch.items() if k not in ["label", "vid"]}
        inputs = _to_device(inputs, self.device)

        out = self.model(**inputs)
        if isinstance(out, (tuple, list)):
            logits_fused = out[0]
            logits_msam = out[1] if len(out) > 1 else None
            logits_meam = out[2] if len(out) > 2 else None
        else:
            logits_fused = out
            logits_msam = None
            logits_meam = None

        print(logits_fused, logits_msam, logits_meam, labels)

        return logits_fused, logits_msam, logits_meam, labels

    def _run_phase(self, phase: str, epoch: int, rl_active: bool, train: bool):
        loader = self.dataloaders.get(phase, None)
        if loader is None:
            return None

        if train:
            self.model.train()
        else:
            self.model.eval()

        running_loss = 0.0
        y_true, y_pred = [], []
        y_score = []

        rl_stats_accum = {"reward_mean": [], "policy_loss": [], "entropy": [], "baseline": []}
        action_hist = None

        for batch in tqdm(loader, desc=f"{phase}"):
            self.optimizer.zero_grad(set_to_none=True)

            logits_fused, logits_msam, logits_meam, labels = self._forward_batch(batch)

            probs = torch.softmax(logits_fused, dim=-1).detach()
            if probs.dim() == 2 and probs.size(1) == 2:
                y_score.extend(probs[:, 1].cpu().tolist())
            else:
                y_score.extend(probs.cpu().tolist())

            loss = self.CEloss(logits_fused, labels)
            if logits_msam is not None and self.beta_c != 0.0:
                loss = loss + self.beta_c * self.CEloss(logits_msam, labels)
            if logits_meam is not None and self.beta_n != 0.0:
                loss = loss + self.beta_n * self.CEloss(logits_meam, labels)

            if train and rl_active and self.rl_enabled:
                policy_info = getattr(self.model, "last_policy_info", None)
                if isinstance(policy_info, dict) and ("log_prob" in policy_info):
                    reward = self._compute_rl_reward(logits_fused, logits_msam, logits_meam, labels, policy_info)
                    policy_loss, stats = self._compute_policy_loss(policy_info, reward)
                    loss = loss + self.rl_policy_loss_weight * policy_loss

                    rl_stats_accum["reward_mean"].append(stats["reward_mean"])
                    rl_stats_accum["policy_loss"].append(stats["policy_loss"])
                    rl_stats_accum["entropy"].append(stats["entropy"])
                    rl_stats_accum["baseline"].append(stats["baseline"])

                    if self.rl_log_action_hist and "action" in policy_info:
                        a = policy_info["action"].detach().cpu().numpy().astype(int)
                        if action_hist is None:
                            action_hist = np.zeros(int(np.max(a)) + 1, dtype=np.int64)
                        if np.max(a) >= len(action_hist):
                            action_hist = np.pad(action_hist, (0, np.max(a) - len(action_hist) + 1))
                        for ai in a:
                            action_hist[ai] += 1

            if train:
                loss.backward()
                # ✅ only clip params that current optimizer is updating
                params_for_clip = [p for p in self._iter_optim_params() if p.grad is not None]
                if len(params_for_clip) > 0:
                    torch.nn.utils.clip_grad_norm_(params_for_clip, 5.0)
                self.optimizer.step()

            running_loss += float(loss.item()) * labels.size(0)

            pred = torch.argmax(logits_fused, dim=-1)
            y_pred.extend(pred.detach().cpu().tolist())
            y_true.extend(labels.detach().cpu().tolist())

        epoch_loss = running_loss / len(loader.dataset)
        epoch_metrics = metrics(y_true, y_pred, y_score=y_score)

        if self.writer is not None:
            self.writer.add_scalar(f"Loss/{phase}", epoch_loss, epoch)
            self.writer.add_scalar(f"Acc/{phase}", epoch_metrics["acc"], epoch)
            self.writer.add_scalar(f"F1/{phase}", epoch_metrics["f1"], epoch)
            self.writer.add_scalar(f"AUC/{phase}", epoch_metrics["auc"], epoch)

            if train and rl_active and self.rl_enabled and len(rl_stats_accum["reward_mean"]) > 0:
                self.writer.add_scalar("RL/reward_mean", float(np.mean(rl_stats_accum["reward_mean"])), epoch)
                self.writer.add_scalar("RL/policy_loss", float(np.mean(rl_stats_accum["policy_loss"])), epoch)
                self.writer.add_scalar("RL/entropy", float(np.mean(rl_stats_accum["entropy"])), epoch)
                self.writer.add_scalar("RL/baseline", float(np.mean(rl_stats_accum["baseline"])), epoch)
                if action_hist is not None:
                    total = action_hist.sum()
                    if total > 0:
                        for i, c in enumerate(action_hist):
                            self.writer.add_scalar(f"RL/action_{i}_ratio", float(c / total), epoch)

        return epoch_loss, epoch_metrics

    def _save_ckpt(self, state_dict, epoch: int, tag: str = "best") -> str:
        ckp_path = os.path.join(self.save_param_path, f"{self.model_name}_{tag}_epoch{epoch}.pt")
        torch.save(state_dict, ckp_path)
        return ckp_path

    def train(self) -> str:
        since = time.time()
        self.model.to(self.device)

        best_wts = copy.deepcopy(self.model.state_dict())
        best_metric = -1.0
        best_epoch = -1
        best_ckpt_path = ""
        no_improve = 0

        for epoch in range(self.start_epoch, self.start_epoch + self.num_epochs):
            print("-" * 60)
            print(f"Epoch {epoch}/{self.start_epoch + self.num_epochs - 1}")

            # ✅ switch optimizer/freezing correctly (warmup full -> then policy-only if enabled)
            self._maybe_switch_optimizer_and_freeze(epoch)

            rl_active = self.rl_enabled and (epoch >= self.rl_warmup_epochs)
            self._set_model_phase_mode(rl_active=rl_active)

            train_out = self._run_phase("train", epoch, rl_active=rl_active, train=True)
            if train_out is not None:
                train_loss, train_metrics = train_out
                print(f"Train Loss: {train_loss:.4f} | {train_metrics}")
            self._set_model_phase_mode(rl_active=False) # debug时应该设置为True
            val_out = self._run_phase("val", epoch, rl_active=False, train=False)
            if val_out is not None:
                val_loss, val_metrics = val_out
                print(f"Val   Loss: {val_loss:.4f} | {val_metrics}")
                monitor = val_metrics.get(self.best_metric_name, val_metrics.get("acc", val_metrics["f1"]))
            else:
                monitor = train_out[1].get(self.best_metric_name, train_out[1].get("acc", train_out[1]["f1"])) if train_out is not None else -1.0

            if monitor > best_metric:
                best_metric = monitor
                best_epoch = epoch
                best_wts = copy.deepcopy(self.model.state_dict())
                best_ckpt_path = self._save_ckpt(best_wts, epoch, tag="best")
                no_improve = 0
                print(f"[BEST] epoch={epoch} {self.best_metric_name}={best_metric:.4f} saved={best_ckpt_path}")
            else:
                no_improve += 1
                print(f"[NO IMPROVE] {no_improve}/{self.early_stop}")

            # step the active scheduler
            if self.scheduler_option:
                if self.optimizer is self.optimizer_full and self.scheduler_full is not None:
                    self.scheduler_full.step()
                elif self.optimizer is self.optimizer_policy and self.scheduler_policy is not None:
                    self.scheduler_policy.step()

            if no_improve >= self.early_stop:
                print("[EARLY STOP]")
                break

        self.model.load_state_dict(best_wts, strict=False)

        elapsed = time.time() - since
        print(f"Training complete in {elapsed // 60:.0f}m {elapsed % 60:.0f}s")
        print(f"Best epoch: {best_epoch}, best {self.best_metric_name}: {best_metric:.4f}")
        return best_ckpt_path


    @torch.no_grad()
    def test(self, ckp_path: str):
        # ---------- 0) load checkpoint + sanity check ----------
        if ckp_path and os.path.exists(ckp_path):
            sd = torch.load(ckp_path, map_location=self.device)

            # 0.1 先看看 ckpt 里有没有 gate/policy 的参数 key（快速诊断）
            gate_keys = [k for k in sd.keys() if ("gate" in k.lower()) or ("policy" in k.lower())]
            print(f"[CKPT] loaded from: {ckp_path}")
            print(f"[CKPT] gate/policy keys in ckpt = {len(gate_keys)}")
            if len(gate_keys) > 0:
                print("[CKPT] example keys:")
                for k in gate_keys[:20]:
                    print("  -", k)

            # 0.2 真正加载，并打印 missing/unexpected（避免 strict=False 静默失败）
            incompatible = self.model.load_state_dict(sd, strict=False)
            # pytorch 版本不同，返回值可能是 tuple 或 IncompatibleKeys
            if isinstance(incompatible, tuple):
                missing_keys, unexpected_keys = incompatible
            else:
                missing_keys = getattr(incompatible, "missing_keys", [])
                unexpected_keys = getattr(incompatible, "unexpected_keys", [])

            print(f"[CKPT LOAD] missing_keys = {len(missing_keys)}")
            if len(missing_keys) > 0:
                for k in missing_keys[:60]:
                    print("  -", k)
            print(f"[CKPT LOAD] unexpected_keys = {len(unexpected_keys)}")
            if len(unexpected_keys) > 0:
                for k in unexpected_keys[:60]:
                    print("  -", k)

        else:
            print(f"[CKPT] skip loading (path not found): {ckp_path}")

        # ---------- 1) force deterministic behavior in test ----------
        if hasattr(self.model, "stochastic_train"):
            try:
                self.model.stochastic_train = False
            except Exception:
                pass
        if hasattr(self.model, "soft_fusion_pretrain"):
            try:
                self.model.soft_fusion_pretrain = False
            except Exception:
                pass

        self.model.to(self.device)
        self.model.eval()

        loader = self.dataloaders.get("test", None)
        if loader is None:
            raise ValueError("No 'test' dataloader provided.")


        # ===== Expected Policy statistics (for soft_fusion) =====
        policy_prob_sum = None   # torch.Tensor [A]
        policy_count = 0

        # ---------- 2) eval loop ----------

        y_true, y_pred = [], []
        y_score = []

        dump_csv = bool(self.config.get("dump_policy_csv", False))
        rows = [] if dump_csv else None

        printed_policy = False
        action_hist = None  # np array

        for batch in tqdm(loader, desc="test"):
            logits_fused, _, _, labels = self._forward_batch(batch)

            # 2.1 print policy info ONCE to confirm gate forward is really active
            if (not printed_policy) and hasattr(self.model, "last_policy_info"):
                info = getattr(self.model, "last_policy_info", None)
                print("[POLICY INFO] first-batch =", info)
                printed_policy = True

            # 2.2 policy statistics
            if hasattr(self.model, "last_policy_info"):
                info = getattr(self.model, "last_policy_info", None)

                # ---- Expected Policy (soft_fusion) ----
                if isinstance(info, dict) and info.get("soft_fusion", False):
                    probs = info.get("action_prob", None)
                    if torch.is_tensor(probs):
                        probs = probs.detach().cpu()  # [B, A]
                        if dump_csv:
                            B = probs.size(0)
                            labels_cpu = labels.detach().cpu().tolist()
                            preds_cpu = torch.argmax(logits_fused, dim=-1).detach().cpu().tolist()

                            vids = batch.get("vid", [None] * B)
                            if not isinstance(vids, list):
                                vids = [vids] * B

                            for i in range(B):
                                rows.append({
                                    "vid": vids[i],
                                    "label": labels_cpu[i],
                                    "pred": preds_cpu[i],
                                    "p_mul_tanh": float(probs[i, 0]),
                                    "p_msam_only": float(probs[i, 1]),
                                    "p_meam_only": float(probs[i, 2]),
                                    "p_weighted_sum": float(probs[i, 3]),
                                })

                        if policy_prob_sum is None:
                            policy_prob_sum = probs.sum(dim=0)
                        else:
                            policy_prob_sum += probs.sum(dim=0)
                        policy_count += probs.size(0)

                # ---- Discrete policy (fallback / debug) ----
                elif isinstance(info, dict) and ("action" in info) and torch.is_tensor(info["action"]):
                    a = info["action"].detach().cpu().numpy().astype(int)
                    max_a = int(a.max()) if a.size > 0 else -1
                    if max_a >= 0:
                        if action_hist is None:
                            action_hist = np.zeros(max_a + 1, dtype=np.int64)
                        elif max_a >= len(action_hist):
                            action_hist = np.pad(action_hist, (0, max_a - len(action_hist) + 1))
                        for ai in a:
                            action_hist[ai] += 1


            # 2.3 probs for AUC (标准做法)
            probs = torch.softmax(logits_fused, dim=-1)
            if probs.dim() == 2 and probs.size(1) == 2:
                y_score.extend(probs[:, 1].detach().cpu().tolist())
            else:
                y_score.extend(probs.detach().cpu().tolist())

            pred = torch.argmax(logits_fused, dim=-1)
            y_pred.extend(pred.detach().cpu().tolist())
            y_true.extend(labels.detach().cpu().tolist())

        # ---------- 3) report ----------
        if action_hist is not None:
            total = action_hist.sum()
            print("[ACTION HIST] counts =", action_hist.tolist())
            if total > 0:
                ratios = (action_hist / total).tolist()
                print("[ACTION HIST] ratios  =", [round(r, 4) for r in ratios])

        # ===== report Expected Policy =====
        if policy_prob_sum is not None and policy_count > 0:
            mean_prob = (policy_prob_sum / policy_count).numpy().tolist()
            print("[EXPECTED POLICY] mean action probabilities:")
            for i, p in enumerate(mean_prob):
                print(f"  action {i}: {p:.4f}")


        # 注意：get_confusionmatrix_fnd 内部已经 print，所以不要再 print(...) 包一层
        get_confusionmatrix_fnd(np.array(y_pred), np.array(y_true))

        res = metrics(y_true, y_pred, y_score=y_score)
        print(res)

        if dump_csv and rows is not None and len(rows) > 0:
            df = pd.DataFrame(rows)
            out_path = os.path.join(
                self.save_predict_result_path,
                f"{self.model_name}_policy_dump.csv"
            )
            df.to_csv(out_path, index=False)
            print(f"[DUMP] policy csv saved to: {out_path}")

        return res



class Inferencer:
    def __init__(self, model, device, model_name, dataset, dataloader, save_predict_result_path):
        self.model = model
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.model_name = model_name
        self.dataset = dataset
        self.dataloader = dataloader
        os.makedirs(save_predict_result_path, exist_ok=True)
        self.save_predict_result_path = save_predict_result_path

    @torch.no_grad()
    def inference(self, ckp_path: str):
        self.model.load_state_dict(torch.load(ckp_path, map_location=self.device), strict=False)
        since = time.time()
        self.model.to(self.device)
        self.model.eval()

        labels, vids, preds = [], [], []
        for batch in tqdm(self.dataloader, desc="inference"):
            label = batch["label"].long()
            vid = batch.get("vid", None)

            logits_fused, _, _, y = self._forward_batch(batch)
            pred = torch.argmax(logits_fused, dim=-1).cpu()

            labels.extend(label.tolist())
            preds.extend(pred.tolist())
            if isinstance(vid, list):
                vids.extend(vid)
            else:
                vids.append(vid)

        elapsed = time.time() - since
        print(f"Inference complete in {elapsed // 60:.0f}m {elapsed % 60:.0f}s")

        df = pd.DataFrame({"vid": vids, "label": labels, "pred": preds})
        out_path = os.path.join(self.save_predict_result_path, f"{self.model_name}.csv")
        df.to_csv(out_path, sep="\t", index=False)
        print(f"Saved predictions to: {out_path}")

        print(get_confusionmatrix_fnd(np.array(preds), np.array(labels)))
        print(metrics(labels, preds))
        return metrics(labels, preds)

    def _forward_batch(self, batch: Dict[str, Any]):
        labels = batch["label"].long().to(self.device)
        inputs = {k: v for k, v in batch.items() if k not in ["label", "vid"]}
        inputs = _to_device(inputs, self.device)

        out = self.model(**inputs)
        if isinstance(out, (tuple, list)):
            logits_fused = out[0]
        else:
            logits_fused = out
        return logits_fused, None, None, labels
