import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Optional, Dict, Any


class PolicyGateModule(nn.Module):
    """
    动作空间（默认 4 类）：
    - 0: mul_tanh      fused = msam_logits * tanh(meam_logits)
    - 1: msam_only     fused = msam_logits
    - 2: meam_only     fused = meam_logits
    - 3: weighted_sum  fused = w * msam_logits + (1-w) * meam_logits
    """

    def __init__(
        self,
        feat_dim: int = 256,
        hidden_dim: int = 256,
        num_actions: int = 4,
        dropout: float = 0.1,
        extra_state_dim: int = 0,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.extra_state_dim = extra_state_dim

        # state = [msam_feat, meam_feat, |msam_feat - meam_feat|, extra_state(optional)]
        in_dim = feat_dim * 3 + extra_state_dim

        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(hidden_dim, num_actions)
        self.weight_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        msam_logits: torch.Tensor,
        meam_logits: torch.Tensor,
        msam_feat: Optional[torch.Tensor] = None,
        meam_feat: Optional[torch.Tensor] = None,
        extra_state: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        soft_fusion: bool = False,
        gumbel_softmax: bool = False,
        gumbel_tau: float = 1.0,
    ):
        if msam_logits.shape != meam_logits.shape:
            raise ValueError(f"Shape mismatch: msam_logits {msam_logits.shape} vs meam_logits {meam_logits.shape}")

        if msam_feat is None or meam_feat is None:
            msam_feat = msam_logits
            meam_feat = meam_logits

        state_parts = [msam_feat, meam_feat, torch.abs(msam_feat - meam_feat)]
        if extra_state is not None:
            state_parts.append(extra_state)
        state = torch.cat(state_parts, dim=-1)

        h = self.backbone(state)
        print(h)
        

        action_logits = self.action_head(h)   # [B, A]
        dist = Categorical(logits=action_logits)
        probs = dist.probs

        gate_weight = torch.sigmoid(self.weight_head(h)).clamp(1e-4, 1 - 1e-4)  # [B,1]

        fused_mul = msam_logits * torch.tanh(meam_logits)
        fused_msam = msam_logits
        fused_meam = meam_logits

        
 

        fused_wsum = gate_weight * msam_logits + (1 - gate_weight) * meam_logits

        mix_w = None
        if soft_fusion:
            if gumbel_softmax:
                mix_w = F.gumbel_softmax(action_logits, tau=float(gumbel_tau), hard=False)
            else:
                mix_w = probs

            fused = (
                mix_w[:, 0:1] * fused_mul +
                mix_w[:, 1:2] * fused_msam +
                mix_w[:, 2:3] * fused_meam +
                mix_w[:, 3:4] * fused_wsum
            )

            action = torch.argmax(mix_w, dim=-1)
            log_prob = None
        else:
            if deterministic:
                action = torch.argmax(action_logits, dim=-1)
            else:
                action = dist.sample()

            log_prob = dist.log_prob(action)

            a0 = (action == 0).float().unsqueeze(-1)
            a1 = (action == 1).float().unsqueeze(-1)
            a2 = (action == 2).float().unsqueeze(-1)
            a3 = (action == 3).float().unsqueeze(-1)

            fused = a0 * fused_mul + a1 * fused_msam + a2 * fused_meam + a3 * fused_wsum

        entropy = dist.entropy()

        info: Dict[str, Any] = {
            "action": action,
            "action_logits": action_logits,
            "action_prob": probs,
            "mix_weight": mix_w,
            "gumbel_softmax": bool(gumbel_softmax),
            "gumbel_tau": float(gumbel_tau),
            "log_prob": log_prob,
            "entropy": entropy,
            "gate_weight": gate_weight.squeeze(-1),
            "soft_fusion": soft_fusion,
        }
        return fused, info

    @staticmethod
    def action_to_str(action_id: int) -> str:
        mapping = {
            0: "mul_tanh",
            1: "msam_only",
            2: "meam_only",
            3: "weighted_sum",
        }
        return mapping.get(int(action_id), f"unknown_{action_id}")