import torch
import torch.nn as nn
import torch.nn.functional as F
from .trm import *
import pandas as pd
import json
from .attention import *
from .policy_gate import PolicyGateModule
import numpy as np

class MSAM(torch.nn.Module):
    def __init__(self, dataset):
        super(MSAM, self).__init__()
        if dataset == 'fakett':
            self.encoded_text_semantic_fea_dim = 512
        elif dataset == 'fakesv':
            self.encoded_text_semantic_fea_dim = 768
        self.input_visual_frames = 83

        self.mlp_text_emo = nn.Sequential(nn.Linear(768, 128), nn.ReLU(), nn.Dropout(0.1))
        self.mlp_text_semantic = nn.Sequential(
            nn.Linear(self.encoded_text_semantic_fea_dim, 128), nn.ReLU(), nn.Dropout(0.1)
        )

        self.mlp_img = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.1))
        self.mlp_audio = nn.Sequential(torch.nn.Linear(768, 128), torch.nn.ReLU(), nn.Dropout(0.1))

        self.co_attention_tv = co_attention(
            d_k=128, d_v=128, n_heads=4, dropout=0.1, d_model=128,
            visual_len=self.input_visual_frames, sen_len=512, fea_v=128, fea_s=128, pos=False
        )

        self.trm_emo = nn.TransformerEncoderLayer(d_model=128, nhead=2, batch_first=True)
        self.trm_semantic = nn.TransformerEncoderLayer(d_model=128, nhead=2, batch_first=True)
        self.content_classifier = nn.Sequential(
            nn.Linear(128 * 2, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 2)
        )

    def forward(self, **kwargs):
        """
        可选返回：
        - return_feature=True  -> 返回 (logits, msam_fea)
        - return_intermediate=True -> 返回 (logits, msam_fea, intermediate_dict)
        """
        all_phrase_semantic_fea = kwargs['all_phrase_semantic_fea']
        all_phrase_emo_fea = kwargs['all_phrase_emo_fea']
        raw_visual_frames = kwargs['raw_visual_frames']
        raw_audio_emo = kwargs['raw_audio_emo']

        raw_t_fea_emo = self.mlp_text_emo(all_phrase_emo_fea).unsqueeze(1)
        raw_a_fea_emo = self.mlp_audio(raw_audio_emo).unsqueeze(1)
        fusion_emo_fea = self.trm_emo(torch.cat((raw_t_fea_emo, raw_a_fea_emo), 1))
        fusion_emo_fea = torch.mean(fusion_emo_fea, 1)

        raw_t_fea_semantic = self.mlp_text_semantic(all_phrase_semantic_fea)
        raw_v_fea = self.mlp_img(raw_visual_frames)
        content_v, content_t = self.co_attention_tv(
            v=raw_v_fea, s=raw_t_fea_semantic,
            v_len=raw_v_fea.shape[1], s_len=raw_t_fea_semantic.shape[1]
        )
        content_v = torch.mean(content_v, -2)
        content_t = torch.mean(content_t, -2)
        fusion_semantic_fea = self.trm_semantic(torch.cat((content_t.unsqueeze(1), content_v.unsqueeze(1)), 1))
        fusion_semantic_fea = torch.mean(fusion_semantic_fea, 1)

        msam_fea = torch.cat((fusion_emo_fea, fusion_semantic_fea), 1)
        output_msam = self.content_classifier(msam_fea)

        return_feature = kwargs.get("return_feature", False)
        return_intermediate = kwargs.get("return_intermediate", False)

        if return_intermediate:
            inter = {
                "fusion_emo_fea": fusion_emo_fea,
                "fusion_semantic_fea": fusion_semantic_fea,
                "msam_fea": msam_fea,
            }
            return output_msam, msam_fea, inter

        if return_feature:
            return output_msam, msam_fea

        return output_msam


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class PosEncoding_fix(nn.Module):
    def __init__(self, d_word_vec):
        super(PosEncoding_fix, self).__init__()
        self.d_word_vec = d_word_vec
        self.w_k = np.array([1 / (np.power(10000, 2 * (i // 2) / d_word_vec)) for i in range(d_word_vec)])

    def forward(self, inputs):
        pos_embs = []
        for pos in inputs:
            pos_emb = torch.tensor([self.w_k[i] * pos.cpu() for i in range(self.d_word_vec)])
            if pos != 0:
                pos_emb[0::2] = np.sin(pos_emb[0::2])
                pos_emb[1::2] = np.cos(pos_emb[1::2])
                pos_embs.append(pos_emb)
            else:
                pos_embs.append(torch.zeros(self.d_word_vec))
        pos_embs = torch.stack(pos_embs)
        return pos_embs.cuda()


class DurationEncoding(nn.Module):
    def __init__(self, dim, dataset):
        super(DurationEncoding, self).__init__()
        if dataset == 'fakett':
            with open('/sda/tmp/fakett_fakingrecipe/fakett_segment_duration.json', 'r') as json_file:
                seg_dura_info = json.load(json_file)
        elif dataset == 'fakesv':
            with open('/sda/tmp/fakesv_fakingrecipe/fakesv_segment_duration.json', 'r') as json_file:
                seg_dura_info = json.load(json_file)

        self.all_seg_duration = seg_dura_info['all_seg_duration']
        self.all_seg_dura_ratio = seg_dura_info['all_seg_dura_ratio']
        self.absolute_bin_edges = torch.quantile(
            torch.tensor(self.all_seg_duration).to(torch.float64),
            torch.range(0, 1, 0.01).to(torch.float64)
        ).cuda()
        self.relative_bin_edges = torch.quantile(
            torch.tensor(self.all_seg_dura_ratio).to(torch.float64),
            torch.range(0, 1, 0.02).to(torch.float64)
        ).cuda()
        self.ab_duration_embed = torch.nn.Embedding(101, dim)
        self.re_duration_embed = torch.nn.Embedding(51, dim)

        self.ocr_all_seg_duration = seg_dura_info['ocr_all_seg_duration']
        self.ocr_all_seg_dura_ratio = seg_dura_info['ocr_all_seg_dura_ratio']
        self.ocr_absolute_bin_edges = torch.quantile(
            torch.tensor(self.ocr_all_seg_duration).to(torch.float64),
            torch.range(0, 1, 0.01).to(torch.float64)
        ).cuda()
        self.ocr_relative_bin_edges = torch.quantile(
            torch.tensor(self.ocr_all_seg_dura_ratio).to(torch.float64),
            torch.range(0, 1, 0.02).to(torch.float64)
        ).cuda()
        self.ocr_ab_duration_embed = torch.nn.Embedding(101, dim)
        self.ocr_re_duration_embed = torch.nn.Embedding(51, dim)

        self.result_dim = dim

    def forward(self, time_value, attribute):
        all_segs_embedding = []
        if attribute == 'natural_ab':
            for dv in time_value:
                bucket_indice = torch.searchsorted(self.absolute_bin_edges, torch.tensor(dv, dtype=torch.float64))
                dura_embedding = self.ab_duration_embed(bucket_indice)
                all_segs_embedding.append(dura_embedding)
        elif attribute == 'natural_re':
            for dv in time_value:
                bucket_indice = torch.searchsorted(self.relative_bin_edges, torch.tensor(dv, dtype=torch.float64))
                dura_embedding = self.re_duration_embed(bucket_indice)
                all_segs_embedding.append(dura_embedding)
        elif attribute == 'ocr_ab':
            for dv in time_value:
                bucket_indice = torch.searchsorted(self.ocr_absolute_bin_edges, torch.tensor(dv, dtype=torch.float64))
                dura_embedding = self.ocr_ab_duration_embed(bucket_indice)
                all_segs_embedding.append(dura_embedding)
        elif attribute == 'ocr_re':
            for dv in time_value:
                bucket_indice = torch.searchsorted(self.ocr_relative_bin_edges, torch.tensor(dv, dtype=torch.float64))
                dura_embedding = self.ocr_re_duration_embed(bucket_indice)
                all_segs_embedding.append(dura_embedding)

        if len(all_segs_embedding) == 0:
            return torch.zeros((1, self.result_dim)).cuda()
        return torch.stack(all_segs_embedding, dim=0).cuda()


def get_dura_info_visual(segs, fps, total_frame):
    duration_frames = []
    duration_time = []
    for seg in segs:
        if seg[0] == -1 and seg[1] == -1:
            continue
        if seg[0] == 0 and seg[1] == 0:
            continue
        else:
            duration_frames.append(seg[1] - seg[0] + 1)
            duration_time.append((seg[1] - seg[0] + 1) / fps)
    duration_ratio = [min(dura / total_frame, 1) for dura in duration_frames]
    return torch.tensor(duration_time).cuda(), torch.tensor(duration_ratio).cuda()


class MEAM(torch.nn.Module):
    def __init__(self, dataset):
        super(MEAM, self).__init__()
        self.input_visual_frames = 83
        self.pad_seg_count = 83
        self.pad_ocr_phrase_count = 80

        self.ocr_pattern_fea_downscaling = nn.Sequential(
            nn.Conv2d(256, 256 // 4, kernel_size=3, stride=2, padding=1),
            LayerNorm2d(256 // 4),
            nn.GELU(),
            nn.Conv2d(256 // 4, 256 // 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.mlp_ocr_pattern = nn.Sequential(
            nn.Linear(4096, 2048), nn.ReLU(), nn.Dropout(0.1),
            torch.nn.Linear(2048, 512), torch.nn.ReLU(), nn.Dropout(0.1),
            torch.nn.Linear(512, 128), torch.nn.ReLU()
        )
        self.proj_t = nn.Linear(512, 128)
        self.t_interseg_attention = Attention(128, heads=4, dim_head=64)

        self.proj_v = nn.Linear(512, 128)
        self.intraseg_att_v = Attention(dim=128, heads=4)
        self.v_interseg_attention = Attention(dim=128, heads=4)

        self.position_encoder = PosEncoding_fix(128)
        self.dura_encoder = DurationEncoding(64, dataset)
        self.narative_interact_trm = nn.TransformerEncoderLayer(d_model=128, nhead=2, batch_first=True)

        # ===== 新增：MEAM 降噪增强模块 =====
        self.seg_quality_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)
        )

        self.ocr_gate_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128)
        )

        self.ocr_post_norm = nn.LayerNorm(128)
        self.narrative_post_norm = nn.LayerNorm(128)

        self.narative_classifier = nn.Sequential(
            nn.LayerNorm(128 * 2),
            nn.Linear(128 * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2)
        )

    def segment_feature_aggregation_att(self, frame_fea, frames_seg_indicator):
        seg_counts = torch.bincount(frames_seg_indicator[frames_seg_indicator != -1])
        max_frames = torch.max(seg_counts).item()
        unique_segments = torch.unique(frames_seg_indicator[frames_seg_indicator != -1])

        padded_seg_frames = []
        for _, seg_id in enumerate(unique_segments):
            frames = frame_fea[frames_seg_indicator == seg_id]
            pad_amount = max_frames - frames.size(0)
            if pad_amount > 0:
                frames = F.pad(frames, (0, 0, 0, pad_amount), "constant", 0)
            padded_seg_frames.append(frames)

        padded_seg_frames = torch.stack(padded_seg_frames).cuda()
        aggregated_seg_fea = self.intraseg_att_v(padded_seg_frames)
        return torch.mean(aggregated_seg_fea, 1)

    def forward(self, **kwargs):
        """
        可选返回：
        - return_feature=True  -> 返回 (logits, meam_fea)
        - return_intermediate=True -> 返回 (logits, meam_fea, intermediate_dict)
        """
        ocr_phrases_fea = kwargs['ocr_phrase_fea']
        ocr_time_region = kwargs['ocr_time_region']
        visual_frames_fea = kwargs['visual_frames_fea']
        visual_frames_seg_indicator = kwargs['visual_frames_seg_indicator']
        visual_seg_paded = kwargs['visual_seg_paded']
        fps = kwargs['fps']
        total_frames = kwargs['total_frame']
        ocr_pattern_fea = kwargs['ocr_pattern_fea']

        # ===== OCR branch =====
        down_scaling_ocr_pattern_fea = self.ocr_pattern_fea_downscaling(ocr_pattern_fea)
        flatten_ocr_pattern_fea = down_scaling_ocr_pattern_fea.view(down_scaling_ocr_pattern_fea.size(0), -1)
        ocr_layout_pattern = self.mlp_ocr_pattern(flatten_ocr_pattern_fea)  # [B, 128]

        ocr_gate = torch.sigmoid(self.ocr_gate_head(ocr_layout_pattern))    # [B, 128]
        ocr_layout_pattern_gated = self.ocr_post_norm(ocr_gate * ocr_layout_pattern)
        ocr_gate_mean = ocr_gate.mean(dim=1, keepdim=True)                  # [B, 1]

        # ===== Visual narrative branch =====
        v_temporal = []
        seg_quality_weight_list = []
        seg_quality_mean_list = []

        narrative_v_fea = self.proj_v(visual_frames_fea)
        for v_idx in range(len(narrative_v_fea)):
            v_seg_fea = self.segment_feature_aggregation_att(
                narrative_v_fea[v_idx], visual_frames_seg_indicator[v_idx]
            )  # [num_seg, 128]

            v_ab_value, v_re_value = get_dura_info_visual(
                visual_seg_paded[v_idx], fps[v_idx], total_frames[v_idx]
            )
            v_ab_emb = self.dura_encoder(v_ab_value, 'natural_ab')   # [num_seg, 64]
            v_re_emb = self.dura_encoder(v_re_value, 'natural_re')   # [num_seg, 64]
            dura_emd = torch.cat([v_ab_emb, v_re_emb], dim=1)        # [num_seg, 128]

            seg_index = torch.tensor([i for i in range(v_seg_fea.shape[0])]).cuda()
            seg_position_embedding = self.position_encoder(seg_index)  # [num_seg, 128]

            # 修复原逻辑中 duration 被 position 覆盖的问题
            seg_general_fea = v_seg_fea + dura_emd + seg_position_embedding  # [num_seg, 128]

            seg_quality_logits = self.seg_quality_head(seg_general_fea).squeeze(-1)  # [num_seg]
            seg_quality_weight = torch.softmax(seg_quality_logits, dim=0)             # [num_seg]
            seg_quality_weight_list.append(seg_quality_weight)
            #seg_quality_mean_list.append(seg_quality_weight.mean().unsqueeze(0))
            seg_quality_stat = seg_quality_weight.max().unsqueeze(0)
            seg_quality_mean_list.append(seg_quality_stat)
            
            if seg_general_fea.shape[0] < self.pad_seg_count:
                pad_seg = torch.zeros((self.pad_seg_count - seg_general_fea.shape[0], 128)).cuda()
                seg_general_fea = torch.cat([seg_general_fea, pad_seg], dim=0)

            v_temporal.append(seg_general_fea)

        v_temporal = torch.stack(v_temporal, dim=0)                  # [B, pad_seg_count, 128]
        seg_quality_mean = torch.stack(seg_quality_mean_list, dim=0) # [B, 1]

        # ===== OCR temporal branch =====
        t_temporal = []
        for v_idx in range(len(ocr_phrases_fea)):
            ocr_phrase_fea = self.proj_t(ocr_phrases_fea[v_idx])
            ocr_ab_value, ocr_re_value = get_dura_info_visual(ocr_time_region[v_idx], fps[v_idx], total_frames[v_idx])
            ocr_ab_emb = self.dura_encoder(ocr_ab_value, 'ocr_ab')
            ocr_re_emb = self.dura_encoder(ocr_re_value, 'ocr_re')
            ocr_dura_emb = torch.cat([ocr_ab_emb, ocr_re_emb], dim=1)

            ocr_phrase_fea = ocr_phrase_fea[:ocr_dura_emb.shape[0]]
            ocr_word_fea = ocr_phrase_fea + ocr_dura_emb

            phrase_index = torch.tensor([i for i in range(ocr_re_emb.shape[0])]).cuda()
            phrase_position_embedding = self.position_encoder(phrase_index)
            ocr_word_fea = ocr_word_fea + phrase_position_embedding

            if ocr_word_fea.shape[0] < self.pad_ocr_phrase_count:
                pad_phrase = torch.zeros((self.pad_ocr_phrase_count - ocr_word_fea.shape[0], 128)).cuda()
                ocr_word_fea = torch.cat((ocr_word_fea, pad_phrase), dim=0)
            t_temporal.append(ocr_word_fea)
        t_temporal = torch.stack(t_temporal, dim=0)

        narative_t = self.t_interseg_attention(t_temporal)
        ocr_seg_count = torch.tensor([len(ocr_time_region[i]) for i in range(len(ocr_time_region))]).cuda()
        narative_t = torch.sum(narative_t, dim=1) / ocr_seg_count.unsqueeze(1)

        narrative_v = self.v_interseg_attention(v_temporal)  # [B, pad_seg_count, 128]

        weighted_narrative_v = []
        for i in range(narrative_v.shape[0]):
            valid_seg_num = seg_quality_weight_list[i].shape[0]    # 真实有效 segment 数
            valid_v = narrative_v[i, :valid_seg_num, :]            # [num_seg, 128]
            valid_w = seg_quality_weight_list[i].unsqueeze(-1)     # [num_seg, 1]
            weighted_v = torch.sum(valid_w * valid_v, dim=0)       # [128]
            weighted_narrative_v.append(weighted_v)

        narrative_v = torch.stack(weighted_narrative_v, dim=0)     # [B, 128]

        narrative_multimodal_segs_fea = torch.cat((narative_t.unsqueeze(1), narrative_v.unsqueeze(1)), dim=1)
        narrative_multimodal_segs_fea = self.narative_interact_trm(narrative_multimodal_segs_fea)
        weighted_narrative_temporal_fea = torch.mean(narrative_multimodal_segs_fea, dim=1)
        weighted_narrative_temporal_fea = self.narrative_post_norm(weighted_narrative_temporal_fea)

        meam_fea = torch.cat((ocr_layout_pattern_gated, weighted_narrative_temporal_fea), dim=1)
        output_meam = self.narative_classifier(meam_fea)

        return_feature = kwargs.get("return_feature", False)
        return_intermediate = kwargs.get("return_intermediate", False)

        if return_intermediate:
            inter = {
                "ocr_layout_pattern": ocr_layout_pattern,
                "ocr_layout_pattern_gated": ocr_layout_pattern_gated,
                "ocr_gate_mean": ocr_gate_mean,                         # [B, 1]
                "narrative_temporal_fea": weighted_narrative_temporal_fea,
                "seg_quality_mean": seg_quality_mean,                   # [B, 1]
                "meam_fea": meam_fea,
            }
            return output_meam, meam_fea, inter

        if return_feature:
            return output_meam, meam_fea

        return output_meam


class FakingRecipe_Model(torch.nn.Module):
    """
    默认保持原论文/代码的融合方式：output = MSAM_logits * tanh(MEAM_logits)

    可选开启 PolicyGateModule（RL/策略门控）：
    - 动态决定 MSAM 与 MEAM 两分支的融合方式
    - train 时可采样动作（RL）或软融合预训练
    - eval 时强制 Expected Policy（soft_fusion=True）
    """
    def __init__(
        self,
        dataset,
        use_policy_gate: bool = False,
        policy_hidden: int = 256,
        stochastic_train: bool = True,
        soft_fusion_pretrain: bool = True,
        gumbel_softmax_pretrain: bool = False,
        gumbel_tau: float = 1.0,
    ):
        super(FakingRecipe_Model, self).__init__()
        self.content_branch = MSAM(dataset=dataset)
        self.editing_branch = MEAM(dataset=dataset)
        self.tanh = nn.Tanh()

        self.use_policy_gate = use_policy_gate
        self.stochastic_train = stochastic_train
        self.soft_fusion_pretrain = soft_fusion_pretrain
        self.gumbel_softmax_pretrain = gumbel_softmax_pretrain
        self.gumbel_tau = float(gumbel_tau)

        self.policy_gate = PolicyGateModule(
            feat_dim=256,
            hidden_dim=policy_hidden,
            num_actions=4,
            extra_state_dim=2,   # 新增: [ocr_gate_mean, seg_quality_mean]
        )
        self.last_policy_info = None
        self.last_intermediate = None

    def forward(self, **kwargs):
        """
        默认返回: (fused_logits, msam_logits, meam_logits)

        PolicyGate 开启时：
        - train:
            - 若 soft_fusion_pretrain=True: 用 soft_fusion 做可微预训练
            - 否则可采样动作（RL）
        - eval:
            - 强制 soft_fusion=True，用 action_prob 做 expected policy
        """
        return_intermediate = bool(kwargs.pop("return_intermediate", False))

        if self.use_policy_gate:
            if return_intermediate:
                out_msam = self.content_branch(return_feature=True, return_intermediate=True, **kwargs)
                output_msam, msam_fea, msam_inter = out_msam

                out_meam = self.editing_branch(return_feature=True, return_intermediate=True, **kwargs)
                output_meam, meam_fea, meam_inter = out_meam

                self.last_intermediate = {"msam": msam_inter, "meam": meam_inter}

                meam_quality = torch.cat(
                    [
                        meam_inter["ocr_gate_mean"],     # [B, 1]
                        meam_inter["seg_quality_mean"],  # [B, 1]
                    ],
                    dim=-1
                )  # [B, 2]
            else:
                output_msam, msam_fea = self.content_branch(return_feature=True, **kwargs)
                output_meam, meam_fea = self.editing_branch(return_feature=True, **kwargs)
                self.last_intermediate = None

                meam_quality = torch.zeros(
                    (meam_fea.size(0), 2),
                    device=meam_fea.device,
                    dtype=meam_fea.dtype
                )

            deterministic = (not self.training) or (not self.stochastic_train)
            soft_fusion = (not self.training) or (self.training and self.soft_fusion_pretrain)
            gumbel_softmax = (self.training and self.soft_fusion_pretrain and self.gumbel_softmax_pretrain)

            output, info = self.policy_gate(
                msam_logits=output_msam,
                meam_logits=output_meam,
                msam_feat=msam_fea,
                meam_feat=meam_fea,
                extra_state=meam_quality,
                deterministic=deterministic,
                soft_fusion=soft_fusion,
                gumbel_softmax=gumbel_softmax,
                gumbel_tau=self.gumbel_tau,
            )
            self.last_policy_info = info
            return output, output_msam, output_meam

        output_msam = self.content_branch(**kwargs)
        output_meam = self.editing_branch(**kwargs)
        output = output_msam * self.tanh(output_meam)
        self.last_policy_info = None
        self.last_intermediate = None
        return output, output_msam, output_meam