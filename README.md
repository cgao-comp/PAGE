# PAGE: Policy-driven Adaptive Gating for Evidence Fusion

Implementation of **“Adaptive Dual-Evidence Fusion via Policy-Driven Hybrid Gating for Multimodal Video Fake News Detection”** (CIKM 2026).

PAGE treats multimodal cues as complementary **content evidence** and **editing evidence**, and introduces a policy-driven hybrid gate to adaptively select the fusion strategy for each video rather than using one fixed fusion rule for all samples.

## Method Overview

PAGE contains three main components:

- **Content Evidence Encoder**: models semantic and emotional consistency across text, vision, and audio.
- **Editing Evidence Encoder**: captures OCR presentation patterns and segment-level temporal editing cues.
- **Hybrid Policy Gate**: learns sample-specific fusion decisions with reinforcement learning.

The policy gate uses four fusion actions:

| Action | Fusion strategy |
|---|---|
| `0` | Multiplicative interaction between content and editing logits |
| `1` | Content evidence only |
| `2` | Editing evidence only |
| `3` | Adaptive weighted fusion of both branches |

The final objective combines supervised classification loss with policy optimization loss.

## Datasets

Experiments are conducted on two short-video fake news datasets:

| Dataset | Language | Platform | Fake | Real | Total |
|---|---|---|---:|---:|---:|
| FakeSV | Chinese | Douyin | 1,810 | 1,814 | 3,624 |
| FakeTT | English | TikTok | 1,172 | 819 | 1,991 |

PAGE uses **pre-extracted multimodal features** rather than raw videos, including textual semantic/emotional features, visual features, audio features, OCR-related features, and segment-level temporal features.

## Project Structure

```text
.
├── main.py
├── run.py
├── model/
│   ├── FakingRecipe.py
│   ├── policy_gate.py
│   ├── attention.py
│   └── trm.py
├── utils/
│   ├── dataloader.py
│   ├── Trainer.py
│   └── metrics.py
├── data/
│   ├── FakeSV/data-split/
│   └── FakeTT/data-split/
├── checkpoints/
├── tensorboard/
└── predict_result/
```

## Training

Example for FakeSV:

```bash
python main.py \
  --dataset fakesv \
  --mode train \
  --gpu 0 \
  --use_policy_gate \
  --rl_enabled \
  --rl_method reinforce \
  --rl_policy_loss_weight 0.2 \
  --rl_entropy_coef 0.1
```

For FakeTT, replace `--dataset fakesv` with `--dataset fakett`.

Useful options:

- `--rl_warmup_epochs N`: number of soft-fusion warm-up epochs.
- `--rl_warmup_soft_fusion`: enable soft execution during warm-up.
- `--policy_hidden 256`: hidden dimension of the policy gate.
- `--alpha 0.01 --beta 0.01`: auxiliary losses for the content and editing branches.
- `--best_metric acc`: metric used to select the best checkpoint.

To run the original fixed multiplicative fusion baseline, omit `--use_policy_gate` and `--rl_enabled`.

## Testing

```bash
python main.py \
  --dataset fakesv \
  --mode test \
  --gpu 0 \
  --use_policy_gate \
  --inference_ckp ./checkpoints/fakesv/FakingRecipe_best_epochX.pt
```

## Evaluation

The implementation reports classification accuracy, Macro-F1, Macro-Precision, Macro-Recall, ROC-AUC, and the class-wise classification report.

In the paper, PAGE achieves **86.72% accuracy on FakeSV** and **82.94% accuracy on FakeTT**, demonstrating the effectiveness of sample-adaptive evidence fusion.

## Citation

If this work is useful for your research, please cite:

```bibtex
@inproceedings{mao2026page,
  title={Adaptive Dual-Evidence Fusion via Policy-Driven Hybrid Gating for Multimodal Video Fake News Detection},
  author={Mao, Xiangzhi and Fan, Shiqi and Huang, Jintao and Gao, Chao and Cheung, Yiu-Ming and Wang, Zhen},
  booktitle={Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
  year={2026},
  doi={10.1145/3799682.3840592}
}
```
::: ​​