# ctc_model: hand video and/or finger tracks -> per-frame log-probs (blank, a-z, space)

**Status: the pipeline trains, but it cannot read unseen typing yet.** Commands are in the `ctc_model.py` docstring.
Network (1.1 M weights): one small CNN shared by both hands (one mirrored), five temporal convolutions (about 1 s of context), CTC.
Input: fixed 448 px box per hand at 112 px, clip mean removed, plus two-frame change. Options: `hand_crop.py` crops, `landmarks.py` tips.

## Results so far (greedy, no language model, one seed)
| Test | Scored on | CER |
|---|---|---|
| Overfit 8 real clips | TRAINING clips | 0.000 (memorised; shows the plumbing works) |
| Train on 23 clips (2 sessions), 600 steps | TRAINING clips (8 of them) | 0.761 |
| same | validation session, 9 clips (picked the checkpoint) | 0.858 best |
| same | HELD-OUT session, 5 clips | **0.814; guessing without video scores 0.755** |
| Synthetic tracks, 30 prompts | 40 unseen SYNTHETIC prompts | 0.183 (says nothing about real hands) |

It was also undertrained, so this neither proves nor rules out signal in the video. Pretraining, the crop/track
adapters and checkpoint inference have not been run. The 100+ prompt synthetic runs did not finish.
Trap: torch 2.3.1 (what a bare `--with torch` gave here) returns wrong MPS gradients for `Conv1d` in this layout.
The module uses `Conv2d`; use `torch>=2.6` and run `--check` in any other MPS training code.

## Recipe
1. Fix labels first. StegoType found errors in over 40% of open-loop transcripts. Add "I slipped, redo" after each prompt.
2. Best extra data: a real keyboard with logged keys, same camera and seat. It gives true text and key times. Then move to
   the cushion by self-labelling, as TypeNet did. The keyboard-to-cushion gap for this camera is untested.
3. Compare three inputs on the same whole-session split: this small CNN, finger tracks, frozen DINOv2 ViT-S/14 on hand crops
   (21 M weights, Apache 2.0) with a small temporal head. V-JEPA 2 keeps motion better but starts at 80 M (2.1) or 300 M.
4. Pretrain on our own footage only after there are hours of it; SHuBERT used about 984 h. Use synthetic data for tests only.
5. Wrong labels: plain CTC now. Once held-out CER beats the blind score, flag prompts with poor alignment for the user to
   check, scoring each with a model that did not train on it. Then try BTC/OTC loss (k2/icefall), which tolerates wrong labels.
6. Decode with `decoder.py`. Always report the blind score, and CER with and without the language model.

## How many prompts (47 characters, about 15 s of typing each) - judgement, not measurement
| Milestone on a held-out session | Prompts | Typing time |
|---|---|---|
| Beats the blind score | 60-200 | 15-50 min |
| 30% CER, no language model | 150-600 | 40 min-2.5 h |
| 10% CER, with language model | 600-2,000+, may never happen with this camera | 2.5-8+ h |

Sources: emg2qwerty arxiv.org/abs/2410.20081, fingerspelling arxiv.org/abs/1609.07876,
StegoType keithv.com/pub/stegotype, TypeNet mlanthology.org/wacv/2022/maman2022wacv-typenet, BTC arxiv.org/abs/2306.01031, OTC arxiv.org/abs/2309.15796, SHuBERT arxiv.org/abs/2411.16765.
