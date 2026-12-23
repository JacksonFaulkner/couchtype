# landmarks: 21 points per hand per frame

**Pick:** RTMPose-m Hand5 plus its distilled variant on 5 crops per hand, with the other hand masked out. Use it to place hand
crops and as a second input beside them, not as the only input. Image left is the typist's RIGHT hand (video is not mirrored).

`track(clip) -> dict(t_ms[T], xy[T,2,21,2], conf[T,2,21], fixed, tips[T,10,2], tip_conf[T,10], seam_x[T], views)`; hand 0 = typist's left.
Method: MediaPipe boxes every 8th frame; cheapest-path line between the thumbs, grey out the far side; 10 predictions per joint;
a path over time picks the cluster to trust; average within the frame only (no time smoothing); bridge spikes of 1-3 frames.

## Measured (5 of 8 good clips: 0001, 0004-0007; 2164 frames; other 3 stopped by the crash)
| tracker | thumb tip past the line by >8 px | hand mirrored | median tip step, hands still (best-worst finger) |
|---|---|---|---|
| MediaPipe 0.10.21, video mode | 94.6% of frames | 32% | 2.9-18.2 px |
| Apple Vision | 11.7% | 4.9% | 1.0-4.0 px |
| RTMPose-m, one crop, no mask | 35% (2 clips) | 0% | not measured |
| this module | 0.3% (low by design: far side is masked) | 0% | 0.3-0.8 px |

Vertical range in 270 ms windows, median px, still -> typing (Lp Lr Lm Li Lt Rt Ri Rm Rr Rp):
1.0->7.0, 1.1->9.6, 1.6->15.8, 1.1->13.9, 2.3->6.0, 2.5->13.3, 1.6->18.3, 2.1->10.6, 1.1->8.2, 1.1->3.6. Weakest: Rp, then Lt.
Still p95 reaches 3-18 px, so a fixed threshold will misfire; "still" is only 152 frame steps and may include settling.
By eye: the line was right in 24 of 24 frames (2 clips). In 15 frames of clip 0007, mostly picked at jumps over 50 px, no tip was
visibly off its finger and the jumps were real motion. No pixel ground truth, no random sample across clips yet.
Tips sit a little inside the true fingertip. Left thumb confidence is under 0.4 in 1-8% of frames per clip.
Speed: 2.0 ms per crop on the Neural Engine (batch 16); whole clips took minutes under heavy load, clean time unknown.
The video has 1 frame fewer than `frames_ms`; I drop the last, but a one-frame offset is possible. Thread caps were added after the last run.

## Options, ranked for this job (sizes are downloads)
1. [RTMPose-m Hand5](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) 51 MB + [distill](https://huggingface.co/tasmulaev/rtmpose-m-distill) 55 MB. Apache-2.0; training sets have their own terms.
2. [RTMW](https://arxiv.org/abs/2407.08634) x-l, 213 MB, Apache-2.0 code. Best joint score in VERA-Hand; sees both hands at once, but each hand gets few pixels.
3. [FAH-S](https://github.com/noahcao/FAH) 1.04 GB (needs approval), Core ML build, non-commercial weights, SAM and MANO sign-ups. Best author-reported numbers.
4. [WiLoR](https://github.com/rolpotamias/WiLoR) 2.56 GB, CC-BY-NC-ND + MANO; [MLX port](https://huggingface.co/BasinShapers/wilor-mlx) about 50 ms. Steady, but weak 2D.
5. Apple Vision: built in, no download. Fallback only. 6. MediaPipe: 8 MB, Apache-2.0. Boxes only.

Independent: [VERA-Hand](https://arxiv.org/abs/2610.32517), mostly one-hand gestures. Author-run: FAH paper. Neither tests two touching hands typing.
Landmarks vs crops: [HandReader](https://arxiv.org/abs/2505.10267) letters correct, RGB / points / both: 72.0/69.3/72.9, 73.8/72.4/75.6, 92.4/92.7/94.9.
[EgoPressure](https://arxiv.org/abs/2409.02224) contact IoU: RGB 55.7, + predicted pose 56.3, + annotated pose 58.8; no pose-only test.
