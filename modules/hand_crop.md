# hand_crop

Finds both hands and cuts fixed 448x448 crops, one per hand, with the camera distance scaled out.

    r = crop_hands("clip.mp4")               # crops (2,F,H,W) uint8, M (2,F,2,3), seg, ok, t_ms, scale, ...
    uv = to_crop(xy, r["M"][1])              # (F,...,2) image pixels -> right-hand crop; to_frame() inverts
    r = load_cache("DIR/<session>_<clip>.npz")   # same dict, written by --cache

    uv run --no-project --python 3.12 --with mediapipe==0.10.21 --with opencv-python-headless \
      python modules/hand_crop.py data/*/*.mp4 --cache DIR [--preview DIR] [--scale 0.75] [--color]

Axis 0 is the user's own (left, right) hand. Their right hand is on the image left (checked against
readable text on clothing). Set `mirrored=True` for flipped video.

## How it works
1. MediaPipe Hands runs on every 4th frame, without tracking. If only one hand is found it looks again beside it.
2. Detections are assigned to a hand by image position, not by MediaPipe's label.
3. One scale per clip: palm width (index to pinky knuckle) becomes 160 px.
4. The window is constant. It moves only if the 2 s median knuckle position shifts by half a palm for over 1 s,
   which starts a new `seg` id. It never follows taps or row reaches, so those stay visible as motion.

## Measured on 37 clips (23 far, 14 close-up)
- Both hands located in all 37. Crop movement is 0 within a segment, by construction. A box following
  MediaPipe's knuckles every 4th frame would move a median 3-19 crop px per step.
- 34 clips have one segment per hand. `030722/0000` jumps at 1.0 s, `031934/0002` at 2.4 s,
  `033037/0000` seven times up to 9.9 s, while the hands and camera settle.
- Scale is 0.73-0.92 far and 0.49-0.59 close-up. Zooming two clips to 0.65x and 1.35x gave a scale within 5%.
- Cache: 4-16 s (median 7.6) and 28-151 MB (median 66) per clip, 2.7 GB for all 37. JPEG q95, error about 1 grey level.

## Limits
- Scale spans 18% within one close-up session; pose or real distance, not separated. Pass a session
  median with `--scale` if clips must match exactly.
- Scale is one number per clip, so the first 10 s of `033037/0000`, where the distance changes, are scaled wrongly.
- Camera or cushion motion is not removed.
- `tracks` are raw MediaPipe points. They often skip the pinky and label every finger one off, and put the right
  thumb tip on the left hand. Use them for position only.
- `t_ms` comes from the video and starts at 0. Frame counts differ from `frames_ms` (by 27 in `033037/0002`).
- OpenCV 5.1 decodes these clips about 3 grey levels differently from 4.11. Use one version throughout.
