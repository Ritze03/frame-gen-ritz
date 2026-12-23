# frame-gen-ritz

Frame generation that works from the images alone: a set of Vulkan compute shaders behind a small C++ API. It takes two real frames and generates the frames in between, with no motion vectors or depth from the game.

It was written for gamescope-ritz (a gamescope fork), where it runs on the game's image before scaling and before overlays such as the cursor or the performance HUD are drawn on top. A WebGL2 backend covers V1, V2 and the learned motion estimate.

frame-gen-ritz is original code. It is not derived from other frame-generation projects or FidelityFX source.

## The idea

For each pair of real frames, motion is estimated once. From that estimate any number of in-between frames can be made, each at its own time between the two. Where the estimate cannot be trusted, the output shows the nearer real frame or smears along the motion (depending on the version) and does not guess a sharp picture. The aim is that motion looks smoother.

## Motion versions

Pick one with `Settings::motionVersion`; V1 is the default. "Hybrid" means the blend weights come from a small neural net (`v3Blend` = 1, smoother in-between motion, or 2, a steadier picture with fewer ghost edges); it works on 8-bit and 10-bit RGB only.

| Version | What it does, and when to pick it | Vulkan | WebGL2 |
|---|---|---|---|
| V1 | Block motion search; holds the nearer real frame where unsure. Low cost. | yes | yes |
| V2 Performance | Moves image parts along a smoothed motion field and stretches over gaps. The lowest cost. | yes | yes |
| V2 Quality | V2 with per-pixel edges, occlusion handling and blur where unsure (V2's default mode). | yes | yes |
| V3 | Motion in both directions, occlusion and fill; smears where unsure. For GPU time to spare. | yes | no |
| V3 Hybrid | V3 with a learned blend. | yes | no |
| V3.5 | V3 with a new motion detection (`v3Motion` = 1), designed to follow camera motion more closely. | yes | no |
| V3.5 Hybrid | V3.5 with a learned blend. | yes | no |
| V4.0 (experimental) | New motion core and picture stage; cheaper than V3 at 2x to 4x. Picture quality not yet measured. | yes | no |
| V4.0 Hybrid (experimental) | V4.0 with the learned blend. | yes | no |
| Learned | V1 with its motion search replaced by a small neural net. Opt-in; costs more than V1. | yes | yes |

## Cost

GPU milliseconds per real frame pair (one estimate plus all generated frames), lower is cheaper. RX 7900 XTX (RADV), library 45d672f, 8-bit, default settings, `fgtest --bench 60`, one real pair from a game recording scaled to each size, median of 3 alternating rounds, spread at most about 4 %. "Perf" is `flowScale` 4 (motion estimated at a quarter of the resolution).

| Version | 1280x960 2x | 1080p 2x | 1440p 2x | 1080p 4x | 1080p 2x Perf |
|---|---|---|---|---|---|
| V1 | 0.26 | 0.36 | 0.52 | 0.52 | - |
| V2 (Quality) | 0.23 | 0.34 | 0.53 | 0.59 | - |
| V3 | 0.75 | 1.13 | 1.90 | 1.66 | 0.60 |
| V3 Hybrid | 0.80 | 1.20 | 2.04 | 1.88 | 0.67 |
| V3.5 | 0.97 | 1.48 | 2.32 | 2.02 | 0.82 |
| V3.5 Hybrid | 1.02 | 1.56 | 2.44 | 2.24 | 0.89 |
| V4.0 | 0.65 | 1.00 | 1.58 | 1.61 | 0.64 |
| V4.0 Hybrid | 0.70 | 1.08 | 1.69 | 1.82 | 0.73 |
| Learned † | not measured | 1.30-1.66 | 2.70-4.20 | not measured | n/a |

† Learned was measured in older sessions (`fgtest --bench 100 --mult 2`, 8-bit, the net e2v5), shown as ranges over them. V1 took 0.30-0.46 ms at 1080p there, so these figures are not exactly comparable with the other rows. It was not measured at 1280x960 or 4x, and has no Perf mode (it needs `flowScale` 2). Its values above 2x are calculated by adding V1's cost per further frame (0.08 ms).

V4's code has changed since that measurement, so its cost today may differ slightly.

![2x GPU time per real frame pair for each version at 1280x960, 1080p and 1440p; Learned as ranges from older sessions, not measured at 1280x960; the numbers are in the table above](docs/cost-resolution.svg)

### Higher multipliers (1080p)

![GPU time per real frame pair at 1080p from 2x to 8x for each version; 2x and 4x measured, the rest calculated; Learned as a range from older sessions, measured at 2x only; the numbers are in the table below](docs/cost-multiplier.svg)

Only 2x and 4x were measured; no run above 4x exists. Values in *italics* are calculated from the cost model (one estimate plus N-1 generated frames): `cost(N) = c2 + (N-2) * (c4 - c2) / 2`.

| Version | 2x | 3x | 4x | 5x | 6x | 7x | 8x |
|---|---|---|---|---|---|---|---|
| V1 | 0.36 | *0.44* | 0.52 | *0.60* | *0.68* | *0.76* | *0.84* |
| V2 (Quality) | 0.34 | *0.47* | 0.59 | *0.72* | *0.84* | *0.97* | *1.09* |
| V3 | 1.13 | *1.40* | 1.66 | *1.93* | *2.19* | *2.46* | *2.72* |
| V3 Hybrid | 1.20 | *1.54* | 1.88 | *2.22* | *2.56* | *2.90* | *3.24* |
| V3.5 | 1.48 | *1.75* | 2.02 | *2.29* | *2.56* | *2.83* | *3.10* |
| V3.5 Hybrid | 1.56 | *1.90* | 2.24 | *2.58* | *2.92* | *3.26* | *3.60* |
| V4.0 | 1.00 | *1.31* | 1.61 | *1.92* | *2.22* | *2.53* | *2.83* |
| V4.0 Hybrid | 1.08 | *1.45* | 1.82 | *2.19* | *2.56* | *2.93* | *3.30* |
| Learned † | 1.30-1.66 | *1.38-1.74* | *1.46-1.82* | *1.54-1.90* | *1.62-1.98* | *1.70-2.06* | *1.78-2.14* |

Each extra generated frame costs V4.0 about 0.31 ms and V3 about 0.27 ms, so V4.0's advantage shrinks with the multiplier: by the calculated values the two are about equal at 5x, and V3 is cheaper from 6x on.

### V2 Performance and `learnedHalf`

These come from other sessions and are not directly comparable with the tables above.

- Learned with `learnedHalf` (fp16 activations), 2x: 1080p 1.00-1.28 ms, 1440p 1.75-1.98 ms.
- 1080p 2x / 3x / 4x: V2 Performance 0.174 / 0.247 / 0.298 ms, against V1 0.302 / 0.380 / 0.438 and V2 Quality 0.261 / 0.364 / 0.432.

## Picture quality

PSNR against real in-between frames, higher is closer. Each paragraph is its own test set; do not compare numbers between them.

**V1, three 120 fps clips** (mean dB; "dup" repeats the nearer real frame, which is what you see without frame generation). Measured with the Python reference, which the GPU matches within 0.01 dB on 10 frame pairs.

| Clip | 2x dup / V1 | 3x dup / V1 | 4x dup / V1 |
|---|---|---|---|
| Clip 1 | 24.36 / 31.33 | 23.97 / 29.18 | 23.25 / 27.49 |
| Clip 2 | 25.88 / 30.63 | 26.23 / 29.86 | 25.13 / 28.28 |
| Clip 3 | 24.38 / 29.86 | 24.19 / 28.37 | 22.99 / 26.02 |

- **Nine real pairs** (1080p): V3 28.19 dB, V2 Quality 27.19 dB.
- **V3.5 against V3**, held-out and real-scene pairs in five groups: between +0.007 and +0.41 dB per group.
- **23 held-out pairs, V3 blends:** rule 31.27 dB, Fluidity 31.19, Consistency 31.08. The learned blends are tuned for how motion looks, not for PSNR.
- **Learned:** +0.31 dB over V1 on a separate set of 14 clips.
- **V4.0:** no quality measurement yet.

## Features

- **Static UI protection:** keeps a crosshair, or the whole static HUD, at its exact real pixels.
- **Motion blur:** averages 2-16 generated sub-frames per output, with or without frame generation.
- **Formats:** 8-bit RGBA/BGRA, 10-bit RGB, half-float (SDR and HDR, scRGB), NV12 and P010.
- **Pacing** (`gpu/pacing.h`): which frame to show when, fixed 2x-8x or a target frame rate, a GPU-cost guard, and video with timestamps.
- **Lag-spike buffer** (off by default): a small adaptive delay, so that a hitch is filled with generated frames instead of freezing.
- **Mouse warp** (`Settings::mouseTurn`; V4 only, experimental, off by default): turns the finished frame by the mouse motion since, so the view follows the hand sooner. Its GPU cost is not measured.

## Build and use

Requirements: Meson, Ninja, the Vulkan headers and loader, and `glslangValidator`.

```sh
cd gpu
meson setup build
ninja -C build
```

This builds the static library `framegen` (shaders embedded as SPIR-V) and the test tools. The library records into your command buffer; it never submits work or touches queues.

```cpp
#include "framegen.h"

framegen::InitInfo info;
info.phys = physicalDevice;
info.device = device;
info.gdpa = vkGetDeviceProcAddr;
info.width = w; info.height = h;                        // at least 16 x 16
info.viewFormat = VK_FORMAT_B8G8R8A8_UNORM;             // never an _SRGB view
info.getMemProps = vkGetPhysicalDeviceMemoryProperties; // required
framegen::Interpolator fg;
if (!fg.init(info)) { /* no frame generation; fg.initError() says why */ }

// per command buffer
fg.beginFrame();

// 2x
bool ok = fg.record(cb, prevView, currView, outView);   // t = 0.5

// or N x: one estimate per real pair, one synth per generated frame
fg.recordEstimate(cb, prevView, currView);
for (int k = 1; k < N; ++k)
    slotOk[k - 1] = fg.recordSynth(cb, prevView, currView, outView[k - 1], float(k) / N);
```

Images must be in `VK_IMAGE_LAYOUT_GENERAL`. Show an output only if its call returned `true`. [TECHNICAL.md](TECHNICAL.md#using-the-library) has the full contract.

## Limitations

- A generated frame needs the next real frame, so interpolation adds latency.
- Translucent, moving or changing HUD elements can show artifacts.
- Repeating structures (stairs, fences) under fast motion can lock onto the wrong period.
- A low base frame rate means more motion between real frames and more visible fallbacks or smear.
- V4 and Mouse warp are experimental; their automated GPU tests are still to be run.

## Documentation

- **[TECHNICAL.md](TECHNICAL.md)**: how it works, how to build it into a host, every setting, formats, pacing, tests.
- [INTEGRATION.md](INTEGRATION.md): the full integration contract with gamescope-ritz, and detailed costs.
- [gpu/V3.md](gpu/V3.md) and [gpu/V4.md](gpu/V4.md): design of V3 / V3.5 and V4.
- [webgl/README.md](webgl/README.md): the WebGL2 backend.
- [ML-FG-TESTING.md](ML-FG-TESTING.md): test record of the learned motion estimate.

## License

MIT, see [LICENSE](LICENSE).
