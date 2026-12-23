# Technical details

How frame-gen-ritz works and how to build it into a host. Overview and measurements: [README.md](README.md). The full gamescope-level contract: [INTEGRATION.md](INTEGRATION.md). The authoritative API comments: `gpu/framegen.h` and `gpu/pacing.h`.

## Contents

- [How it works](#how-it-works)
- [Motion versions](#motion-versions)
- [Using the library](#using-the-library)
- [Settings](#settings)
- [Formats](#formats)
- [Static UI protection](#static-ui-protection)
- [Motion blur](#motion-blur)
- [Pacing](#pacing)
- [Mouse warp](#mouse-warp)
- [Testing and benchmarking](#testing-and-benchmarking)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)

## How it works

This section describes V1; the other versions change the motion estimate and the synthesis.

Motion is estimated on luma at half resolution (`flowScale` 2) over an image pyramid. The vectors are *bilateral*: for each 8x8 block of the in-between frame, the search finds a half-vector `h` that minimises the difference between `prev[q - h]` and `curr[q + h]`. The vectors therefore already sit on the output frame's grid, so there is no splatting and there are no holes. Both frames are warped to time `t`; where the two warped frames disagree, the output falls back to the nearer real frame.

Per real frame pair (`recordEstimate`):

1. Luma at flow resolution (`luma.comp`), then a 2x2-average pyramid (`down.comp`).
2. Per level, coarse to fine: seed candidates per block (parents, zero vector, global median vector of the previous level; `medhist.comp`), then an integer search around the best seed, ±6 px at the coarsest level and ±2 px below it (`searchRadiusTop`, `searchRadius`), with a penalty per step (`search.comp`).
3. 3x3 median of the block vectors (`median3.comp`).
4. Finest level: sub-pixel refinement at 1/2 and 1/4 px (`subpix.comp`). A scene cut is detected when the mean block SAD is too high.
5. Per-pixel vector choice from the smooth field, the pixel's own and neighbouring blocks, and the zero vector. A small bonus for the zero vector keeps static HUD elements in place (`pixfield.comp`).

Per generated frame at time `t` (`recordSynth`, cheap):

6. For `t != 0.5`, look up the field at time `t` (`lookup.comp`). Warp both frames and compute the per-pixel mismatch (`error.comp`).
7. Turn the 7x7-averaged mismatch into a trust ramp and blend the warped frames, `(1-t)·prev + t·curr`, falling back to the nearer real frame where trust is low (`resolve.comp`).
8. Show the whole nearer real frame on a scene cut or when more than 15 % of the pixels are untrusted (`fallback.comp`).

"Nearer real frame" means `prev` for `t <= 0.5` and `curr` otherwise. The docstring of `proto/interp.py` has the full pass description.

## Motion versions

`Settings::motionVersion` selects `V1` (default), `V2`, `V3`, `V4` or `Learned`. All run every format. A switch at run time drops the current estimate: `recordSynth` returns `false` until the next `recordEstimate`. The first switch to a version creates its pipelines and buffers (no GPU wait); `releaseUnusedMotion()` frees those of unselected versions.

### V1

The algorithm above, frozen: output byte-identical to a library without the version choice.

### V2

A "morphing" interpolator: image parts are moved along a smoothed motion field and gaps are filled with stretched content. There is no local hold; only the whole-frame scene-cut / flick fallback remains. Single generated frames can look distorted; it is tuned for how it looks in motion. Latency is the same as V1's. `v2Mode` picks the mode, and switching it keeps the current estimate:

| Mode | What it does |
|---|---|
| `Quality` (default) | Performance's field plus an edge-aware per-pixel field, a static-overlay (HUD / subtitle) mask, coverage (which real frame still sees each spot) so the blend leans to the visible side, and blur along the motion where the two frames still disagree. |
| `Performance` | The cleaned block field (re-pick among neighbours, vector median, bilateral smoothing), upsampled, and one full-resolution two-tap gather. |

`v2StaticMask` (default on) keeps HUD, text and static overlays in place in both modes, including semi-transparent panels and inverted-colour crosshairs that `CrosshairV2` cannot lock on. Block-vector candidates are tried where the two taps disagree, and a tap outside the frame takes the other tap. V2 needs compute subgroups of at least 16 lanes with the basic, vote, arithmetic, shuffle and clustered operations.

### V3

Estimates motion in both directions, finds the pixels hidden in one of the two frames, fills the vectors in those strips from their neighbours, and builds each generated pixel from both real frames along both vectors. Where it cannot trust the motion it smears along the motion: it never holds a patch of a real frame, and the only real frame it shows is a whole-frame scene cut. The estimate is a 6-level pyramid search with an exhaustive top level (reach at least 512 px between the two real frames at 1080p, `flowScale` 2; about 768 px through a wide search on unreliable blocks), a camera-motion fit, a soft per-pixel field at the edges and an occlusion measure. It needs only Vulkan 1.2 core compute. Design and passes: [gpu/V3.md](gpu/V3.md).

A pair whose two frames do not correspond at all (a frame of another scene, a cleared buffer) is always treated as a scene cut; no setting switches this off (INTEGRATION.md, "Frames that do not correspond").

It ignores `trustLow`, `trustHigh`, `sceneCutSad`, `smoothBonus`, `searchPenalty`, `searchRadius`, `searchRadiusTop`, `pyramidMinSide`, `subpixel` (the last five reach V2's estimate while `v3Guard` is on), `learned*` and `v2Mode`. It reads `flowScale`, `hudBonus` (a bonus for the zero vector where the two frames agree and the surroundings move), `globalFallback` (as the "estimate failed" threshold), `v2StaticMask`, the `ui*` settings, `blurSamples` and the `v3*` settings.

Optional switches, all off by default:

- `v3Guard`: V2 Quality's motion estimate also runs and corrects (`Guard`: where it explains the two frames better) or replaces (`V2Motion`: everywhere) V3's motion. About +0.34 / +0.31 ms per pair at 1080p and 14 MiB; needs V2's device requirement. On nine real pairs: Guard and Off both 28.19 dB, V2 Quality 27.19. It helps a held gun, a helmet edge, a frame-edge strip and a radar; a minimap can get worse.
- `v3ColourWindow` (experimental): colour-weighted matching windows. About +0.05 ms. Sharpens a moving object of clear colour on a busy background (one clip +0.3 dB), breaks areas next to large flat dark regions (another -1.1 dB).
- `v3DetailSplit` (experimental): fine detail from one frame only. About +0.06 ms per generated frame. Closes about 9 % of the sharpness gap to the real middle frame, -0.03 dB PSNR, flicker +0.1 to +0.6 %.

### V3.5 (`v3Motion` = 1)

V3 with a different motion detection: a texture-weighted camera model, regional camera models and a colour-weighted, aperture-aware regularisation of the block field, then a smooth dense pass. Occlusion, synthesis, Guard, blur and UI protection are V3's. It runs every format and any multiplier; `v3ColourWindow` is ignored while it runs. It adds about +0.30 to +0.39 ms per pair at 1440x1080 / 1080p Quality and +0.15 to +0.22 ms at `flowScale` 4 (2x). The first switch compiles five pipelines (about 0.43 s with an empty shader cache). `v3MotionActive()` says whether it runs. Details: [gpu/V3.md](gpu/V3.md) 3.18, measurements in `motion/README.md`.

### Hybrid (learned blend, `v3Blend`)

For V3, V3.5 and V4: the synthesis weights come from a small per-pixel net instead of the hand-written rule. 1 = Fluidity (`kV3BlendFluidity`, smoother in-between motion), 2 = Consistency (`kV3BlendConsistency`, fewest ghost edges and the most stable picture, softer edges, motion looks closer to repeated frames). RGBA8 / BGRA8 and RGB10 only; otherwise, or with `v3DetailSplit` on (V3), the rule is used (`v3BlendActive()`). No re-estimate is needed. The weights are baked in at build time (`gpu/ml/blend/export_glsl.py`); training history is in `blend/`.

### V4.0 (experimental)

V3's frame with a different motion core and picture stage: it matches small texture codes, keeps up to three motions per block with error bars, lets unsure blocks lean on their neighbours, on larger areas and on the last pair's motion, decides edges per flow pixel, and blurs only as far as the position error reaches. V4.0 is `v3Blend` 0, V4.0 Hybrid `v3Blend` 1 or 2 (the nets were trained on V3.5's motion). Design: [gpu/V4.md](gpu/V4.md).

It reads `v3Blend`, `v3Smear` (which also scales its own blur), `v3OcclSoft`, `v3Unsure`, `v3SceneCut`, `hudBonus`, `v2StaticMask`, `globalFallback`, `flowScale`, `uiProtection` and the blur settings; it ignores `v3Motion`, `v3Guard`, `v3ColourWindow`, `v3DetailSplit` and what V3 ignores. The memory of the last pair needs nothing from the host.

It has been used in games. Its automated GPU tests, formats other than RGBA8, motion blur and picture quality are still to be checked. Its cost in the README was measured before later changes (UI handling, the synthesis, Mouse warp).

### Learned

V1 with its motion search replaced by a 5-level conv net on the flow-resolution luma; V1's synthesis, fallbacks, blur and UI protection are unchanged. It needs `flowScale` 2. The library embeds one net, `LearnedNet::E2v5` (the only accepted value; weights 0.4 MB, 95,530 of them). Two near-identical frames (mean difference ≤ 0.6 levels) skip the net and get a zero field.

- `learnedZeroTest` (default on): sets a vector to zero where the zero vector matches about as well, which keeps static HUD from being dragged. About +0.005 ms.
- `learnedStaticGuard` (default off): shows the plain time mix where both frames are locally identical and the motion is small. About +0.05 ms per generated frame.
- `learnedHalf` (default off): fp16 activations.

Memory on top of V1: 1080p 100 + 11 MB, 1440p 177 + 20 MB (activations halved with `learnedHalf`). Cost: 1080p 2x 1.30-1.66 ms (fp16 1.00-1.28) against V1's 0.30; 1440p from 2.70 ms (1.75-1.98) against 0.45. Parity and known issues: [ML-FG-TESTING.md](ML-FG-TESTING.md).

### Cost of multipliers

One estimate per pair plus one synthesis per generated frame. The README's 3x and 5x-8x values are a straight line through the measured 2x and 4x. Older measurements that include 3x put it up to about 5 % above that line for V1 and V2 at `flowScale` 2 (up to 8 % at `flowScale` 4), and within 1 % for V3.

## Using the library

Plain Vulkan, no host types. The library records into your command buffer; it never submits and never touches queues. `gpu/framegen.h` states the contract of every call.

### 1. Device and images

- Shaders target Vulkan 1.2.
- RGB10, NV12 and P010 need the device feature `shaderStorageImageExtendedFormats`. V2 (and `v3Guard`) needs the subgroup operations listed above.
- All views are 2D, single mip and layer, the size given at init, in `viewFormat` (8-bit UNORM for RGBA8, never `_SRGB`; two plane views per `Frame` for NV12 / P010), in `VK_IMAGE_LAYOUT_GENERAL` on entry and exit.
- `prev` / `curr` need SAMPLED usage and must already be readable. `out` needs STORAGE usage and is owned by you.

### 2. Init

```cpp
framegen::InitInfo info;
info.phys = physicalDevice;
info.device = device;
info.gdpa = vkGetDeviceProcAddr;
info.width = w; info.height = h;                         // >= kMinSize (16)
info.viewFormat = VK_FORMAT_B8G8R8A8_UNORM;
info.getMemProps = vkGetPhysicalDeviceMemoryProperties;  // required
info.getFormatProps = vkGetPhysicalDeviceFormatProperties;   // optional: check non-RGBA8 support
info.getProps2 = vkGetPhysicalDeviceProperties2;         // optional: check V2's subgroups and size limits
info.settings.motionVersion = framegen::MotionVersion::V3;
framegen::Interpolator fg;
if (!fg.init(info)) { /* fg.initError() says why */ }
```

Also in `InitInfo`: `pipelineCache`, `transfer` and `linearWhiteNits` (RgbaF16), `yuvMatrix` (default BT.709) and `yuvFullRange` (default false) for NV12 / P010.

### 3. Record

Call `beginFrame()` once per command buffer. Then `record(cb, prev, curr, out, t = 0.5)`, or once `recordEstimate(cb, prev, curr)` per real pair and `recordSynth(cb, prev, curr, out, t)` with `t` in (0, 1) for every output.

- A `record*()` call returns `false` and records nothing if the object is not initialised, `t` is out of range, or a descriptor ring is full: at most `kSetRing` (32) estimates and 32 synths per `beginFrame()`, and also in total over all not-yet-retired submissions. With `v3Guard` an estimate takes two; a turned synth (Mouse warp) takes two synth sets. UI protection uses a third ring of `kUiSets` (64) with the same rule.
- `recordSynth` also fails without a matching `recordEstimate` (same views). Present an output only if its call returned `true`.
- A synth ends with a compute-to-compute barrier only. Other consumers of `out` (fragment, transfer) need your own barrier.
- Not thread-safe. All records of one `Interpolator` go to one queue, in recording order.

### 4. Change and tear down

- `setSettings()` changes runtime settings for every later record, with no wait. It returns `false` and changes nothing on invalid values (`settingsError()` says why).
- `flowScale` and `pyramidMinSide` change only through `reconfigure()`.
- `resize()`, `destroy()`, a second `init()`, `reconfigure()` with a structural change and `releaseUnused*()` free resources that earlier records use: wait until those have retired.
- `resize()` can change `viewFormat` only within one format class (BGRA8 <-> RGBA8); another format needs `init()`.

## Settings

`framegen::Settings`, passed in `InitInfo::settings` or to `setSettings()`. All are runtime except those marked structural. `Interpolator::validate()` checks the ranges; levels are 8-bit levels (0-255) in every format. With the default values, V1's output is byte-identical to the library before settings existed. INTEGRATION.md lists per-setting costs and a suggested user-facing subset.

### General and V1

| Field | Default | Range and effect |
|---|---|---|
| `motionVersion` | `V1` | `V1`, `V2`, `V3`, `V4`, `Learned`. |
| `v2Mode` | `Quality` | V2: `Quality` or `Performance`. Keeps the estimate. |
| `v2StaticMask` | true | Static-overlay mask of V2, V3 and V4. From the next estimate. |
| `trustLow`, `trustHigh` | 12, 40 | 0-255, `trustHigh >= trustLow + 1`. Mismatch where the per-pixel fallback starts and is complete. Lower = fewer ghosts, more held pixels. |
| `globalFallback` | 0.15 | (0, 1]. Share of untrusted pixels above which the whole frame is the nearer real frame. 1 = off. |
| `sceneCutSad` | 30 | (0, 255]. Mean block SAD above which a pair is a scene cut. 255 = off. |
| `hudBonus` | 1.0 | 0-255, useful 0-4; 0 = off. Zero-vector bonus that keeps static HUD in place; too high can freeze slow motion. V1, V3, V4 (in V3 only on evidence of stillness, so slow pans keep moving). |
| `smoothBonus` | 0.5 | 0-255, useful 0-2. Higher = calmer, softer motion edges. |
| `searchPenalty` | 0.5 | 0-255, useful 0.25-2. Search cost per pixel step: higher = steadier on flat or repetitive areas, lower = follows small fast detail. |
| `searchRadius` | 2 | 1-12. V1 and V2: vectors tried within ± this of the seed on every level below the coarsest. Above 6 a wider, costlier shader. |
| `searchRadiusTop` | 6 | 1-12. The same at the coarsest level. |
| `subpixel` | true | 1/2 + 1/4 px refinement. Off saves about 0.04-0.06 ms per pair, slightly softer on slow pans. |
| `flowScale` | 2 | **Structural.** 1, 2 or 4: motion estimation at 1/flowScale resolution. 4 is much cheaper but can miss thin, fine motion; 1 costs much more and was not better on the test clips. `Learned` takes 2 only. |
| `pyramidMinSide` | 48 | **Structural.** 16-256. Levels are added while the smaller side of the next is at least this many flow pixels. Smaller = longer reach, more cost, more wrong coarse matches. V1 and V2 (V3 builds its own pyramid). |

With n pyramid levels the finest level reaches `searchRadiusTop * 2^(n-1) + searchRadius * (2^(n-1) - 1)` flow pixels: the defaults give 4 levels and 62 flow pixels at 1080p `flowScale` 2, about 250 px between the real frames. At the default reach settings, two passes clip very long vectors on very large frames (parent vectors beyond 127 px in the per-level median, half-vectors beyond 127.75 flow px in V2 Quality's coverage); with a non-default reach they switch to wide variants where needed. Long vectors cost time mostly in the search: at 1080p, radius 12 / 12 and `pyramidMinSide` 16 take about 1.3 ms per pair instead of 0.3. V2's overlay walk grows with the vector (about +0.03 ms at 100 flow px, +0.3 ms at 300 at `flowScale` 1). `gpu/shifttest.py` checks known 400 and 600 px shifts.

### V3, V4 and Learned

| Field | Default | Range and effect |
|---|---|---|
| `v3Smear` | 0.35 | 0-1. Smear strength where unsure; 0 = none (V4: also its own blur). |
| `v3OcclSoft` | 1.0 | 0.25-4. Width of the occlusion ramp. |
| `v3Unsure` | 1.0 | 0.25-4. Trust in poor matches. |
| `v3SceneCut` | 0 | 0-4. Histogram divergence above which a pair is a scene cut. 0 = never: a held frame on a fast pan looks like a stutter; a true cut then shows one blended frame. |
| `v3ColourWindow` | false | V3, experimental. From the next estimate. |
| `v3DetailSplit` | false | V3, experimental. From the next synth. |
| `v3Blend` | 0 | 0-2. Learned blend (Hybrid). From the next synth. |
| `v3Motion` | 0 | 0-1. V3 only: 1 = V3.5. From the next estimate. |
| `v3Guard` | `Off` | V3: `Off`, `Guard`, `V2Motion`. From the next estimate. |
| `learnedNet` | `E2v5` | Learned: the only value. |
| `learnedHalf` | false | Learned: fp16 activations. |
| `learnedZeroTest` | true | Learned: zero-motion test. From the next estimate. |
| `learnedStaticGuard` | false | Learned: static guard. From the next synth. |

The switches are byte-identical to the library without them when off.

### UI protection

| Field | Default | Range and effect |
|---|---|---|
| `uiProtection` | `Off` | `Off`, `Crosshair`, `WholeScreen`, `CrosshairV2`. A change of mode or box drops the estimate. |
| `uiBoxHeightFrac` | 0.025 | 0-1. Box = square of side `round(height * frac)`, clamped to [8, min(w, h)]. 0 = legacy area box. |
| `uiBoxWidth`, `uiBoxHeight` | 0, 0 | 0-16384 px; 0 = from the fraction. Clamped to [4, frame]. |
| `uiBoxOffsetX`, `uiBoxOffsetY` | 0, 0 | -16384 to 16384 px from the frame centre (+x right, +y down). |
| `uiCrosshairArea` | 0.03 | (0, 1]. Deprecated, used only when `uiBoxHeightFrac` is 0: square of side `sqrt(area * w * h)`, clamped to [32, min(w, h)]. |
| `uiStillFrames` | 8 | 1-255 consecutive still real frames before a pixel is protected. |
| `uiStillThreshold` | 3.5 | 0-255 levels a channel may move and still count as still. |
| `uiInpaintReach` | 12 | 1-16 px walk of the inpaint. |
| `uiMaxStillFraction` | 0.75 | (0, 1]. WholeScreen: above this still share outside the box, the whole-screen passes are skipped for that frame. 1 = never. |
| `uiContrastThreshold` | 20 | 0-255. CrosshairV2: minimum local contrast to enter the mask; 0 = no gate. |
| `uiLeaveFrames` | 4 | 1-255. CrosshairV2: changed frames before a pixel leaves. |
| `uiReentryFrames` | 2 | 0-255 (0 = off). CrosshairV2: frames in its last confirmed colour before a pixel re-enters at once. |
| `uiEstimateFill` | false | CrosshairV2: also hide the UI from the motion estimate. |
| `uiHistory` | 3 | 3-65 observed frames kept. With the lag-spike buffer set it to `Pacer::HistoryDepth()`. Lowering keeps the memory until `releaseUnusedUi()`. |

### Blur, debug and Mouse warp

| Field | Default | Range and effect |
|---|---|---|
| `blurSamples` | 0 | 0 or 1 = off, 2-16 sub-frames for `recordSynthBlur()`. |
| `blurWeights` | `Gaussian` | `Even` or `Gaussian` (window ends at 2 sigma). |
| `debugView` | `Off` | `Off`, `Motion` (tint: hue = direction, strength = magnitude), `UiMask`, `UiClean`, `Held` (Mouse warp: what does not follow the mouse). Drawn last over generated frames; nothing on NV12 / P010. See INTEGRATION.md "Debug views". |
| `mouseTurn` | false | [Mouse warp](#mouse-warp). |
| `mouseFocal` | 2/3 | 0.1-10: focal length / picture height, `0.5 / tan(vertical fov / 2)`. 2/3 = Source games at fov 90. |

## Formats

Chosen once at `init()` by `InitInfo::viewFormat`:

| `Format` | `viewFormat` | Frame |
|---|---|---|
| `Rgba8` | `B8G8R8A8_UNORM`, `R8G8B8A8_UNORM` | one view |
| `Rgb10` | `A2B10G10R10_UNORM_PACK32`, `A2R10G10B10_UNORM_PACK32` | one view |
| `RgbaF16` | `R16G16B16A16_SFLOAT` (`transfer`: encoded, or linear / scRGB with `linearWhiteNits`, default 80) | one view |
| `Nv12` | `R8_UNORM` (Y; chroma `R8G8_UNORM`) | `Frame{Y view, CbCr view}` |
| `P010` | `R16_UNORM` (Y; chroma `R16G16_UNORM`; 10 bits in the high bits) | `Frame{Y view, CbCr view}` |

- Every motion version runs every format, SDR and HDR; highlights are interpolated, never clipped.
- **Thresholds keep their meaning.** Level settings stay in 8-bit levels: 10-bit codes / 4, PQ codes for linear float, YCbCr differences mapped to R'G'B'. Blending and warping stay in the source's own space. The motion estimate runs on luma and is the same code for every format.
- **NV12 / P010:** one multi-planar image created with `MUTABLE_FORMAT | EXTENDED_USAGE`, plane views (`PLANE_0` as R8 / R16, `PLANE_1` as R8G8 / R16G16). Both views of `out` are written (Y full, CbCr half resolution; chroma assumed centre-sited).
- **Build:** `-Dformats=rgb10,f16,nv12,p010` selects the non-RGBA8 shader variants (default all); a format that is not built is refused at init. Each adds about 420-490 KB of SPIR-V for V1, V2 and the UI passes, more for V3 and V4. RGBA8 is built from the same sources with no define.
- **Sizes:** from `kMinSize` (16 x 16) to the device's limits (`sizeError()`, `initError()`). On an RX 7900 XTX, V1 and V2 run up to 16384 x 16384 at `flowScale` 2 / 4 and 12288 x 12288 at `flowScale` 1.
- Cost in other formats is close to RGBA8's; RgbaF16 costs a little more. Tables: INTEGRATION.md.

## Static UI protection

A crosshair or health bar is static while the picture behind it moves, so block matching either drags it along or freezes the background around it. `uiProtection` deals with this per pixel.

`Crosshair` and `WholeScreen`:

- **Detect** (`recordObserve`): a pixel is *still* when no channel moved more than `uiStillThreshold` since the previous real frame. After `uiStillFrames` still frames it is masked; the mask is dilated by 2 px (the second at half weight) to catch anti-aliased rims.
- **Inpaint:** the library keeps its own clean copy of each real frame, with masked pixels replaced by the 1/d²-weighted average of the first unmasked pixel in 8 directions. The estimate and warps run on the clean copies.
- **Patch back:** after each generated frame the real pixels are pasted over the mask.
- A static camera masks background too, which is harmless: it is patched with identical pixels and leaves the mask when it changes.

| Mode | What is protected |
|---|---|
| `Crosshair` | The box, at full resolution. |
| `CrosshairV2` | The box only, without inpaint or clean copy (below). |
| `WholeScreen` | The box, plus every solid static HUD element elsewhere (half-resolution detection, full-resolution mask; only 32x32 tiles that can contain a still pixel are processed). |

### The box

The box is where the library *looks for* static UI. The default is a centred square, 2.5 % of the frame height (24 px at 960, 27 at 1080, 36 at 1440, 54 at 2160). Protection reaches `boxMargin()` pixels past it (2 for `Crosshair`, 1 for `CrosshairV2`); `workRect()` is the grown, clamped rectangle and `boxRect()` the box, for a host preview. Make the box cover the crosshair's own stable pixels and its spread; the anti-aliased rim may lie outside. Bigger is not safer: every box pixel is a candidate for "still", and judged background shows as small white speckles. `uiBoxWidth` / `uiBoxHeight` set pixels, `uiBoxOffsetX/Y` move the centre.

### CrosshairV2

It avoids four problems of inpaint-and-paste:

1. No inpaint and no clean copy: the estimate and colour passes read your frames, so there are no streaks from a shrinking mask.
2. A pixel is pasted only if it did not change in the pair being synthesised (`uiStillThreshold`), never with a feather.
3. No flicker: a pixel enters only after `uiStillFrames` frames that are still *and* contrasty (`uiContrastThreshold`), leaves only after `uiLeaveFrames` changed frames, and re-enters after `uiReentryFrames` frames in its confirmed colour.
4. No doubled crosshair: a warp tap that lands on a UI pixel of its own frame is rejected and the other frame's sample is used.

Outside the work rectangle plus the motion reach the output is bit-identical to `Off` (not under V4, which removes the pasted crosshair from its estimate by itself; not for a box higher than half the frame). `uiEstimateFill` also hides the UI from the motion estimate: about the same result as without it on real footage (with more visible defects), clearly better on synthetic scenes; turn it on for a thick crosshair on a fast, hard-edged background.

Limits: opaque, static crosshairs only. A translucent or shape-changing one stays unprotected while it changes. In NV12 / P010 a few edge pixels share chroma with the background and count as changed. There is no WholeScreen variant.

### Host contract

```cpp
framegen::Settings s = fg.settings();
s.uiProtection = framegen::UiProtection::WholeScreen;
s.uiBoxHeightFrac = 0.03f;                 // optional
s.uiBoxOffsetY = -30;                      // optional: reticle 30 px above the centre
fg.setSettings(s);

fg.recordObserve(cb, frameView);           // every NEW real frame, in presentation order
fg.recordEstimate(cb, prevView, currView);
fg.recordSynth(cb, prevView, currView, outView, t);   // curr must still hold the real frame: it is the patch source
```

- Call `recordObserve` once for every real frame, also those you will not interpolate, after its pixels are written and before the estimate that uses it. A view that is observed again replaces its entry, so a host that reuses images must observe each new content.
- While passing frames through, call `recordTrack` instead: it advances only the stillness state, so the crosshair is still known when generation resumes. A frame is tracked or observed, never both. A tracked frame cannot be a member of a pair.
- At least `kUiFrames` (3) observed frames are kept. A synth needs both views of its pair to be among them.
- A failed observe or track forgets that view's old entry: a pair with it runs unprotected, and a synth of a pair estimated from the old entry returns `false`.
- A host that never calls `recordObserve` gets an implicit observe in `recordEstimate`; this does not notice new content under the same view and cannot be combined with `recordTrack`.

### Cost, memory, limits

GPU time per real frame (RX 7900 XTX, 1440p): `Crosshair` about 0.07 ms, `WholeScreen` about 0.09 ms (at most about 0.25), `CrosshairV2` observe about 0.022 ms. One clean copy at 1440p: RGBA8 / RGB10 14.7 MB, RgbaF16 29.5 MB, NV12 5.5 MB, P010 11.1 MB; WholeScreen adds about 1 byte per pixel of mask per kept frame plus about 15 MB of cell state; CrosshairV2 has no copies. Only opaque, solid, static UI is protected. A very slowly moving gradient counts as still and is then shown from the real frame.

## Motion blur

`recordSynthBlur(cb, prev, curr, out, t0, t1)` writes one image: the weighted average of `blurSamples` generated sub-frames at the midpoints of N equal slices of [t0, t1], `t_k = t0 + (t1 - t0)(k + 0.5)/N`. Each sub-frame is what `recordSynth(t_k)` produces, fallbacks included. Windows that tile share no sample. With blur off or `t0 == t1` it equals `recordSynth(t1)`; off leaves every output byte-identical.

- **Blur only** (no added delay): per real frame, `recordSynthBlur(prev, curr, out, 1 - s, 1)` with shutter `s`.
- **With frame generation,** M outputs per pair: output m uses `((m - s) / M, m / M)`, with `s <= 1` in output intervals; `s = 1` is a 360 degree shutter at the output rate.
- The estimate is shared; per output it takes 4 dispatches (2 for V3) and one synth descriptor set, and stores no sub-frame.
- A sample costs about as much as one generated frame (V1: 0.03 ms at 1280x960, 0.05 at 1080p, 0.1 at 1440p). 60 fps to 280 Hz with 4 samples: about 0.76 ms per real frame at 1280x960, 2.1 ms at 1440p.
- UI protection is applied after the average, so protected pixels stay exact.
- Blur spreads interpolation errors and reduces clarity by design.

## Pacing

`gpu/pacing.h` (`framegen::pacing`, header-only; no Vulkan or OS calls, times in nanoseconds) decides which frame to show when and whether to generate. You feed it real-frame arrivals (`OnArrival`) and one paint per present tick (`OnPaint`), and apply each `Decision`. The clock, display and present are yours.

```cpp
using namespace framegen;
pacing::Pacer pacer;
pacer.OnArrival(frameId, fenceSignalNs, windowId, {w, h, fmt});     // a real frame is usable
pacing::Pacer::Inputs in;  in.now = nowNs;  in.presentNs = predictedPresentNs;
in.frameGen = true;  in.mode = pacing::Mode::Fixed;  in.multiplier = 3;  in.refreshHz = 144.0;
in.blur = true;  in.blurSamples = 4;  in.extraDelayNs = 0;
const auto d = pacer.OnPaint(in, newestFrameId, /*bPresentTick*/ true);
if (d.prevId == 0) { /* show the real frame d.showId */ }
else               { /* recordSynthBlur(cb, view(d.prevId), view(d.currId), out, d.t0, d.t1) */ }
```

- **Per-tick pacing:** each output is generated for its own content time between the two newest real frames. No multiplier is held; a fixed N sets the output interval and saturates at the refresh.
- **Modes:** fixed N (2x-8x) or a target fps; **Low latency** or **Smoothness** (about one game frame queued, no hitch on a late frame).
- **Pause at refresh rate:** on, output is capped at the refresh and generation stops once the game reaches it; off, `ExtraTimer()` asks you to paint on your own timer (needs `Inputs::canExceedRefresh`).
- **GPU limit:** generation may use at most 25 % of a game interval; otherwise the output rate is lowered, then frames pass through, with a probe every 10 s. Can be switched off.
- **Pass-through** when the game reaches the output rate (ratio band 1.005 / 1.04, with a dwell), the renderer is unavailable or the cost guard trips. **Resets** on a new stream, a format change, a gap over 100 ms or `Discontinuity()`.
- Frame generation, blur and the lag-spike buffer are separate switches. Every decision is one renderer call, `recordSynthBlur(prev, curr, out, t0, t1)`. With generation off the pacer runs real-rate: one output per real frame, gaps the buffer covers filled with synths.

The full host loop and every field: INTEGRATION.md "Pacing".

### Lag-spike buffer

`Inputs::lagBuffer` (off by default) keeps a small adaptive delay so the next hitch is filled with generated frames. It works with or without frame generation and blur.

- **Spike:** an interval above 1.3x the smoothed one and at least 2 ms longer; its size is `interval - smoothed`.
- **Outliers:** a spike above `maxBufferMs` is counted but never sizes the buffer.
- **Target:** the maximum over recent spikes of `size x w(age)`, `w` falling smoothly from 1 to 0.3 over `lookbackSec`, 0 beyond; plus 10 % and 1 ms; never below half the long-run mean spike while spikes recur.
- **Settings:** `enabled` (false), `lookbackSec` 300 (1-600), `maxBufferMs` 50 (0-250), `testMode` Off / ForceMin / ForceMax.
- **Ramp:** a spike larger than the delay in use (within the max) grows the buffer by the difference at once; otherwise it changes by at most 3 % of real time and shrinks only after 2 s of a low target.
- **History:** keep `HistoryDepth()` (`Report::historyFrames`) real frames, `ceil(delay / interval) + 2`, 3 without a buffer, at most 65, and set `Settings::uiHistory` to match. 4 B/px per frame (4.9 MB at 1280x960, 14.7 MB at 1440p), the same again for UI clean copies.
- **Cost:** the buffer is real latency, so it suits controller games; audio is not delayed, so lip-sync drifts above about 50-80 ms.
- **Report:** `bufferDelayMs`, `bufferTargetMs`, `lastSpikeMs`, `spikesInWindow`, `outliersIgnored`, `historyFrames`.

### Video and timestamps

`Pacer::OnFrame(id, ptsNs, streamKey, format)` replaces `OnArrival` for video. Each output is generated at its exact content time, `t = (tau - pts_k) / (pts_k+1 - pts_k)` with `tau = (V - Inputs::mediaOffsetNs) * Inputs::playbackRate` (V = present time), so 24 fps on 144 Hz gives six evenly spaced outputs per frame. Pass PTS in order, keep the next frame announced (a late decoder holds the last frame and reports `Reason::WaitingForDecoder`) and call `Discontinuity()` on seek. The lag-spike buffer, `extraDelayNs` and delay priorities are inert; cadence, blur and the cost guard work as usual.

## Mouse warp

`Settings::mouseTurn`: experimental, off by default, `MotionVersion::V4` in an RGB format only (`mouseTurnActive()`), and only while pictures are generated. The finished generated frame is turned by one perspective rotation by what the mouse did since the frame's instant: the scenery at one speed, while HUD and own weapon stay. Its GPU cost is not measured and its automated GPU test is still to be run.

The host must:

- set `uiProtection = CrosshairV2` (otherwise the crosshair turns too), with a box that covers the whole crosshair;
- pass each pair's turn to `recordEstimate` (`Turn{d.pairTurnX, d.pairTurnY}`); without it nothing turns;
- pass the turn to the synth (`recordSynthBlur(..., d.t0, d.t1, {d.turnX, d.turnY})`);
- drain `readCameraFit()` into `Pacer::OnCameraFit()`, using `lastEstimateSerial()` to know which pair is which;
- hand the pacer raw mouse motion at every `OnPaint` (`Inputs::mouseTurn`, `mouse`, `mouseCount`, `pointerCaptured`; optionally `mouseCatchUp`, `mouseAmount`).

The pacer learns the mouse's factor and the game's lag by itself. The full contract is in INTEGRATION.md "Mouse turn", the design and limits in [gpu/V4.md](gpu/V4.md) section 11.

## Testing and benchmarking

```sh
meson test -C gpu/build            # CPU only: pacing and lag-spike buffer; V4's shared maths (needs glm)
meson test -C gpu/build pacing
```

The GPU tools below are built by the same `ninja -C gpu/build`. If another program installs an implicit Vulkan layer that alters frames (for example Lossless Scaling), run them with `VK_LOADER_LAYERS_DISABLE='~implicit~'`.

Footage is not in the repository. `compare.py` reads `battlefield.mp4` and `obs2.mp4` (120 fps recordings) from `footage/` (override with `FG_FOOTAGE`); work files go to `FG_WORK` (default `/tmp/fgwork`); the binary is `gpu/build/fgtest` unless `FGTEST` is set.

```sh
python3 gpu/compare.py check [--bgra] [--split]   # 2x: GPU vs Python vs real middle frame, ~10 pairs + fallback cases
python3 gpu/compare.py multi [--bgra]             # 3x/4x against interp.synth, plus fallback cases
python3 gpu/compare.py bench [N]                  # fgtest --bench at 2x/3x/4x, 1080p and 1440p (default N = 100)
python3 gpu/compare.py bench 100 --set flowScale=4,subpixel=0   # --set applies Settings to both sides
```

`fgtest` works on tightly packed RGBA8 files of W*H*4 bytes:

```
fgtest [--bgra] [--format F] [--split] [--t T1,T2,..] [--bench N [--mult M]] [--set k=v,..] [--then k=v,..] W H prev.rgba curr.rgba out.rgba [prev curr out ...]
```

- `--format rgba8|rgb10|f16|f16lin|nv12|p010`: the image format; files stay RGBA8 and are converted on upload and readback (rgb10 / f16 / p010 as PQ HDR, an 8-bit value v being 1000 (v/255)^2.4 nits; f16lin the same light as scRGB; nv12 BT.709 SDR; p010 BT.2020 PQ).
- `--bgra`: BGRA images (file data stays RGBA). `--split`: `recordEstimate` + `recordSynth` instead of `record`.
- `--t`: generated times (default 0.5); with several, output k goes to `out.rgba.<k>`. `--bench N --mult M`: N iterations of one estimate + M-1 synths.
- `--set`: `Settings` fields by name, plus `algo=v1|v2|v3|v4|learned`, `v2Mode=quality|performance`, `ui=...`. `--then`: a `setSettings` change between two records.
- `--pair-turn dx,dy` gives a pair's turn (Mouse warp). `--dump DIR` writes motion maps (`gpu/fgmaps.py`, `gpu/v3flow.py`).

Tools that need no footage (synthetic scenes):

```sh
gpu/build/blurtest check [--bgra] [W H]       # blur vs recordSynth and the CPU average, edge smear, exact crosshair
gpu/build/blurtest bench [W H]
gpu/build/uitest check [--bgra] [--hash] [W H]  # exact crosshair / HUD pixels, box margin, CrosshairV2; --hash prints the Off output's hashes
gpu/build/uitest deep [W H]                   # uiHistory: a pair 10 frames old stays protected
gpu/build/uitest track [W H]                  # recordTrack during pass-through
gpu/build/uitest trackbench [W H]
gpu/build/uitest bench [W H]                  # per-pass GPU times
gpu/build/formattest check [--separate-planes] [W H]  # every format against RGBA8, planes, HDR, precision, size limits, refusals
gpu/build/formattest time [W H]               # one GPU time per format
gpu/build/v3test --scene all --fs 2           # V3 / V4 against exact known motion
```

`uitest`, `blurtest` and `formattest` take `--algo v1|v2|learned|v3|v4` and `--mode quality|performance`. `gpu/replay_capture.py` replays a host's frame capture through `fgtest` and compares every frame.

Python reference (NumPy and OpenCV; `render.py` also needs ffmpeg):

```sh
python3 proto/interp.py                                    # self-check: synthetic pan and static HUD
python3 proto/harness.py footage/battlefield.mp4 --mult 3  # score against real in-between frames
python3 proto/render.py footage/obs2.mp4 --start 52 --mult 3 -o gen.mp4 --full full.mp4
```

The charts in the README come from `python3 docs/charts.py` (the data is in the script; it also prints the tables).

## Repository layout

| Path | Contents |
|---|---|
| `gpu/framegen.h`, `gpu/framegen.cpp` | The Vulkan library (`framegen::Interpolator`) |
| `gpu/pacing.h` | Host-independent pacing (header-only, no Vulkan) |
| `gpu/shaders/` | GLSL compute passes: V1, `v2_*`, `v3_*`, `v35_*`, `v4_*`, `ml_*`, `ui_*`, `blur_*`; `format.glsl` selects per-format variants |
| `gpu/fgtest.cpp`, `gpu/compare.py`, `gpu/replay_capture.py` | Test, benchmark and replay tools |
| `gpu/uitest.cpp`, `gpu/blurtest.cpp`, `gpu/blendbench.comp`, `gpu/formattest.cpp` | Synthetic-scene tests of UI protection, blur and formats |
| `gpu/v3test.cpp`, `gpu/v3flow.py`, `gpu/v4check.cpp`, `gpu/mltest.cpp` | V3 / V4 / learned tests |
| `gpu/pacingtest.cpp`, `gpu/minitest.h` | CPU tests of the pacing header |
| `gpu/V3.md`, `gpu/V4.md` | Design pages |
| `gpu/ml/` | The learned net's weights, `embed_weights.py`, the blend export |
| `webgl/` | WebGL2 backend (V1, V2, learned; keeps its own nets) |
| `proto/` | Python/NumPy reference of V1, scoring harness, experiment notes |
| `motion/`, `blend/` | Studies of the motion estimate (V3.5) and the learned blend |
| `bench/` | Blind comparison and scoring tools |
| `docs/` | README charts and their generator |

## Limitations

- Formats: RGBA8 / BGRA8, A2B10G10R10 / A2R10G10B10, RGBA16F, NV12 and P010. Not supported: `_SRGB` views, 4:2:2 / 4:4:4 and 12/16-bit YUV, `VkSamplerYcbcrConversion` sampling (chroma is sampled bilinearly, centre-sited), BT.2020 constant luminance; full-range P010 is treated with the 8-bit full-range gain (0.3 % off).
- A generated frame needs the next real frame, which adds latency. At a low base rate motion between real frames is larger, so fallbacks and smear are more visible.
- HUD drawn into the game image can show artifacts, especially translucent or changing elements. Overlays composited after frame generation are not affected.
- Repetitive structures under fast motion can lock onto the wrong period; both warps then agree, so the mismatch test cannot catch it.
- V1: very fast flicks below the whole-frame threshold can show seams between warped and held regions.
- V3 / V3.5:
  - Fast pans at a low base rate look soft, since the smear is active on many pixels of hard footage.
  - Unsure areas can show 8-16 px tile blocks or speckle (beside a near object moving much faster than the camera near a frame edge, outlines against flat areas, small HUD elements whose content moves).
  - Content entering at the frame edge or uncovered behind a moving object is approximate. A highlight present in one frame only can spread into a blotch.
  - The static mask is luma-based: HUD is protected only if it differs in brightness from its background.
  - With `v3SceneCut` 0 a true cut shows one cross-faded frame unless the frames do not correspond at all (a torn frame with half or more of the right picture is not caught). With a threshold, a cut between scenes with the same level statistics is not seen.
  - At `flowScale` 1 and 4, zoom and rotation score about 94 % (the mark is 95 %) in the known-motion tests.
- V4 and Mouse warp are experimental; see [gpu/V4.md](gpu/V4.md) for their limits.
