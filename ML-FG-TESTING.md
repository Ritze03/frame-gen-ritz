# ml-fg learned motion estimator: test record

The learned estimator replaces V1's block search with a small net from ml-fg. It is **opt-in**: V1's and V2's output is unchanged
by it. It exists in two backends:

- **Vulkan** (`gpu/`, `MotionVersion::Learned`) embeds **one net, e2v5** (`LearnedNet::E2v5` = 4), to keep the library small. Every
  other value of `learnedNet` is refused. The other nets' Vulkan figures are in the git history.
- **WebGL2** (`webgl/`, `motion: 'learned'`) keeps ten nets (`webgl/nets/`). Everything below about a net other than e2v5 applies
  to **WebGL only**.

Both ports pass ml-fg's test vectors (`export/SPEC.md` §8, §10, §11), including the zero-motion test (`*_zt` vectors). All
measurements are from an RX 7900 XTX (RADV, Chromium 156) and date from the time each net was added; they have not been repeated
on today's code.

## Nets

| net | variant | first-conv inputs | backend | spec |
|---|---|---|---|---|
| `e2v5` (default; width 24, 95,530 weights) | luma | 14 | Vulkan, WebGL | §3-§8 |
| `e1v5` (small net; width 12, 28,330 weights) | luma | 14 | WebGL | §3-§8 |
| `e2v4`, `e2v3` (width 24); `e1v4`, `e1v3` (width 12) | luma | 14 | WebGL | §3-§8 |
| `g2v2` (game), `m2v2` (allrounder) | colour | 25 = 14 + 2 colour-mismatch + 9 colour-cost | WebGL | §10 |
| `g2v3` (game), `m2v3` (allrounder) | learned features | 27 = 14 + 4 feature-diff + 9 feature-cost | WebGL | §11 |

- **e2v5 / e1v5** are e2v4 / e1v4 fine-tuned on more varied footage, with the same architecture, layout, cost and memory. ml-fg's
  14-clip score at 2x with the zero test: e2v5 31.23 dB (+0.31 over `final`, +0.04 over e2v4, no clip worse), e1v5 31.05 dB
  (+0.12 over `final`, +0.06 over e1v4).
- **Colour:** per frame, flow-res Cb = 0.564 (B - Y) and Cr = 0.713 (R - Y) from the *unrounded* BT.601 Y, same pad and pyramid as
  the luma; the chroma is warped with the same h; only the first conv of each level grows. The zero test, sad and cut stay
  luma-only.
- **Features:** a shared conv3x3 3 -> 8 -> 4 extractor (clamp01, zero padding) runs on each RGB pyramid level; the four maps are
  matched like the luma (warped difference + a 9-channel cost).

## Settings and defaults

| | Vulkan `gpu/framegen.h` `Settings` | WebGL `setSettings` / `createEngine` |
|---|---|---|
| Select Learned | `motionVersion = MotionVersion::Learned` (= 2) | `motionVersion: 1, motion: 'learned'` (V2 ignores `motion`) |
| Net | `learnedNet`: **`LearnedNet::E2v5`** only | `motionNet`: **`'e2v5'`** (default, `__fg.defaultNet`), `'e1v5'` (`__fg.smallNet`), `'e2v4'`, `'e1v4'`, `'e2v3'`, `'e1v3'`, `'g2v2'`, `'g2v3'`, `'m2v2'`, `'m2v3'` |
| Net by name | `framegen::learnedNetName()` / `learnedNetFromName()`; `kLearnedNets` = 5 (one past the highest value; `learnedNetName()` is null for 0-3) | the strings above; `nets/<name>.js` must be loaded |
| Zero test | `learnedZeroTest` = **true** | `learnedZeroTest: true` |
| Static guard | `learnedStaticGuard` = **false** | `learnedStaticGuard: false` |
| Precision | `learnedHalf` = **false** (fp32 activations) | `motionPrecision: 'fp16'` (**default**) / `'fp32'` |
| Runtime? | all runtime (`setSettings`, no GPU wait); a half or zero-test change applies from the next estimate; the guard from the next synth | a change of `motion` / `motionNet` / `motionPrecision` / `learnedZeroTest` **drops the estimate** (synth shows the real frame until the next `estimate()`); `learnedStaticGuard` applies from the next synth |
| Needs | `flowScale` 2 (else `settingsError()`), every `Format` | `flowScale` 2 (else `RangeError`), RGBA8 and RGBA16F |

```sh
# Vulkan (fgtest)
gpu/build/fgtest --set algo=learned W H prev.rgba curr.rgba out.rgba                               # e2v5, zero test on, guard off
gpu/build/fgtest --set algo=learned,learnedZeroTest=0 ...                                         # the net's raw field
gpu/build/fgtest --set algo=learned,learnedStaticGuard=1 ...                                      # + static guard
gpu/build/fgtest --set algo=learned,learnedHalf=1 ...                                             # fp16 activations
gpu/build/uitest|formattest|blurtest check --algo learned [--zt 0|1] [--guard 0|1] [--net e2v5]
MLFG_EXPORT=<ml-fg>/export MLTEST_DUMP=<dir> gpu/build/mltest && python3 -I gpu/ml/synthcheck.py <dir>
python3 -I gpu/ml/guardcheck.py W H a.rgba c.rgba off.rgba on.rgba DIR/pair_0000.fgmaps [--t T]    # guard vs static_guard.py
webgl/tests/run.sh learned learned-gpu                                                            # SwiftShader, then ANGLE/Vulkan (FG_ANGLE=gl for GL)
```

```js
// WebGL
engine.setSettings({ motionVersion: 1, motion: 'learned' });          // e2v5, fp16, zero test on, guard off
engine.setSettings({ learnedZeroTest: false });                       // no zero test (drops the estimate)
engine.setSettings({ learnedStaticGuard: true });                     // static guard (next synth)
engine.setSettings({ motionNet: __fg.smallNet });                     // e1v5
engine.setSettings({ motionNet: 'm2v3' });                            // another net (nets/m2v3.js loaded)
```

## Files a host needs

**gamescope-ritz (Vulkan):**
- Shaders: `ml_dup`, `ml_reduce`, `ml_pyr`, `ml_match`, `ml_conv`, `ml_out`, `ml_zero`, `ml_guard` (+ `ml_common.glsl`), and
  `ml_dup` and `ml_guard` with `-DFG_FORMAT_<FMT>=1` for every non-RGBA8 format in use (meson `ml_colour_srcs`). Without any of
  them Learned is refused as a whole (`kMlNotBuilt`) and V1/V2 are unaffected.
- Weights: `gpu/ml/e2v5/` (`manifest.json` + `weights.bin`), embedded by `gpu/ml/embed_weights.py` (meson `ml_nets = ['e2v5']`;
  it refuses a colour or features manifest). The weights buffer (binding 15) is 399,440 bytes.
- A host that loops `for n < kLearnedNets` over `learnedNetName(n)` must skip the null names.

**browser-frame-gen (WebGL):**
- Vendor `webgl/framegen.js`, `webgl/shaders/` (every file in `__fg.shaderFiles`) and `webgl/nets/`.
- Load `nets/<name>.js` for every net used: at least `e2v5.js` (the default) and, for a fallback, `e1v5.js`, in any order with
  `framegen.js`. A net that is selected but not loaded throws a `RangeError` naming the file.

## Adding a net (WebGL)

For a net of an existing variant:

1. `python3 webgl/tests/make_nets.py <ml-fg>/export <name>...` (`NAME=DIR` maps a differently named directory); it writes
   `webgl/nets/<name>.js` with `variant` and the extractor offsets.
2. Append the names to `ML_NETS` in `webgl/framegen.js` (and to `HDR_NETS` in `webgl/tests/learned.mjs` if they should be
   HDR-tested); bump `__fg.version`.
3. Run `webgl/tests/run.sh learned learned-gpu`.

The Vulkan library takes exactly one luma net (`kMlNetInfo`, `framegen.cpp`).

## Duplicate skip (both backends)

FGR's duplicate test runs before the net (`proto/harness.py` `DUP_DIFF = 0.6`). A pair with mean |a − c| ≤ 0.6 levels (over the
pixels and R, G, B) skips the net. Its field is 0 and its SAD is 0, so the output is V1's answer for a still pair. The zero test
does not change this (duplicates: field 0, sad 0, output = input, with the test on and off). The rule is whole-frame, so a small
cursor moving on a still desktop is also held.

## Zero test and static guard

- **Zero test** (SPEC stage 7, `reference.py` `zero_test()`): per flow pixel q, C(h) = the 5×5 box mean (replicate border) of
  `|ya(q − h) − yc(q + h)|` with the net's h, and C(0) = the same of `|ya − yc|`. Where `C(0) − 1.0 ≤ C(h)`, the vector becomes 0.
  The SAD is then accumulated from the final field. Vulkan: `ml_zero.comp` replaces `ml_out`. WebGL: `ml_zt_cost` + `ml_zt`
  (MRT), and `reduce_sad` sums the zero test's per-pixel SAD terms.
- **Static guard** (`static_guard.py`, authoritative): per output pixel, s = max over RGB of |A − C|, d = 3×3 mean of s, dMin =
  9×9 min of s, and motion = 2·max(t, 1 − t)·flowScale·|field at t| (bilinear to full res). Then
  `w = max(wLocal, wHalo) · gate`, where
  - gate = 1 − smoothstep(0.5, 1.0, motion);
  - wLocal = (1 − smoothstep(7.65, 22.95, d)) · (1 − smoothstep(5.1, 7.65, d)·(1 − gate));
  - wHalo = 1 − smoothstep(5.1, 7.65, dMin).

  The output is `mix(out, (1 − t)A + tC, w)` where w > 0.001 and bit-exact elsewhere. Whole-frame fallbacks (cut, flick) are
  untouched. Both backends follow the script's max(wLocal, wHalo)·gate, not the simplified product in the ml-fg brief.
- **Constants are identical in both backends:** Vulkan `kStaticGuard` in `gpu/framegen.cpp` = {7.65, 22.95, 5.1, 7.65, 4, 0.5,
  1.0, 0.001}, WebGL `webgl/shaders/learned/sguard.inc.glsl` (`SG_*`). Both are `static_guard.py` `DEFAULTS`.
- Vulkan: `ml_guard.comp` runs after the fallback pass and before the UI paste-back (`ui_patch`). `recordSynthBlur` applies it
  once to the average. WebGL: `ml_sg_h` + `ml_sg_v` (RG16F, once per pair) and `final_sg` in place of `final`. WebGL has no UI
  protection.

## Cut decisions

`sad > 30` is a cut (with the zero test, the SAD of the final field). All backends and precisions agree with each net's
`vec.json` on every test pair. The `cut` / `cut2` pairs (net-only / with the zero test):

| net | `cut` | `cut2` |
|---|---|---|
| e2v5 | true / true (sad 32.21 / 30.17) | true / true (45.47 / 42.96) |
| e1v5 | true / **false** (31.26 / 29.11) | true / true (53.05 / 50.79) |
| e2v4 (WebGL) | false / false (28.3 / 26.4) | true / true |
| e1v4 (WebGL) | true / true (43.2 / 40.0) | true / true |
| g2v2 (WebGL) | true / true | true / true |
| g2v3 (WebGL) | true / true | true / true |
| m2v2 (WebGL) | true / false | true / true |
| m2v3 (WebGL) | false / false (27.8 / 26.1) | true / true (37.3 / 35.1) |

Every other pair is no cut. e2v5's `cut` with the zero test sits only 0.17 above the threshold, so `cut2` is the safe cut check.

## Parity

Tolerances (SPEC §8): for an exact fp32 port, pf mean ≤ 2e-4 px, max ≤ 5e-2 px (colour 0.15, features 0.25: fp32 noise on
trained nets), sad rel ≤ 1e-3, the same cut and synth ≥ 80 dB. For the zero test: mask agreement ≥ 99.9 %, pf compared where the
masks agree, sad_zt rel ≤ 1e-3, the same cut_zt and synth ≥ 70 dB. With shortcuts (fp16, FGR luma), synth ≥ 45 dB and the
middle-frame PSNR within 0.05 dB. `ya` / `yc` are exact.

**Vulkan, e2v5** (8 pairs; "ref" = the net fed the reference luma, "fgr" = the library's 14-bit luma, "zt" = with the zero test):

| ref pf max (px) | ref sad rel | zt mask agree: stage / ref / fgr / ref+half / fgr+half | synth dB ref / refzt / fgrzt / fgrzt+half |
|---|---|---|---|
| ≤ 3.4e-2 (hd) | ≤ 6.7e-6 | ≥ 99.9998 (hd: 1 px) / ≥ 99.9983 / ≥ 99.90 / ≥ 99.91 / ≥ 99.85 % | 83.6–93.5 / 79.2–98.1 / 64.3–83.7 / 62.6–78.8 |

**WebGL, e2v5 · e1v5** (`webgl/tests/run.sh learned` and `learned-gpu`; every row PASS; per-net detail in `webgl/README.md`):

| | SwiftShader | ANGLE / Vulkan (RADV) |
|---|---|---|
| fp32 net pf mean / max (px) | ≤ 7.4e-5 / ≤ 3.9e-2 · ≤ 4.6e-5 / ≤ 9.7e-3 | ≤ 7.4e-5 / ≤ 3.7e-2 · ≤ 4.1e-5 / ≤ 7.0e-3 |
| fp32 sad rel / zt sad_zt rel | ≤ 8.1e-6 / ≤ 5.1e-5 · ≤ 3.1e-6 / ≤ 3.9e-6 | ≤ 7.0e-6 / ≤ 3.8e-5 · ≤ 2.4e-6 / ≤ 3.1e-6 |
| fp32 zt mask agreement | ≥ 99.9965 % (≤ 7 px) · 100 % | ≥ 99.9983 % (≤ 7 px) · 100 % |
| fp32 synth dB, net / zt (t = 0.5, 0.25) | 81.8–95.4 / **71.7**–96.5 · 88.3–92.1 / 88.8–94.5 | 82.1–94.2 / **71.7**–99.5 · 88.1–91.5 / 88.7–92.7 |
| fp16 synth dB, net / zt | 67.4–78.3 / 62.4–79.9 · 69.9–71.2 / 63.3–68.1 | 63.7–76.3 / 59.2–76.9 · 66.0–68.7 / 61.4–66.6 |
| fp16 sad rel / sad_zt rel (gate 1e-2) | ≤ 2.2e-4 / ≤ 4.6e-4 · ≤ 2.5e-4 / ≤ 4.2e-4 | ≤ 7.2e-4 / ≤ 7.1e-4 · ≤ 5.8e-4 / ≤ 3.2e-4 |
| fp16 zt mask agreement (reported) | ≥ 99.91 % · ≥ 99.93 % | ≥ 99.80 % · ≥ 99.91 % |
| RGBA16F input (e2v5 fp16), net / zt | 51.9–58.0 / 50.4–55.7 dB | 51.9–58.0 / 50.3–55.7 dB |
| cut / cut_zt decisions | identical to `vec.json` | identical |
| net field with the zero test (`ml.pfNet`) vs without | bit-identical | bit-identical |

**WebGL, e2v4, e1v4, e2v3, e1v3:** every row PASS on SwiftShader and ANGLE/Vulkan (fp32 pf max ≤ 4.1e-2 px; fp32 synth ≥ 73.8 dB
with the zero test, ≥ 82 dB without).

**WebGL, g2v2, g2v3, m2v2, m2v3:** every pair, fp32 and fp16, zero test off and on, plus the duplicate checks PASS on
ANGLE/Vulkan (RADV); g2v2 also passes the RGBA16F rows. fp32 pf max: g2v2 0.079, g2v3 0.073, m2v2 0.065, m2v3 0.100 px.
SwiftShader and ANGLE/GL were not run for these four.

**Static guard vs `static_guard.py`:**
- Vulkan (`gpu/ml/guardcheck.py`): 13/13 PASS, max |d| ≤ 1 level (1080p pairs at t = 0.5 and 0.25, plus a 1277×719 crop); the
  guard changed 0.12–3.9 % of the pixels.
- WebGL (`learned.mjs`): 5/5 PASS on both GLs. RGBA8: max |d| 0 levels on SwiftShader and ≤ 1 on ANGLE/Vulkan; RGBA16F: ≤ 0.33
  levels.
- Both: guard off = bit-identical output, and a cut frame is unchanged.

**Validation:** 12 fgtest runs of Learned under GPU-assisted validation reported nothing (run before the library was cut to one
net).

## Real footage (fgtest 1080p 2x, PSNR vs the real middle frame, dB)

Zero test on, guard off. Measured with the Vulkan library while it embedded all these nets; today only e2v5 is in it, and the
other rows apply to WebGL.

| net | obs2 5000 | battlefield 2000 | obs1 13100 |
|---|---|---|---|
| V1 | 27.14 | 36.09 | 34.80 |
| **e2v5** | 27.11 | 36.20 | 34.00 |
| e2v5, zero test off | 27.00 | 35.55 | 33.88 |
| e1v5 | 27.19 | 36.66 | 32.09 |
| e2v4 | 27.13 | 36.33 | 32.98 |
| e1v4 | 27.17 | 36.31 | 32.58 |
| e2v3 | 27.14 | 36.16 | 34.30 |
| g2v2 | 27.17 | 36.25 | 31.73 |
| g2v3 | 27.20 | 36.35 | 32.03 |
| m2v2 | 27.19 | 36.30 | 32.57 |
| m2v3 | **27.21** | **36.43** | **35.56** |

- m2v3 is the best on all three pairs and beats V1 on obs1 13100; g2v2, g2v3 and m2v2 lose 2-3 dB there.
- The zero test helps every moving pair. The static guard adds 0–0.03 dB on moving pairs and +1.3 dB on a duplicate pair.

**HUD:** without the zero test the nets drag static HUD along with the background (text unreadable or doubled). With it (the
default) menu text and counters are readable again, close to V1 on a menu; glyph edges of the obs2 "$69" counter stay notched
(27.2 vs V1's 31.2 dB on that crop, e2v4). The static guard does not change this: its motion gate closes where the field around
the counter moves more than ~1 px.

## Cost

GPU time on an RX 7900 XTX.

**Vulkan**, `fgtest --bench 100 --mult 2`, back-to-back ms per real pair (estimate + synth):

| | V1 | **e2v5** | e2v5 `learnedHalf` |
|---|---|---|---|
| 1080p | 0.30–0.46 | 1.35–1.66 | 1.02–1.28 |
| 1440p | 0.45–0.46 | 2.70–4.20 | 1.75–1.98 |

The zero test adds about 0.005 ms per pair, the static guard 0.045–0.047 ms per generated frame.

**WebGL**, ANGLE/Vulkan, 1080p, estimate + synth per pair, ms (noisy: the GPU was shared):

| net | fp16 | fp32 |
|---|---|---|
| e2v5 | 2.08 | 3.04 |
| g2v2 | 2.10 | 3.67 |
| m2v2 | 2.42 | 3.71 |
| g2v3 | 2.22 | 3.50 |
| m2v3 | 2.64 | 3.85 |

e1v5 costs about half of e2v5 (estimate, fp16: 0.91 vs 1.50 ms; V1 0.76). The zero test adds about 0.05 ms, the static guard
about 0.09 ms.

The colour and features variants cost more than ml-fg's spec predicts (+12 %); measured in Vulkan, where they ran at the time,
+32 % / +45 % over e2v5 at fp32. The cause is unprofiled (level-0 memory traffic is the suspect) and nothing is tuned.

| Memory | 1080p | 1440p |
|---|---|---|
| Vulkan e2v5 fp32 / half (activations) | 100 / 50 MB | 177 / 88 MB |
| Vulkan state (pyramid, fields, partial sums) | 11 MB | 20 MB |
| Vulkan weights | 0.4 MB | 0.4 MB |
| WebGL textures, e2* fp16 / e1* fp16 / e2* fp32 / e1* fp32 | 77 / 61 / 140 / 90 MB | ×1.76 |

The zero test and the guard allocate nothing in Vulkan. WebGL adds about 16 MB at 1080p for each of the two.

## Integration notes

**gamescope-ritz (Vulkan):**
- Shader list and weights: see "Files a host needs".
- Bindings 13 (state), 14 (activations) and 15 (weights). The weights upload is a `vkCmdUpdateBuffer` inside the first Learned
  estimate's command buffer, which must be submitted.
- `flowScale` must be 2.
- UI protection: the net and the zero test read `P_LUMA` (the clean copies), and the guard reads the frames the synthesis read
  and runs before the UI paste-back.
- Expose `learnedZeroTest` (default on) and `learnedStaticGuard` (default off).

**browser-frame-gen (WebGL):**
- A cost guard steps e2v5 → e1v5 → V1; through `__fg.defaultNet` / `__fg.smallNet` this needs no net names. For a colour or
  features net pick the fallback the same way: they cost more than e2v5.
- The default precision is **fp16**.
- `estimate()` with learned leaves a uniform buffer bound.
- Not tested on Firefox or ANGLE/D3D11. There is no UI protection in the WebGL backend.

**API differences between the backends:**

| | Vulkan | WebGL |
|---|---|---|
| How it is selected | its own `MotionVersion::Learned` (= 2) | `motion: 'learned'` inside `motionVersion` 1 (V2 ignores it) |
| Nets | `E2v5` only | ten (`motionNet`) |
| Variant check | build time (`embed_weights.py` takes luma only) | run time `RangeError` (`createEngine` / `setSettings`) |
| Features cache | none | per frame, keyed on the `pushFrame` count (features nets) |
| Precision | `learnedHalf` (default false = fp32) | `motionPrecision` (default `'fp16'`) |
| Zero-test switch | applies from the next estimate, keeps the current one | drops the current estimate |
| Luma | FGR 14-bit (`P_LUMA`) | cv2 5.0.0 15-bit (exact with the vectors) |
| Weights | compiled in | separate scripts, must be loaded |

## Known issues

The synthetic-scene counts date from the time the nets were added; the quality tests are tuned on V1/V2 and were not loosened.

- `uitest check --algo learned` fails 14 checks with e2v5, with or without the zero test and the guard: "control, Off shows the
  doubled crosshair", "V2 [+ fill] leaves at most 1 artifact px", and, on "smooth noise, pan 30,0", "V2 leaves no more artifact
  px than Off" (a 1–3 px difference on one scene).
- `formattest --algo learned` fails 3 checks with e2v5. `blurtest --algo learned` passes.
- By design the static guard is applied once to a blur average, so `blurtest --guard 1` fails its 3 "blur == average of the
  recordSynth sub-frames" checks.
- Static HUD is not as clean as with V1 (see "HUD"). The static guard does not fix dragged HUD where the field around it moves
  more than ~1 px; the zero test is what fixes the HUD.
- obs1 13100: e2v5 is 0.8 dB below V1.
- The whole-frame duplicate test holds a small moving cursor on a still desktop.
- The `far` and `cut2` vector pairs cannot test the synthesis end to end (global fallback / cut).
- WebGL thin margin: fp32 e2v5 with the zero test on `hd`, t = 0.25, is 71.7 dB against the 70 dB gate (7 of 518,400 mask pixels
  flip at the `C(0) − 1 = C(h)` boundary, where fp32 summation order decides). A future net could cross the gate on this row
  without a port bug.
- WebGL: not tested on Firefox or D3D11, V1 only, no UI protection.
- The CrosshairV2 luma fill does not patch the chroma / RGB planes the colour and features nets read (WebGL has no UI
  protection, so this matters only if both are combined in a later port).
- `ui=crosshair` gave a synchronisation-validation `SYNC-HAZARD-WRITE-AFTER-WRITE` on binding 2 (not specific to Learned); not
  re-checked.
