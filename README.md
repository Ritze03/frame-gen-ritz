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
| V4 (experimental) | New motion core and picture stage; cheaper than V3 at 2x to 4x. Picture quality not yet measured. | yes | no |
| V4 Hybrid (experimental) | V4 with the learned blend. | yes | no |
| Learned | V1 with its motion search replaced by a small neural net. Opt-in; costs more than V1. | yes | yes |

## Cost

GPU milliseconds per real frame pair (one estimate plus all generated frames), lower is cheaper. All measured: RX 7900 XTX (RADV), library 4f83fbb, 8-bit, default settings, `fgtest --bench 100`, one real pair from a game recording scaled to each size, median of 3 alternating rounds, spread between rounds up to 5.5 % (mostly under 5 %). "Perf" is `flowScale` 4 (motion estimated at a quarter of the resolution); Learned has none, as it needs `flowScale` 2.

| Version | 1280x960 2x | 1080p 2x | 1440p 2x | 1080p 2x Perf |
|---|---|---|---|---|
| V1 | 0.25 | 0.35 | 0.50 | 0.21 |
| V2 Performance | 0.16 | 0.23 | 0.35 | 0.16 |
| V2 Quality | 0.23 | 0.33 | 0.53 | 0.21 |
| V3 | 0.76 | 1.12 | 1.93 | 0.59 |
| V3 Hybrid | 0.80 | 1.20 | 2.06 | 0.66 |
| V3.5 | 0.98 | 1.49 | 2.37 | 0.81 |
| V3.5 Hybrid | 1.03 | 1.57 | 2.48 | 0.88 |
| V4 | 0.66 | 1.01 | 1.60 | 0.65 |
| V4 Hybrid | 0.70 | 1.08 | 1.71 | 0.73 |
| Learned | 0.86 | 1.38 | 2.71 | n/a |
| Learned (`learnedHalf`) | 0.70 | 1.07 | 1.78 | n/a |

![2x GPU time per real frame pair for each version at 1280x960, 1080p and 1440p; the numbers are in the table above](docs/cost-resolution.svg)

### Higher multipliers (1080p)

![GPU time per real frame pair at 1080p from 2x to 8x for each version; the numbers are in the table below](docs/cost-multiplier.svg)

| Version | 2x | 3x | 4x | 5x | 6x | 7x | 8x |
|---|---|---|---|---|---|---|---|
| V1 | 0.35 | 0.44 | 0.51 | 0.61 | 0.68 | 0.77 | 0.84 |
| V2 Performance | 0.23 | 0.32 | 0.40 | 0.50 | 0.57 | 0.67 | 0.75 |
| V2 Quality | 0.33 | 0.48 | 0.58 | 0.73 | 0.84 | 0.99 | 1.11 |
| V3 | 1.12 | 1.38 | 1.66 | 1.94 | 2.21 | 2.47 | 2.75 |
| V3 Hybrid | 1.20 | 1.55 | 1.89 | 2.25 | 2.58 | 2.92 | 3.26 |
| V3.5 | 1.49 | 1.76 | 2.04 | 2.31 | 2.58 | 2.85 | 3.11 |
| V3.5 Hybrid | 1.57 | 1.92 | 2.25 | 2.59 | 2.95 | 3.30 | 3.63 |
| V4 | 1.01 | 1.33 | 1.64 | 1.96 | 2.27 | 2.59 | 2.90 |
| V4 Hybrid | 1.08 | 1.47 | 1.84 | 2.23 | 2.61 | 2.99 | 3.37 |
| Learned | 1.38 | 1.46 | 1.53 | 1.63 | 1.70 | 1.80 | 1.87 |
| Learned (`learnedHalf`) | 1.07 | 1.17 | 1.26 | 1.34 | 1.43 | 1.53 | 1.60 |

V4 is the cheapest of V3, V3.5 and V4 up to 4x, about equal to V3 at 5x, and V3 is cheaper from 6x on. Learned costs about 0.08 ms per further frame, so at 1080p it is cheaper than V3 and V4 from 4x, but at 1440p 2x it is the most expensive.

<details>
<summary>All measurements</summary>

Every configuration and all three rounds, in GPU milliseconds per real frame pair; also as [docs/measurements.csv](docs/measurements.csv). "Profiled" is the sum of the per-pass GPU timestamps, "Back-to-back" the time per pair when pairs run one after another. The tables above show the median of the three profiled runs. To run the benchmark, see [Testing and benchmarking](TECHNICAL.md#testing-and-benchmarking).

**1280x960, default settings**

| Multiplier | Version | Profiled 1 | Profiled 2 | Profiled 3 | Back-to-back 1 | Back-to-back 2 | Back-to-back 3 |
|---|---|---|---|---|---|---|---|
| 2x | V1 | 0.2474 | 0.2478 | 0.2578 | 0.228 | 0.2272 | 0.2291 |
| 2x | V2 Performance | 0.1575 | 0.1578 | 0.1573 | 0.1455 | 0.1454 | 0.146 |
| 2x | V2 Quality | 0.2302 | 0.2289 | 0.2301 | 0.2126 | 0.2127 | 0.214 |
| 2x | V3 | 0.7564 | 0.7511 | 0.7554 | 0.7141 | 0.7169 | 0.7182 |
| 2x | V3 Hybrid | 0.7921 | 0.7979 | 0.7962 | 0.7565 | 0.7601 | 0.7616 |
| 2x | V3.5 | 0.9727 | 0.9761 | 0.978 | 0.9158 | 0.919 | 0.9209 |
| 2x | V3.5 Hybrid | 1.0183 | 1.026 | 1.0298 | 0.9611 | 0.9638 | 0.9664 |
| 2x | V4 | 0.6575 | 0.6566 | 0.6585 | 0.6232 | 0.6261 | 0.6279 |
| 2x | V4 Hybrid | 0.6931 | 0.6991 | 0.6989 | 0.6615 | 0.6648 | 0.6652 |
| 2x | Learned | 0.8584 | 0.8583 | 0.9054 | 0.8298 | 0.8343 | 0.881 |
| 2x | Learned (`learnedHalf`) | 0.697 | 0.7078 | 0.7003 | 0.6712 | 0.6754 | 0.6724 |

**1920x1080, default settings**

| Multiplier | Version | Profiled 1 | Profiled 2 | Profiled 3 | Back-to-back 1 | Back-to-back 2 | Back-to-back 3 |
|---|---|---|---|---|---|---|---|
| 2x | V1 | 0.333 | 0.3492 | 0.3471 | 0.2953 | 0.3105 | 0.3112 |
| 2x | V2 Performance | 0.2202 | 0.2259 | 0.2258 | 0.2005 | 0.2089 | 0.2079 |
| 2x | V2 Quality | 0.3254 | 0.3314 | 0.3318 | 0.3004 | 0.3116 | 0.3139 |
| 2x | V3 | 1.0814 | 1.1204 | 1.1337 | 1.0433 | 1.0916 | 1.0913 |
| 2x | V3 Hybrid | 1.1521 | 1.1992 | 1.2029 | 1.1167 | 1.1641 | 1.1641 |
| 2x | V3.5 | 1.4568 | 1.5034 | 1.4942 | 1.3892 | 1.4134 | 1.4166 |
| 2x | V3.5 Hybrid | 1.522 | 1.5672 | 1.5686 | 1.4492 | 1.4885 | 1.4941 |
| 2x | V4 | 0.982 | 1.0102 | 1.0119 | 0.9402 | 0.9701 | 0.9747 |
| 2x | V4 Hybrid | 1.0452 | 1.0774 | 1.0778 | 1.0033 | 1.0374 | 1.0398 |
| 2x | Learned | 1.3348 | 1.3751 | 1.3765 | 1.3111 | 1.3451 | 1.3453 |
| 2x | Learned (`learnedHalf`) | 1.0661 | 1.0748 | 1.0669 | 1.0308 | 1.0298 | 1.0365 |
| 3x | V1 | 0.4328 | 0.443 | 0.4393 | 0.3838 | 0.3943 | 0.3964 |
| 3x | V2 Performance | 0.3185 | 0.3184 | 0.3221 | 0.29 | 0.2996 | 0.3001 |
| 3x | V2 Quality | 0.4755 | 0.4787 | 0.4799 | 0.4392 | 0.4455 | 0.4541 |
| 3x | V3 | 1.352 | 1.3838 | 1.3911 | 1.3172 | 1.352 | 1.3499 |
| 3x | V3 Hybrid | 1.5043 | 1.5515 | 1.5528 | 1.4623 | 1.4986 | 1.4963 |
| 3x | V3.5 | 1.7235 | 1.7592 | 1.7597 | 1.6435 | 1.684 | 1.6881 |
| 3x | V3.5 Hybrid | 1.8629 | 1.9218 | 1.918 | 1.7864 | 1.8339 | 1.8432 |
| 3x | V4 | 1.3057 | 1.3316 | 1.3398 | 1.2578 | 1.2864 | 1.2855 |
| 3x | V4 Hybrid | 1.44 | 1.4724 | 1.48 | 1.3804 | 1.4124 | 1.4202 |
| 3x | Learned | 1.4517 | 1.4654 | 1.461 | 1.4079 | 1.4213 | 1.4254 |
| 3x | Learned (`learnedHalf`) | 1.1581 | 1.174 | 1.178 | 1.119 | 1.135 | 1.1408 |
| 4x | V1 | 0.5006 | 0.5108 | 0.5093 | 0.4477 | 0.4528 | 0.4591 |
| 4x | V2 Performance | 0.3919 | 0.3971 | 0.3951 | 0.358 | 0.3638 | 0.3657 |
| 4x | V2 Quality | 0.5817 | 0.5844 | 0.5866 | 0.5382 | 0.5455 | 0.5471 |
| 4x | V3 | 1.6254 | 1.6687 | 1.6637 | 1.5816 | 1.6116 | 1.6139 |
| 4x | V3 Hybrid | 1.8488 | 1.8937 | 1.895 | 1.7964 | 1.835 | 1.8368 |
| 4x | V3.5 | 2.0045 | 2.0407 | 2.0428 | 1.923 | 1.95 | 1.9523 |
| 4x | V3.5 Hybrid | 2.2196 | 2.2542 | 2.2716 | 2.1429 | 2.1732 | 2.175 |
| 4x | V4 | 1.6212 | 1.6367 | 1.6474 | 1.5711 | 1.5943 | 1.6033 |
| 4x | V4 Hybrid | 1.814 | 1.8362 | 1.838 | 1.7681 | 1.7853 | 1.7999 |
| 4x | Learned | 1.5161 | 1.5303 | 1.5387 | 1.4734 | 1.49 | 1.4957 |
| 4x | Learned (`learnedHalf`) | 1.2388 | 1.2667 | 1.2617 | 1.1955 | 1.2006 | 1.2108 |
| 5x | V1 | 0.5996 | 0.6072 | 0.6079 | 0.5399 | 0.5453 | 0.5427 |
| 5x | V2 Performance | 0.4884 | 0.4964 | 0.4999 | 0.4525 | 0.4578 | 0.4597 |
| 5x | V2 Quality | 0.7288 | 0.734 | 0.7376 | 0.6799 | 0.6849 | 0.6962 |
| 5x | V3 | 1.907 | 1.9514 | 1.9391 | 1.8498 | 1.8791 | 1.8742 |
| 5x | V3 Hybrid | 2.2188 | 2.2472 | 2.247 | 2.1424 | 2.1642 | 2.1708 |
| 5x | V3.5 | 2.288 | 2.3163 | 2.3138 | 2.1797 | 2.2195 | 2.2245 |
| 5x | V3.5 Hybrid | 2.576 | 2.5906 | 2.6083 | 2.481 | 2.5145 | 2.5196 |
| 5x | V4 | 1.9394 | 1.9645 | 1.9668 | 1.8827 | 1.9026 | 1.9065 |
| 5x | V4 Hybrid | 2.2114 | 2.2295 | 2.2416 | 2.1412 | 2.1613 | 2.1661 |
| 5x | Learned | 1.616 | 1.6295 | 1.6256 | 1.5687 | 1.5762 | 1.5873 |
| 5x | Learned (`learnedHalf`) | 1.3305 | 1.3427 | 1.3527 | 1.282 | 1.2941 | 1.3353 |
| 6x | V1 | 0.6774 | 0.6812 | 0.6814 | 0.6083 | 0.6046 | 0.6144 |
| 6x | V2 Performance | 0.5683 | 0.5696 | 0.5707 | 0.5237 | 0.527 | 0.5273 |
| 6x | V2 Quality | 0.838 | 0.8442 | 0.8487 | 0.7833 | 0.792 | 0.7929 |
| 6x | V3 | 2.1907 | 2.206 | 2.2185 | 2.1078 | 2.1424 | 2.1443 |
| 6x | V3 Hybrid | 2.5527 | 2.5772 | 2.5804 | 2.4848 | 2.5006 | 2.5023 |
| 6x | V3.5 | 2.5549 | 2.5769 | 2.5845 | 2.4541 | 2.4799 | 2.4917 |
| 6x | V3.5 Hybrid | 2.9156 | 2.9574 | 2.9484 | 2.8152 | 2.8455 | 2.8514 |
| 6x | V4 | 2.2503 | 2.27 | 2.2722 | 2.1904 | 2.2065 | 2.2097 |
| 6x | V4 Hybrid | 2.5807 | 2.606 | 2.6112 | 2.5092 | 2.5335 | 2.5417 |
| 6x | Learned | 1.6906 | 1.701 | 1.7014 | 1.6368 | 1.6504 | 1.6533 |
| 6x | Learned (`learnedHalf`) | 1.4207 | 1.4417 | 1.4343 | 1.3555 | 1.3566 | 1.3454 |
| 7x | V1 | 0.7683 | 0.7691 | 0.77 | 0.6952 | 0.6996 | 0.6964 |
| 7x | V2 Performance | 0.671 | 0.6741 | 0.6724 | 0.6153 | 0.615 | 0.6155 |
| 7x | V2 Quality | 0.9887 | 0.991 | 1.0034 | 0.9244 | 0.9405 | 0.9361 |
| 7x | V3 | 2.4596 | 2.4737 | 2.4874 | 2.3875 | 2.3996 | 2.4062 |
| 7x | V3 Hybrid | 2.9075 | 2.9223 | 2.9272 | 2.8283 | 2.8327 | 2.8346 |
| 7x | V3.5 | 2.8306 | 2.8562 | 2.8495 | 2.7233 | 2.7322 | 2.745 |
| 7x | V3.5 Hybrid | 3.2747 | 3.2993 | 3.3008 | 3.1614 | 3.1808 | 3.1789 |
| 7x | V4 | 2.5717 | 2.5882 | 2.5865 | 2.4998 | 2.5162 | 2.5159 |
| 7x | V4 Hybrid | 2.9681 | 2.9858 | 2.9915 | 2.8867 | 2.8983 | 2.9121 |
| 7x | Learned | 1.7932 | 1.7962 | 1.8097 | 1.7272 | 1.7344 | 1.744 |
| 7x | Learned (`learnedHalf`) | 1.5168 | 1.5305 | 1.5296 | 1.4464 | 1.4327 | 1.4518 |
| 8x | V1 | 0.8327 | 0.8411 | 0.8492 | 0.7667 | 0.7692 | 0.7677 |
| 8x | V2 Performance | 0.7468 | 0.7476 | 0.75 | 0.689 | 0.6893 | 0.6969 |
| 8x | V2 Quality | 1.1091 | 1.113 | 1.1175 | 1.0356 | 1.0348 | 1.0451 |
| 8x | V3 | 2.747 | 2.751 | 2.7618 | 2.6351 | 2.662 | 2.6576 |
| 8x | V3 Hybrid | 3.2621 | 3.2594 | 3.2604 | 3.1468 | 3.1729 | 3.1766 |
| 8x | V3.5 | 3.0978 | 3.1148 | 3.1247 | 2.9845 | 3.003 | 3.0023 |
| 8x | V3.5 Hybrid | 3.6174 | 3.6325 | 3.6433 | 3.487 | 3.5074 | 3.5216 |
| 8x | V4 | 2.8884 | 2.8983 | 2.8994 | 2.8061 | 2.8148 | 2.8241 |
| 8x | V4 Hybrid | 3.3506 | 3.3681 | 3.3752 | 3.2597 | 3.2797 | 3.2885 |
| 8x | Learned | 1.8678 | 1.8736 | 1.8852 | 1.8029 | 1.8065 | 1.8052 |
| 8x | Learned (`learnedHalf`) | 1.5903 | 1.6044 | 1.6101 | 1.5149 | 1.5129 | 1.5283 |

**1920x1080, Perf (`flowScale` 4)**

| Multiplier | Version | Profiled 1 | Profiled 2 | Profiled 3 | Back-to-back 1 | Back-to-back 2 | Back-to-back 3 |
|---|---|---|---|---|---|---|---|
| 2x | V1 | 0.205 | 0.2052 | 0.204 | 0.1847 | 0.1821 | 0.1841 |
| 2x | V2 Performance | 0.1552 | 0.1551 | 0.1542 | 0.1423 | 0.1449 | 0.145 |
| 2x | V2 Quality | 0.2142 | 0.2124 | 0.2135 | 0.2035 | 0.2016 | 0.2035 |
| 2x | V3 | 0.5944 | 0.5869 | 0.59 | 0.5575 | 0.5576 | 0.5585 |
| 2x | V3 Hybrid | 0.658 | 0.6617 | 0.6623 | 0.6287 | 0.6306 | 0.6302 |
| 2x | V3.5 | 0.8097 | 0.7998 | 0.8086 | 0.7354 | 0.7381 | 0.7389 |
| 2x | V3.5 Hybrid | 0.8782 | 0.8777 | 0.8828 | 0.8052 | 0.8079 | 0.8082 |
| 2x | V4 | 0.6471 | 0.6482 | 0.6488 | 0.6161 | 0.6185 | 0.6186 |
| 2x | V4 Hybrid | 0.725 | 0.7286 | 0.7256 | 0.69 | 0.6948 | 0.6939 |

**2560x1440, default settings**

| Multiplier | Version | Profiled 1 | Profiled 2 | Profiled 3 | Back-to-back 1 | Back-to-back 2 | Back-to-back 3 |
|---|---|---|---|---|---|---|---|
| 2x | V1 | 0.5048 | 0.5088 | 0.5044 | 0.461 | 0.4663 | 0.4667 |
| 2x | V2 Performance | 0.3451 | 0.3479 | 0.3472 | 0.3234 | 0.3262 | 0.3258 |
| 2x | V2 Quality | 0.5274 | 0.5311 | 0.5262 | 0.4992 | 0.5026 | 0.501 |
| 2x | V3 | 1.9148 | 1.9286 | 1.9306 | 1.863 | 1.8767 | 1.8762 |
| 2x | V3 Hybrid | 2.0493 | 2.0609 | 2.0581 | 1.9975 | 2.0092 | 2.0092 |
| 2x | V3.5 | 2.338 | 2.365 | 2.3727 | 2.2677 | 2.2825 | 2.2848 |
| 2x | V3.5 Hybrid | 2.4662 | 2.4838 | 2.4817 | 2.4012 | 2.4151 | 2.4148 |
| 2x | V4 | 1.5978 | 1.6026 | 1.6141 | 1.5526 | 1.5621 | 1.5612 |
| 2x | V4 Hybrid | 1.7049 | 1.7132 | 1.7106 | 1.6665 | 1.6728 | 1.6736 |
| 2x | Learned | 2.6997 | 2.7106 | 2.7395 | 2.6914 | 2.6915 | 2.7183 |
| 2x | Learned (`learnedHalf`) | 1.7766 | 1.7737 | 1.7836 | 1.7237 | 1.7249 | 1.7346 |

</details>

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
- **V4:** no quality measurement yet.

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
