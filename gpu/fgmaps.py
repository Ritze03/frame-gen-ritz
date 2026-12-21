#!/usr/bin/env python3
"""Reads fgtest --dump files (pair_NNNN.fgmaps) and derives v1's per-pixel debug maps.

  fgmaps.py DUMP.fgmaps OUTPREFIX   -> OUTPREFIX_u.png (trust u, 0..255), _e.png (raw mismatch e), _cand.png (pixfield candidate,
                                       colour coded), _flow.png (per-pixel half-vector, HSV coded)

Layout (fgtest.cpp, Interpolator::recordDebugMaps): 64-byte header, block field (bw*bh vec2 f32), per-pixel half-vector field
(fw*fh vec2 f32, midpoint grid), packed mismatch e (eStride*H uint32, 4 px per word, low byte first). Header version 5: words
14-15 = motionVersion, v2Mode (printed); version 1: the same maps; versions 2-4 (the old V2, tag v2-occlusion): the same maps
first, its own extras after them are ignored.
MotionVersion::V2 (header words 14-15): Performance dumps only its cleaned block field (the rest is zero): OUTPREFIX_block.png.
Quality dumps its cleaned block field, its per-pixel field in the pixel-field slot, and its coverage in the first fw*fh words of the
e slot (flowScale >= 2; one uint32 per flow pixel: cP | cC << 11 (11 bits each), static-overlay mask z << 22 (10 bits),
shaders/v2_quality.glsl): OUTPREFIX_flow.png, _block.png and _cov.png (red: curr does not show the content (the gather leans to
prev), blue: prev does not, green: both do, white: the static-overlay mask). V1's maps follow.
u = ramp(7x7 box of e (replicate border), trustLow..trustHigh) as resolve.comp computes it; the candidate index is recovered by
matching the stored per-pixel vector against the 7 candidates of pixfield.comp (first match wins, as the first candidate wins ties):
0 bilinear block field, 1 own block, 2 above, 3 below, 4 left, 5 right, 6 zero.
"""
import sys

import numpy as np

CAND_NAMES = ["bilinear", "own", "up", "down", "left", "right", "zero"]
# colours of the candidate map: bilinear dark grey (the smooth default), own white, neighbours saturated, zero black-blue
CAND_RGB = np.array([[60, 60, 60], [255, 255, 255], [255, 60, 60], [60, 255, 60], [60, 120, 255], [255, 220, 0], [0, 0, 140]],
                    np.uint8)


def load(path):
    raw = open(path, "rb").read()
    h = np.frombuffer(raw[:64], np.uint32)
    hf = np.frombuffer(raw[40:56], np.float32)
    assert h[0] == 0x504D4746 and 1 <= h[1] <= 5, "not an fgmaps v1 - v5 file"
    W, H, fw, fh, bw, bh, fscale, es = (int(x) for x in h[2:10])
    o = 64
    block = np.frombuffer(raw, np.float32, bw * bh * 2, o).reshape(bh, bw, 2); o += bw * bh * 8
    pf = np.frombuffer(raw, np.float32, fw * fh * 2, o).reshape(fh, fw, 2); o += fw * fh * 8
    ew = np.frombuffer(raw, np.uint32, es * H, o).reshape(H, es)
    e = np.stack([(ew >> (8 * i)) & 255 for i in range(4)], -1).reshape(H, es * 4)[:, :W].astype(np.float32)
    ver = int(h[1])
    algo = ("v1", "v2", "v2", "v3", "v4")[min(int(h[14]), 4)] if ver >= 5 else ("v2" if ver >= 2 else "v1")
    if algo in ("v3", "v4"):   # MotionVersion::V3 and V4 (gpu/V3.md): both dump the full F01 (prev -> curr, flow px); the other versions dump half vectors
        block, pf = block / 2, pf / 2
    mode = ("quality", "performance")[min(int(h[15]), 1)] if ver >= 5 else None
    return dict(W=W, H=H, fw=fw, fh=fh, bw=bw, bh=bh, fscale=fscale, block=block, pf=pf, e=e,
                trustLow=float(hf[0]), trustHigh=float(hf[1]), version=ver, algo=algo, mode=mode)


def box(img, r):
    """(2r+1)^2 box mean, replicate border."""
    p = np.pad(img, r, mode="edge").astype(np.float64)
    c = p.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    n = 2 * r + 1
    s = c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    return (s / (n * n)).astype(np.float32)


def trust(d):
    """per-pixel weight of the held nearer real frame (resolve.comp's t)"""
    eb = box(d["e"], 3)
    return np.clip((eb - d["trustLow"]) / (d["trustHigh"] - d["trustLow"]), 0.0, 1.0)


def candidates(d):
    """(7, fh, fw, 2) candidate vectors of pixfield.comp"""
    B, bw, bh, fw, fh = d["block"], d["bw"], d["bh"], d["fw"], d["fh"]
    qy, qx = np.mgrid[0:fh, 0:fw]
    by, bx = qy // 8, qx // 8

    def bv(y, x):
        return B[np.clip(y, 0, bh - 1), np.clip(x, 0, bw - 1)]
    sy, sx = (qy + 0.5) / 8 - 0.5, (qx + 0.5) / 8 - 0.5
    iy, ix = np.floor(sy).astype(int), np.floor(sx).astype(int)
    fy, fx = (sy - iy)[..., None], (sx - ix)[..., None]
    bil = (bv(iy, ix) * (1 - fx) + bv(iy, ix + 1) * fx) * (1 - fy) + (bv(iy + 1, ix) * (1 - fx) + bv(iy + 1, ix + 1) * fx) * fy
    return np.stack([bil, bv(by, bx), bv(by - 1, bx), bv(by + 1, bx), bv(by, bx - 1), bv(by, bx + 1), np.zeros_like(bil)])


def cand_index(d, tol=1e-3):
    c = candidates(d)
    dist = np.abs(c - d["pf"][None]).max(-1)
    idx = np.full(dist.shape[1:], 7, np.uint8)   # 7 = no match (should not happen)
    for k in range(6, -1, -1):
        idx[dist[k] <= tol] = k
    return idx, c


def upsample(m, d):
    """flow res -> full res (nearest)"""
    s = d["fscale"]
    return np.repeat(np.repeat(m, s, 0), s, 1)[:d["H"], :d["W"]]


def flow_rgb(v, scale=None):
    mag = np.hypot(v[..., 0], v[..., 1])
    scale = scale or max(np.percentile(mag, 99), 1e-3)
    ang = (np.arctan2(v[..., 1], v[..., 0]) / (2 * np.pi)) % 1.0
    val = np.clip(mag / scale, 0, 1)
    h6 = ang * 6
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p, q, t = np.zeros_like(val), 1 - f, f
    rgb = np.select([i[..., None] == k for k in range(6)],
                    [np.stack(x, -1) for x in [(1 + 0 * f, t, p), (q, 1 + 0 * f, p), (p, 1 + 0 * f, t), (p, q, 1 + 0 * f),
                                               (t, p, 1 + 0 * f), (1 + 0 * f, p, q)]])
    return (rgb * val[..., None] * 255).astype(np.uint8)


def main():
    from PIL import Image
    d = load(sys.argv[1])
    pre = sys.argv[2]
    print("fgmaps version %d, algo %s%s" % (d["version"], d["algo"], ", v2Mode " + d["mode"] if d["algo"] == "v2" and d["mode"] else ""))
    if d["algo"] == "v2" and d["mode"] is not None:
        Image.fromarray(flow_rgb(d["block"])).save(pre + "_block.png")
        if d["mode"] == "quality":
            Image.fromarray(flow_rgb(d["pf"])).save(pre + "_flow.png")
            raw = open(sys.argv[1], "rb").read()
            n = d["fw"] * d["fh"]
            off = 64 + d["bw"] * d["bh"] * 8 + n * 8
            if len(raw) >= off + n * 4:
                w = np.frombuffer(raw, np.uint32, n, off).reshape(d["fh"], d["fw"])
                cp, cc = (w & 2047) / 2047.0, ((w >> 11) & 2047) / 2047.0
                z = ((w >> 22) / 1023.0)[..., None]
                rgb = np.stack([1 - cc, np.minimum(cp, cc), 1 - cp], -1) * (1 - z) + z
                Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)).save(pre + "_cov.png")
                print("coverage: prev hidden %.4f, curr hidden %.4f, static overlay %.4f" %
                      (float((cp < 0.5).mean()), float((cc < 0.5).mean()), float((z > 0.5).mean())))
        return
    Image.fromarray((trust(d) * 255 + 0.5).astype(np.uint8)).save(pre + "_u.png")
    Image.fromarray(np.clip(d["e"] * 4, 0, 255).astype(np.uint8)).save(pre + "_e.png")
    idx, _ = cand_index(d)
    Image.fromarray(CAND_RGB[np.minimum(idx, 6)]).save(pre + "_cand.png")
    Image.fromarray(flow_rgb(d["pf"])).save(pre + "_flow.png")
    print("candidate share:", {CAND_NAMES[k]: round(float((idx == k).mean()), 4) for k in range(7)},
          "unmatched", float((idx == 7).mean()))


if __name__ == "__main__":
    main()
