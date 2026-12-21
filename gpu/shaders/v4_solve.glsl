// MotionVersion::V4: the evidence of an area and its best affine motion (gpu/V4.md, "Evidence tree"). Included after v4_common.glsl by v4_tree and v4_cam.
// Evidence = the normal equations of a weighted least-squares affine motion v(X) = (a . phi, b . phi), phi = (1, X, Y), over points with motion v and
// information L: 26 floats: [0..5] sum L.xx phi phi^T, [6..11] sum L.xy phi phi^T, [12..17] sum L.yy phi phi^T (each as 1, X, Y, XX, XY, YY),
// [18..20] sum phi (L v).x, [21..23] sum phi (L v).y, [24] sum v^T L v, [25] the number of points (sum of trust). Evidence of disjoint areas in the same
// coordinates adds.
const int V4_EV = 26;

void v4EvPoint(inout float e[V4_EV], vec2 X, vec2 v, vec3 L, float n) {   // adds one point at X (area coordinates)
    float pp[6];
    pp[0] = 1.0; pp[1] = X.x; pp[2] = X.y; pp[3] = X.x * X.x; pp[4] = X.x * X.y; pp[5] = X.y * X.y;
    const vec2 h = v4Mul(L, v);
    [[unroll]] for (int i = 0; i < 6; i++) { e[i] += L.x * pp[i]; e[6 + i] += L.y * pp[i]; e[12 + i] += L.z * pp[i]; }
    [[unroll]] for (int i = 0; i < 3; i++) { e[18 + i] += h.x * pp[i]; e[21 + i] += h.y * pp[i]; }
    e[24] += dot(v, h);
    e[25] += n;
}

// The best affine motion of an area. Xc: the place asked, in the evidence's coordinates; sc: flow px per unit of X, Y. The expected motion: vp at X = 0 and
// the linear part Ap (per flow px); alpha: how far the linear part may be from Ap (sd, per flow px). vp counts almost nothing: it only decides what the
// evidence leaves open (nothing but parallel lines: the motion along them). th: the 6 parameters (a0 a1 a2 b0 b1 b2) in the evidence's coordinates.
// Result: the motion at Xc, the linear part, and the covariance of a point's motion there: the uncertainty of the fit plus the scatter of the area's
// points around it beyond their own error bars (an area that holds two motions scatters, so it is not sure).
V4Fit v4SolveArea(in float e[V4_EV], vec2 Xc, vec2 sc, vec2 vp, vec4 Ap, float alpha, out float th[6]) {
    float M[36], C[36], r[6], d[6], p[6];
    [[unroll]] for (int i = 0; i < 3; i++)
        [[unroll]] for (int j = 0; j < 3; j++) {
            const int a = min(i, j), b = max(i, j), s = a == 0 ? b : a + b + 1;   // phi phi^T (row, column) -> the 6 stored sums
            M[6 * i + j] = e[s];
            M[6 * i + j + 3] = e[6 + s];
            M[6 * (i + 3) + j] = e[6 + s];
            M[6 * (i + 3) + j + 3] = e[12 + s];
        }
    [[unroll]] for (int i = 0; i < 6; i++) r[i] = e[18 + i];
    const float d0 = 1e-5 + 1e-5 * (e[0] + e[12]);   // (relative: the pivots of a 32-bit factorisation carry an error of about 1e-7 of the diagonal)
    const vec2 pl = 1.0 / max(alpha * alpha * sc * sc, vec2(1e-12));   // prior information of the linear parameters (a1 = dvx/dx sc.x, ...)
    d[0] = d0; d[1] = pl.x + d0; d[2] = pl.y + d0; d[3] = d0; d[4] = pl.x + d0; d[5] = pl.y + d0;
    p[0] = vp.x; p[1] = Ap.x * sc.x; p[2] = Ap.y * sc.y; p[3] = vp.y; p[4] = Ap.z * sc.x; p[5] = Ap.w * sc.y;
    // Cholesky, M + diag(d) = C C^T
    [[unroll]] for (int j = 0; j < 6; j++)
        [[unroll]] for (int i = 0; i < 6; i++) {
            if (i < j) continue;
            float s = M[6 * i + j] + (i == j ? d[i] : 0.0);
            [[unroll]] for (int k = 0; k < 5; k++) if (k < j) s -= C[6 * i + k] * C[6 * j + k];
            C[6 * i + j] = i == j ? sqrt(max(s, 0.5 * d[i])) : s / C[7 * j];
        }
    float y[6], g[6], w[6];   // C y = r + d p; C g = (phi, 0); C w = (0, phi)
    float ph[3];
    ph[0] = 1.0; ph[1] = Xc.x; ph[2] = Xc.y;
    [[unroll]] for (int i = 0; i < 6; i++) {
        float a = r[i] + d[i] * p[i], b = i < 3 ? ph[i % 3] : 0.0, c = i < 3 ? 0.0 : ph[i % 3];
        [[unroll]] for (int k = 0; k < 5; k++)
            if (k < i) { a -= C[6 * i + k] * y[k]; b -= C[6 * i + k] * g[k]; c -= C[6 * i + k] * w[k]; }
        y[i] = a / C[7 * i]; g[i] = b / C[7 * i]; w[i] = c / C[7 * i];
    }
    [[unroll]] for (int n = 0; n < 6; n++) {
        const int i = 5 - n;
        float a = y[i];
        [[unroll]] for (int k = 1; k < 6; k++) if (k > i) a -= C[6 * k + i] * th[k];
        th[i] = a / C[7 * i];
    }
    V4Fit f;
    f.v = vec2(th[0] + th[1] * Xc.x + th[2] * Xc.y, th[3] + th[4] * Xc.x + th[5] * Xc.y);
    f.A = vec4(th[1] / sc.x, th[2] / sc.y, th[4] / sc.x, th[5] / sc.y);
    f.S = vec3(0.0);
    float R = e[24];   // the points' misfit: sum (v - v_fit)^T L (v - v_fit)
    [[unroll]] for (int i = 0; i < 6; i++) {
        f.S += vec3(g[i] * g[i], g[i] * w[i], w[i] * w[i]);
        float Mt = 0.0;
        [[unroll]] for (int j = 0; j < 6; j++) Mt += M[6 * i + j] * th[j];
        R += th[i] * (Mt - 2.0 * r[i]);
    }
    f.S += v4Iso(2.0 * max(R - 2.0 * e[25], 0.0) / max(e[0] + e[12], 1e-6));   // (x 2: as if all the scatter lay along one axis, which is what two motions do)
    f.n = e[25];
    return f;
}
