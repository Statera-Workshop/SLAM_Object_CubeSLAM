"""
CubeSLAM - monocular 3D object SLAM with cuboids (Yang and Scherer, IEEE T-RO 2019).

Idea: one image is enough to guess a 3D box. The parallel edges of a cuboid meet in three VANISHING POINTS that depend only on the camera
rotation and the yaw of the object. With them, one corner on the upper side of the 2D box fixes all eight corners.
  1. For many yaw angles and many positions of the top corner the other corners are found by intersecting lines (proposals).
  2. A proposal is good when its edges lie on image edges. The best one is lifted to 3D by intersecting its bottom corners with the ground.
  3. All frames together: camera poses and cuboids are optimised with odometry factors, the 3D measurement of each frame and the 2D box.
Input here: odometry that drifts in heading and position (height and gravity direction are known, as the method assumes), noisy 2D boxes and noisy points on the visible cuboid edges.
"""
import numpy as np
from slam_core import camera, exp_so3, levenberg, log_so3, look_at, project

EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def corners(c):
    """Cuboid (x, y, yaw, length, width, height) that stands on the ground -> 8 corners; 0-3 bottom, 4-7 top."""
    x, y, t, l, w, h = c
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    q = np.array([[a, b] for a in (-l / 2, l / 2) for b in (-w / 2, w / 2)]) @ R.T + [x, y]
    return np.r_[np.c_[q, np.zeros(4)], np.c_[q, np.full(4, h)]]


def meet(a, b, c, d):
    """Intersection of the image lines a-b and c-d (homogeneous points)."""
    x = np.cross(np.cross(a, b), np.cross(c, d))
    return x / x[2] if abs(x[2]) > 1e-9 else np.array([1e9, 1e9, 1.])


def ground(R, p, K, u):
    """Intersection of the viewing ray of pixel u with the floor z = 0."""
    d = R @ np.linalg.solve(K, u)
    return p - d * p[2] / d[2] if d[2] < -1e-6 else None


def propose(R, p, K, box, edge_pts):
    """Steps 1 and 2 for one image. Returns the best cuboid or None."""
    u0, v0, u1, v1 = box
    L, Rr, B = (np.array([u0, 0, 1.]), np.array([u0, 1, 1.])), (np.array([u1, 0, 1.]), np.array([u1, 1, 1.])), (np.array([0, v1, 1.]), np.array([1, v1, 1.]))
    VZ = K @ R.T @ np.array([0, 0, 1.])
    best = (np.inf, None)
    for t in np.linspace(0, np.pi / 2, 30, endpoint=False):
        V = [K @ R.T @ np.array([np.cos(t), np.sin(t), 0]), K @ R.T @ np.array([-np.sin(t), np.cos(t), 0])]
        for s in np.linspace(.08, .92, 14):
            a = np.array([u0 + s * (u1 - u0), v0, 1.])                         # far top corner, it touches the upper side of the box
            for V1, V2, sw in ((V[0], V[1], 0), (V[1], V[0], 1)):
                b, c = meet(V1, a, *Rr), meet(V2, a, *L)                       # right and left top corners touch the sides
                d = meet(V1, c, V2, b)                                         # near top corner
                if not (v0 <= b[1] < v1 and v0 <= c[1] < v1 and max(b[1], c[1]) <= d[1] + 1 < v1 and u0 < d[0] < u1):
                    continue
                e = meet(VZ, d, *B)                                            # below it: near bottom corner on the lower side of the box
                f, g = meet(V1, e, VZ, c), meet(V2, e, VZ, b)                  # left and right bottom corners
                if not (f[1] > c[1] and g[1] > b[1] and f[1] <= v1 + 2 and g[1] <= v1 + 2):
                    continue
                P = [ground(R, p, K, q) for q in (e, f, g)]
                if any(q is None for q in P):
                    continue
                # score: distance of the image edge points to the 9 visible edges of the proposal
                A = np.array([q[:2] for q in (a, a, b, c, d, b, c, e, e)])
                Bq = np.array([q[:2] for q in (b, c, d, d, e, g, f, f, g)])
                w = Bq - A
                k = np.clip(((edge_pts[:, None] - A) * w).sum(2) / ((w ** 2).sum(1) + 1e-9), 0, 1)
                dist = np.linalg.norm(edge_pts[:, None] - A - k[..., None] * w, axis=2).min(1)
                score = np.minimum(dist, 10).mean()
                if score < best[0]:
                    E, Fp, Gp = P
                    l1, l2 = np.linalg.norm(Fp - E), np.linalg.norm(Gp - E)    # f lies along V1, g along V2
                    ce = (Fp + Gp) / 2
                    # height: the point above E that projects to d
                    ray = R @ np.linalg.solve(K, d)
                    h = p[2] + ray[2] * np.linalg.norm(E[:2] - p[:2]) / np.linalg.norm(ray[:2])
                    if .1 < h < 3 and .1 < l1 < 4 and .1 < l2 < 4:
                        best = (score, np.r_[ce[:2], t, (l2, l1, h) if sw else (l1, l2, h)])
    return best


def same_yaw(c, ref):
    """A cuboid looks the same after 90 degree turns with length and width exchanged: choose the version nearest to ref."""
    c = c.copy()
    while c[2] - ref > np.pi / 4:
        c[2] -= np.pi / 2
        c[3], c[4] = c[4], c[3]
    while c[2] - ref < -np.pi / 4:
        c[2] += np.pi / 2
        c[3], c[4] = c[4], c[3]
    return c


def simulate(seed, n=40):
    rng = np.random.RandomState(seed)
    K, wh = camera(300., (640, 480))
    gt = []
    for a in np.linspace(0, 2 * np.pi, n):
        q = np.array([5.2 * np.cos(a), 5.2 * np.sin(a), 2.3 + .2 * np.sin(2 * a)])
        gt.append((look_at(q, [0, 0, .3]), q))
    pos = np.array([[0, 0], [1.9, .3], [-1.7, .9], [.3, -2.], [-.9, -1.6], [.6, 2.1]]) + rng.normal(0, .15, (6, 2))
    obj = [np.r_[c, rng.uniform(0, np.pi / 2), rng.uniform(.6, 1.1), rng.uniform(.4, .7), rng.uniform(.5, 1.)] for c in pos]
    bias = np.r_[0, 0, rng.normal(0, .012), rng.normal(0, .012, 3)]
    # the method needs the camera height and the direction of gravity, so only heading and horizontal position drift
    odo = [(Ra.T @ Rb @ exp_so3(Rb.T @ (bias[:3] + rng.normal(0, 1, 3) * [3e-4, 3e-4, .006])), Ra.T @ (pb - pa + rng.normal(0, 1, 3) * [.02, .02, .002] + bias[3:] * [1.5, 1.5, 0])) for (Ra, pa), (Rb, pb) in zip(gt[:-1], gt[1:])]
    obs = []
    for i, (R, p) in enumerate(gt):
        for j, c in enumerate(obj):
            X = corners(c)
            u, z = project(R, p, X, K)
            if z.min() < .5 or u.min() < 0 or u[:, 0].max() > wh[0] or u[:, 1].max() > wh[1] or rng.rand() < .1:
                continue
            hidden = np.argmax(np.linalg.norm(X[:4] - p, axis=1))              # the far bottom corner and its edges are not visible
            pts = [u[a] + (u[b] - u[a]) * k for a, b in EDGES if hidden not in (a, b) for k in np.linspace(0, 1, 12)]
            obs.append((i, j, np.r_[u.min(0), u.max(0)] + rng.normal(0, 1.5, 4), np.array(pts) + rng.normal(0, 1., (len(pts), 2))))
    return K, gt, obj, odo, obs


def run(seed):
    K, gt, obj, odo, obs = simulate(seed)
    dead = [gt[0]]
    for dR, dp in odo:
        dead.append((dead[-1][0] @ dR, dead[-1][1] + dead[-1][0] @ dp))
    n = len(gt)
    meas = []                                                                  # single-image cuboids, stored relative to their camera
    for i, j, b, e in obs:
        s, c = propose(*dead[i], K, b, e)
        if c is not None and s < 4:
            meas.append((i, j, c, b))
    C0 = []
    for j in range(len(obj)):
        last = None                                                            # the path drifts, so each view is compared with the view before it
        for a, (i, k, c, b) in enumerate(meas):
            if k == j:
                last = c = c if last is None else same_yaw(c, last[2])
                meas[a] = (i, k, c, b)
        C0.append(np.median([c for i, k, c, _ in meas if k == j][:5], 0))      # the first views have the least drift
    C0 = np.array(C0)
    rel = []
    for i, j, c, b in meas:                                                    # step 3: object position and yaw seen from the camera, horizontal frame
        R, p = dead[i]
        f = np.arctan2(R[1, 2], R[0, 2])
        q = np.array([[np.cos(f), np.sin(f)], [-np.sin(f), np.cos(f)]]) @ (c[:2] - p[:2])
        rel.append((i, j, q, c[2] - f, c[3:], b))

    def split(x):
        d = np.r_[np.zeros(6), x[:6 * (n - 1)]].reshape(n, 6)
        return [(R @ exp_so3(a[:3]), p + a[3:]) for (R, p), a in zip(dead, d)], x[6 * (n - 1):].reshape(-1, 6)

    def residuals(x):
        T, C = split(x)
        r = []
        for (Ra, pa), (Rb, pb), (dR, dp) in zip(T[:-1], T[1:], odo):
            r += [log_so3(dR.T @ Ra.T @ Rb) / .01, (Ra.T @ (pb - pa) - dp) / .025]
        X = [corners(c) for c in C]
        for i, j, q, t, s, b in rel:
            R, p = T[i]
            f = np.arctan2(R[1, 2], R[0, 2])
            g = np.array([[np.cos(f), np.sin(f)], [-np.sin(f), np.cos(f)]]) @ (C[j][:2] - p[:2])
            dy = (C[j][2] - f - t + np.pi) % (2 * np.pi) - np.pi
            u, _ = project(R, p, X[j], K)
            r += [(g - q) / .15, [dy / .15], (C[j][3:] - s) / .1, (np.r_[u.min(0), u.max(0)] - b) / 2.]
        return np.concatenate(r)
    m0 = 6 * (n - 1)                                                           # sparsity: odometry rows, then 10 rows per measurement
    S = np.zeros((m0 + 10 * len(rel), m0 + 6 * len(obj)), bool)
    for i in range(n - 1):
        S[6 * i:6 * i + 6, max(0, 6 * (i - 1)):6 * i + 6] = True
    for a, m in enumerate(rel):
        rows = slice(m0 + 10 * a, m0 + 10 * a + 10)
        if m[0]:
            S[rows, 6 * (m[0] - 1):6 * m[0]] = True
        S[rows, m0 + 6 * m[1]:m0 + 6 * m[1] + 6] = True
    x = np.r_[np.zeros(m0), C0.ravel()]
    for d in (50., 8., 2.):                                                    # the start drifts a lot: robust weights only at the end
        x = levenberg(residuals, x, S, 25, d)
    T, C = split(x)
    ov = lambda M: float(np.median([np.linalg.norm(c[:2] - o[:2]) for c, o in zip(M, obj)]))
    return [p for _, p in T], [p for _, p in gt], dict(reference=[p for _, p in dead], objects=len(obj), image_cuboids=len(meas), detections=len(obs), median_object_error_m=ov(C), median_object_error_at_start_m=ov(C0))
