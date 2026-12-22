# Test fixture for training on photos (osplat itself needs no Python; numpy
# and Pillow make the fixture): python3 testdata/photo_scene.py OUT [sh [up]] [brush] [clean]
#   ./osplat --colmap OUT/undistorted --train 0 OUT/scene.ply          about 48 dB
#   ./osplat --colmap OUT/undistorted --train 0 OUT/scene_flipped.ply  about 20 dB
#   ./osplat --colmap OUT/undistorted --from-points --train N --export T.ply   from COLMAP's points
# testdata/run.sh runs these and the rest of the photo paths, with limits.
# With a second argument sh: the splats carry view-dependent colour (SH degree
# 3, Brush's 59-property layout) and the photos show it:
#   ./osplat --colmap OUT/undistorted --train 0 --photo-sh OUT/scene.ply  SH well above base
# With sh up as well, every splat also looks brighter from above (degree 1,
# -C1 y with y down, as a drone capture's SH can: its cameras are all above),
# and the photos are all taken from above: what --photo-bake-sh recovers.
# Photo frame_09's pose is written 3 degrees off, as COLMAP sometimes poses
# one badly: --check colmap fails on it and names it, and training leaves it
# out. "clean" anywhere after OUT writes every pose as rendered, which
# --check colmap passes.
# "knocked" anywhere after OUT: every pose but the held-out photos' (every 8th) is
# written a pixel or two off, as COLMAP's are, and the true ones beside them in
# poses_true.txt: what --photo-poses has to find (testdata/pose_error.py).
# "low" anywhere after OUT: taken from 1.2 m up under a pale sky, so the photos
# show it over the horizon: what osplat sky, --sky and --photo-sky work on.
# A test scene for osplat's photo judge, made without osplat's code: a 3DGS .ply
# of isotropic splats in COLMAP's frame (y down), "photos" of it rendered here
# with COLMAP's pinhole (u = fx x/z + cx, pixel centres at index + 0.5) and
# 3DGS's blend, and the COLMAP text model in the collector's layout
# (undistorted/images, undistorted/sparse/0). Also the same splats with y
# negated: a capture in the wrong frame.
import math, os, struct, sys
import numpy as np
from PIL import Image
out = sys.argv[1]
with_sh = len(sys.argv) > 2 and sys.argv[2] == "sh"
sh_up = with_sh and len(sys.argv) > 3 and sys.argv[3] == "up"
# "brush" anywhere after OUT: the photos drawn by Brush's rules (0074), not
# 3DGS's: each splat out to where its alpha falls to 1/255 (no 3 sigma
# edge) and alpha capped at 0.999 (not 0.99). The default's hard 3 sigma
# edge and 0.99 cap are what osplat trained with before 0070 and 0071, so a
# trainer with those rules fits the default fixture by construction.
brush_rules = "brush" in sys.argv[2:]
clean = "clean" in sys.argv[2:]
low = "low" in sys.argv[2:]
knocked = "knocked" in sys.argv[2:]
knock = np.random.default_rng(5)
ALPHA_CAP = 0.999 if brush_rules else 0.99
rng = np.random.default_rng(3)
C0 = 0.28209479177387814
W, H, F, CX, CY = 480, 270, 400.0, 241.0, 133.0
BG = np.array([214, 222, 232] if low else [16, 14, 20]) / 255.0

# splats: a checkered ground at y = 0 and a 2 x 2 x 2 m box standing on it
g = rng.uniform(-6, 6, (2500, 2)); ground = np.c_[g[:, 0], np.zeros(len(g)), g[:, 1]]
gcol = np.where(((np.floor(g[:, 0]) + np.floor(g[:, 1])) % 2)[:, None] == 0, [0.8, 0.75, 0.6], [0.2, 0.45, 0.25])
b = rng.uniform(-1, 1, (1500, 3)); ax = rng.integers(0, 3, len(b)); b[np.arange(len(b)), ax] = np.sign(b[np.arange(len(b)), ax])
box = b + [0, -1, 0]
bcol = np.array([[0.85, 0.2, 0.15], [0.15, 0.3, 0.85], [0.9, 0.85, 0.2]])[ax]
pos = np.r_[ground, box]; col = np.r_[gcol, bcol]
scale = np.full(len(pos), 0.12); opac = np.full(len(pos), 0.9)
dc = (col - 0.5) / C0
# view-dependent colour: 15 coefficients a channel, channel by channel
rest = rng.normal(0, 0.25, (len(pos), 3, 15)) if with_sh else np.zeros((len(pos), 3, 15))
if sh_up: rest[:, :, 0] -= 0.6  # -C1 y times -0.6: +0.29 seen straight down
S1 = 0.4886025119029199
S2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
S3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277, -0.5900435899266435]
def colours(eye):
    # 3DGS's eval_sh + 0.5, clamped at 0; d from the camera to the splat, COLMAP's world
    d = pos - eye; d /= np.linalg.norm(d, axis=1)[:, None]
    x, y, z = d[:, 0], d[:, 1], d[:, 2]; xx, yy, zz = x*x, y*y, z*z
    b = np.stack([-S1*y, S1*z, -S1*x, S2[0]*x*y, S2[1]*y*z, S2[2]*(2*zz-xx-yy), S2[3]*x*z, S2[4]*(xx-yy),
                  S3[0]*y*(3*xx-yy), S3[1]*x*y*z, S3[2]*y*(4*zz-xx-yy), S3[3]*z*(2*zz-3*xx-3*yy),
                  S3[4]*x*(4*zz-xx-yy), S3[5]*z*(xx-yy), S3[6]*x*(xx-3*yy)], axis=1)
    return np.maximum(0.5 + C0*dc + np.einsum('nk,nck->nc', b, rest), 0)

def write_ply(path, p):
    n = len(p)
    # f_rest_ in text order (0, 1, 10, 11, ...), as Brush writes them
    rest_names = sorted("f_rest_%d" % k for k in range(45)) if with_sh else []
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] + rest_names + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    for name in names:
        hdr += "property float %s\n" % name
    hdr += "end_header\n"
    rec = np.zeros((n, len(names)), np.float32)
    o = 6 + (45 if with_sh else 0)
    rec[:, 0:3] = p; rec[:, 3:6] = dc
    if with_sh:
        flat = rest.reshape(n, 45)
        for j, name in enumerate(rest_names): rec[:, 6 + j] = flat[:, int(name[7:])]
    rec[:, o] = math.log(0.9 / 0.1); rec[:, o+1:o+4] = math.log(0.12); rec[:, o+4] = 1
    with open(path, "wb") as f: f.write(hdr.encode()); f.write(rec.tobytes())
os.makedirs(out, exist_ok=True)
write_ply(os.path.join(out, "scene.ply"), pos)
write_ply(os.path.join(out, "scene_flipped.ply"), pos * [1, -1, 1])

def norm(a): return a / np.linalg.norm(a)
def quat(R):
    t = np.trace(R)
    if t > 0:
        s = 2 * math.sqrt(t + 1); return [0.25*s, (R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s]
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = 2*math.sqrt(1+R[0,0]-R[1,1]-R[2,2]); return [(R[2,1]-R[1,2])/s, 0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s]
    if i == 1:
        s = 2*math.sqrt(1+R[1,1]-R[0,0]-R[2,2]); return [(R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s]
    s = 2*math.sqrt(1+R[2,2]-R[0,0]-R[1,1]); return [(R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s]

def render(R, t):
    X = pos @ R.T + t
    col = colours(-R.T @ t)
    img = np.zeros((H, W, 3)); T = np.ones((H, W))
    for k in np.argsort(X[:, 2]):
        x, y, z = X[k]
        if z <= 0.2: continue
        J = np.array([[F/z, 0, -F*x/z**2], [0, F/z, -F*y/z**2]])
        cov = scale[k]**2 * J @ J.T + 0.3 * np.eye(2)
        u, v = F*x/z + CX, F*y/z + CY
        det = cov[0,0]*cov[1,1] - cov[0,1]**2
        con = np.array([[cov[1,1], -cov[0,1]], [-cov[0,1], cov[0,0]]]) / det
        mid = 0.5*(cov[0,0]+cov[1,1]); r = 3*math.sqrt(mid + math.sqrt(max(0.1, mid*mid-det)))
        if brush_rules: r = math.sqrt(2*math.log(255*opac[k])*max(cov[0,0], cov[1,1]))
        x0, x1 = max(0, int(math.ceil(u-r-0.5))), min(W-1, int(math.floor(u+r-0.5)))
        y0, y1 = max(0, int(math.ceil(v-r-0.5))), min(H-1, int(math.floor(v+r-0.5)))
        if x0 > x1 or y0 > y1: continue
        xs, ys = np.meshgrid(np.arange(x0, x1+1)+0.5-u, np.arange(y0, y1+1)+0.5-v)
        pw = -0.5*(con[0,0]*xs*xs + con[1,1]*ys*ys) - con[0,1]*xs*ys
        a = np.minimum(ALPHA_CAP, opac[k]*np.exp(pw)); a[(pw > 0) | (a < 1/255)] = 0
        Tw = T[y0:y1+1, x0:x1+1]
        img[y0:y1+1, x0:x1+1] += (Tw*a)[..., None] * col[k]
        T[y0:y1+1, x0:x1+1] = Tw*(1-a)
    img += T[..., None] * BG
    return np.clip(np.round(img*255), 0, 255).astype(np.uint8)

und = os.path.join(out, "undistorted"); sp = os.path.join(und, "sparse", "0"); os.makedirs(sp, exist_ok=True); os.makedirs(os.path.join(und, "images"), exist_ok=True)
open(os.path.join(sp, "cameras.txt"), "w").write("# Camera list\n1 PINHOLE %d %d %r %r %r %r\n" % (W, H, F, F, CX, CY))
pts = pos[::7]; tracks = [[] for _ in pts]
lines = []; true_lines = []
for k in range(16):
    a = k * 2*math.pi / 16
    c = np.array([11*math.cos(a), -1.2 if low else -6, 11*math.sin(a)])
    z = norm(np.array([0, -0.5, 0]) - c); x = norm(np.cross(z, [0, -1, 0])); y = np.cross(z, x)
    R = np.array([x, y, z]); t = -R @ c
    name = "frame_%02d.jpg" % k
    Image.fromarray(render(R, t)).save(os.path.join(und, "images", name), quality=97, subsampling=0)
    Rw = R
    if k == 9 and not clean:  # COLMAP posed this one badly: its written pose is turned 3 degrees
        th = math.radians(3); Rw = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]]) @ R
    cw = c
    if knocked and k % 8:  # 0.15 degrees and 3 cm at 11 m, about each axis: 1 px each
        w = knock.normal(0, 0.0026, 3); wx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        U, _, V = np.linalg.svd(np.eye(3) + wx); Rw = U @ V @ R; cw = c + knock.normal(0, 0.03, 3)
    tw = -Rw @ cw
    obs = []
    for i, p in enumerate(pts):
        X = R @ p + t
        if X[2] <= 0: continue
        u, v = F*X[0]/X[2] + CX, F*X[1]/X[2] + CY
        if 0 <= u < W and 0 <= v < H:
            obs.append("%.4f %.4f %d" % (u, v, i+1)); tracks[i].append("%d %d" % (k+1, len(obs)-1))
    q = [float(v) for v in quat(Rw)]; tw = [float(v) for v in tw]
    true_lines.append(" ".join(map(repr, [name] + [float(v) for v in np.r_[R.ravel(), t]])))
    lines.append("%d %r %r %r %r %r %r %r 1 %s" % (k+1, *q, *tw, name)); lines.append(" ".join(obs))
open(os.path.join(sp, "images.txt"), "w").write("# Image list\n" + "\n".join(lines) + "\n")
if knocked: open(os.path.join(out, "poses_true.txt"), "w").write("\n".join(true_lines) + "\n")
with open(os.path.join(sp, "points3D.txt"), "w") as f:
    for i, p in enumerate(pts):
        if tracks[i]: f.write("%d %r %r %r 200 200 200 0.0 %s\n" % (i+1, *map(float, p), " ".join(tracks[i])))
