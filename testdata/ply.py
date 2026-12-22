# Fixtures and measures on float .ply files, for testdata/run.sh:
#   python3 testdata/ply.py dirty SCENE.ply OUT.ply   30% of the splats gone, 1,000 floaters in the air
#   python3 testdata/ply.py wild SCENE.ply OUT.ply    some base colours far outside [0, 1]
#   python3 testdata/ply.py floaters A.ply            how much is left in the scene's empty air
#   python3 testdata/ply.py diff A.ply B.ply          the worst difference over every property
# SCENE.ply is photo_scene.py's: a ground at y = 0 and a 2 m box on it, y down.
import sys
import numpy as np

def read(path):
    b = open(path, "rb").read()
    e = b.index(b"end_header\n") + 11
    lines = b[:e].decode().split("\n")
    n = int([l for l in lines if l.startswith("element vertex")][0].split()[2])
    props = [l.split()[2] for l in lines if l.startswith("property")]
    return props, np.frombuffer(b, "<f4", offset=e).reshape(n, len(props)).copy()

def write(path, props, a):
    h = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(a) + "".join("property float %s\n" % p for p in props) + "end_header\n"
    with open(path, "wb") as f: f.write(h.encode()); f.write(a.astype("<f4").tobytes())

what = sys.argv[1]
props, a = read(sys.argv[2])
c = props.index
if what == "dirty":
    r = np.random.default_rng(5)
    a = a[r.random(len(a)) > 0.3]
    n = 1000
    f = a[r.integers(0, len(a), n)].copy()
    ang, rad = r.uniform(0, 2 * np.pi, n), r.uniform(0, 9, n)
    f[:, c("x")], f[:, c("z")], f[:, c("y")] = rad * np.cos(ang), rad * np.sin(ang), r.uniform(-5.5, -2.6, n)
    for k in range(3):
        f[:, c("f_dc_%d" % k)] = r.uniform(-1.5, 1.5, n)
        f[:, c("scale_%d" % k)] = np.log(r.uniform(0.1, 0.4, n))
    o = r.uniform(0.08, 0.5, n)
    f[:, c("opacity")] = np.log(o / (1 - o))
    a = np.r_[a, f]
    write(sys.argv[3], props, a[r.permutation(len(a))])
elif what == "wild":
    a[::5, c("f_dc_0")] = 2.5
    a[1::5, c("f_dc_1")] = -2.5
    write(sys.argv[3], props, a)
elif what == "floaters":
    x, y, z = a[:, c("x")], a[:, c("y")], a[:, c("z")]
    air = (y < -2.35) | ((y < -0.5) & (np.maximum(abs(x), abs(z)) > 1.5))
    s = np.sort(np.exp(a[:, [c("scale_%d" % k) for k in range(3)]]), axis=1)
    print("%.3f" % (s[:, 1] * s[:, 2] / (1 + np.exp(-a[:, c("opacity")])))[air].sum()) # opacity times area, m2
elif what == "diff":
    pb, b = read(sys.argv[3])
    print("%.2e" % abs(a - b[:, [pb.index(p) for p in props]]).max() if len(a) == len(b) and set(pb) == set(props) else "inf")
