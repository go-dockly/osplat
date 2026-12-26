# Three balls & a film half round them, for tools/run.sh:
#   python3 tools/film.py make DIR     DIR/balls.ply, DIR/balls.json
#   python3 tools/film.py off VIDEO    how far the balls are from where a pinhole camera has them, pixels, the worst
# Needs ffmpeg. The film: one second at 10 frames, from yaw 0 to a half turn,
# 20 m from the blue ball, 40 degrees over the short side. The splats' y is down.
import json, math, subprocess, sys
import numpy as np

BALLS = {"red": (0, 2, 0), "green": (3, 0, 0), "blue": (0, 0, 0)} # y up
W, H = 320, 180

if sys.argv[1] == "make":
    props = "x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    rows = []
    for i, (x, y, z) in enumerate(BALLS.values()):
        dc = [(1 - 0.5) / 0.2820948 if k == i else -0.5 / 0.2820948 for k in range(3)]
        rows.append([x, -y, -z, *dc, 6] + [math.log(0.2)] * 3 + [1, 0, 0, 0])
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(rows) + "".join("property float %s\n" % p for p in props) + "end_header\n"
    open(sys.argv[2] + "/balls.ply", "wb").write(head.encode() + np.array(rows, "<f4").tobytes())
    view = lambda t, yaw: {"time": t, "target": [0, 0, 0], "yaw": yaw, "pitch": 0, "dist": 20}
    json.dump({"version": 1, "fov": 40, "soft": False, "shape": "wide", "lines": 1080, "fps": 30, "views": [view(0, 0), view(1, math.pi)]}, open(sys.argv[2] + "/balls.json", "w"))
else:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[2], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    film = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).astype(float)
    assert len(film) == 10, len(film)
    f = H / 2 / math.tan(math.radians(20))
    worst = 0
    for n, frame in enumerate(film):
        a = math.pi * n / 10
        for i, (x, y, z) in enumerate(BALLS.values()):
            if n == 5 and i == 2: continue # the green ball hides the blue one
            deep = 20 - x * math.sin(a) - z * math.cos(a)
            want = W / 2 + f * (x * math.cos(a) - z * math.sin(a)) / deep, H / 2 - f * y / deep
            only = np.clip(frame[..., i] - frame[..., [k for k in range(3) if k != i]].max(-1) - 40, 0, None)
            if only.sum() == 0: worst = math.inf; continue
            py, px = np.mgrid[0:H, 0:W] + 0.5
            worst = max(worst, math.hypot((only * px).sum() / only.sum() - want[0], (only * py).sum() / only.sum() - want[1]))
    print("%.2f" % worst)
