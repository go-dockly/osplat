# python3 testdata/pose_error.py SCENE IMAGES.txt: how far the training photos' cameras in a COLMAP
# images.txt are from the true ones of a "knocked" photo_scene.py, in pixels of the 480 px photos: the
# scene's points where each camera sees them and where it should.
import ast, os, sys
import numpy as np
F, CX, CY, W, H = 400.0, 241.0, 133.0, 480, 270
scene, images = sys.argv[1:3]
true = {}
for l in open(os.path.join(scene, "poses_true.txt")):
    p = l.split(); v = np.array(list(map(float, p[1:]))); true[ast.literal_eval(p[0])] = (v[:9].reshape(3, 3), v[9:])
pts = np.array([list(map(float, l.split()[1:4])) for l in open(os.path.join(scene, "undistorted/sparse/0/points3D.txt")) if l[0] != "#"])
def see(R, t):
    X = pts @ R.T + t; return np.c_[F * X[:, 0] / X[:, 2] + CX, F * X[:, 1] / X[:, 2] + CY]
off = []
for l in open(images):
    p = l.split()
    if len(p) != 10 or p[9] not in true or int(p[9][6:8]) % 8 == 0: continue
    q = np.array(list(map(float, p[1:5]))); w, x, y, z = q / np.linalg.norm(q)
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    a = see(*true[p[9]]); b = see(R, np.array(list(map(float, p[5:8]))))
    k = (a >= 0).all(1) & (a[:, 0] < W) & (a[:, 1] < H); off.append(((a - b)[k] ** 2).sum(1).mean())
print("%.3f" % np.sqrt(np.mean(off)))
