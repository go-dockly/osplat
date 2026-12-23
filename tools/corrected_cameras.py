# python3 tools/corrected_cameras.py SCENE_images.txt MODEL/sparse/0/images.txt
# Puts the cameras that --photo-poses corrected into a copy of COLMAP's model.
# A corrected photo's list of seen points goes: it is COLMAP's evidence for the
# old camera, and osplat would leave out photos that moved far from it. A photo
# that was not corrected (left out as badly posed) keeps its list, so that it is
# left out again.
import sys

new = {}
for l in open(sys.argv[1]):
    f = l.split()
    if len(f) == 10 and l[0] != "#":
        new[f[9]] = l
old = [l for l in open(sys.argv[2]) if l[0] != "#"]
moved = same = missing = 0
for i in range(0, len(old), 2):
    f = old[i].split()
    n = new.get(f[9])
    if n is None:
        missing += 1
        continue
    a, b = [float(x) for x in f[1:8]], [float(x) for x in n.split()[1:8]]
    if a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0:  # q and -q turn alike
        b[:4] = [-x for x in b[:4]]
    if max(abs(x - y) for x, y in zip(a, b)) < 1e-7:
        same += 1
        continue
    old[i], old[i + 1] = n, "\n"
    moved += 1
open(sys.argv[2], "w").writelines(old)
print(f"{moved} of {len(old) // 2} cameras corrected, {same} as they were, {missing} not in {sys.argv[1]}")
