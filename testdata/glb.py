# Whether OUT.glb (cpu/tri_mesh.odin) is a sound glTF: python3 testdata/glb.py OUT.glb
# The container's lengths, the views inside the buffer, every index on a vertex,
# the bounds the ones written. Prints the counts; fails with what is wrong.
# With "above": instead the area of what stands over photo_scene.py's box (2 m
# high, y up; 0.3 m allowed), which is only ever sky: python3 testdata/glb.py OUT.glb above
import json, struct, sys
import numpy as np
b = open(sys.argv[1], "rb").read()
magic, version, length = struct.unpack("<III", b[:12])
assert magic == 0x46546C67 and version == 2 and length == len(b), "header"
n, kind = struct.unpack("<II", b[12:20])
assert kind == 0x4E4F534A and n % 4 == 0, "JSON chunk"
j = json.loads(b[20:20 + n])
m, kind = struct.unpack("<II", b[20 + n:28 + n])
assert kind == 0x004E4942 and m == j["buffers"][0]["byteLength"] and 28 + n + m == len(b), "binary chunk"
data = b[28 + n:]
def read(k, dtype, width):
    a = j["accessors"][k]
    v = j["bufferViews"][a["bufferView"]]
    assert v["byteOffset"] + v["byteLength"] <= m and v["byteLength"] == a["count"] * width * np.dtype(dtype).itemsize, "view %d" % k
    return np.frombuffer(data, dtype, a["count"] * width, v["byteOffset"]).reshape(-1, width), a
pos, a = read(0, "<f4", 3)
col, _ = read(1, "<u2", 4)
idx, _ = read(2, "<u4", 1)
assert np.isfinite(pos).all() and np.allclose(pos.min(0), a["min"]) and np.allclose(pos.max(0), a["max"]), "positions or their bounds"
assert len(col) == len(pos) and (col[:, 3] == 65535).all(), "colours"
assert len(idx) % 3 == 0 and idx.max() < len(pos) and len(np.unique(idx)) == len(pos), "indices"
if sys.argv[2:] == ["above"]:
    t = pos[idx.reshape(-1, 3)]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    print("%.3f" % area[t[:, :, 1].mean(1) > 2.3].sum())
    sys.exit(0)
print("glb: %d triangles, %d vertices" % (len(idx) // 3, len(pos)))
