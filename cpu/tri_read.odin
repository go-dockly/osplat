package cpu

// OUT.glb of --recipe triangles (tri_export) read back, to look at. Not a glTF
// reader: one mesh, its corners' places as f32 and their colours as 16 bits of
// light, is all it knows, & anything else it says no to.

import "core:encoding/json"
import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"

// A corner as the GPU draws it: its colour as the photos have it, sRGB.
Mesh_Vertex :: struct {
	pos:    [3]f32,
	colour: [4]u8,
}
#assert(size_of(Mesh_Vertex) == 16)

Mesh_File :: struct {
	verts: []Mesh_Vertex,
	index: [][3]u32,
}

mesh_file_destroy :: proc(m: ^Mesh_File) {
	delete(m.verts)
	delete(m.index)
	m^ = {}
}

mesh_file_read :: proc(path: string) -> (m: Mesh_File, err: string) {
	data, rerr := os.read_entire_file(path, context.allocator)
	if rerr != nil do return {}, fmt.tprint(rerr)
	defer delete(data)
	return mesh_from_glb(data)
}

@(private = "file")
Glb :: struct {
	meshes:      []struct {
		primitives: []struct {
			attributes: struct {
				POSITION: int,
				COLOR_0:  Maybe(int),
			},
			indices:    Maybe(int),
		},
	},
	accessors:   []struct {
		bufferView:    int,
		byteOffset:    int,
		componentType: int,
		count:         int,
		type:          string,
	},
	bufferViews: []struct {
		byteOffset: int,
		byteLength: int,
		byteStride: int,
	},
}

mesh_from_glb :: proc(data: []u8) -> (m: Mesh_File, err: string) {
	NOT_OURS :: "not a mesh that --recipe triangles wrote"
	u32_at :: proc(d: []u8, at: int) -> u32 {return u32(d[at]) | u32(d[at + 1]) << 8 | u32(d[at + 2]) << 16 | u32(d[at + 3]) << 24}
	if len(data) < 28 || u32_at(data, 0) != 0x46546C67 do return {}, "not a .glb"
	n := int(u32_at(data, 12))
	if u32_at(data, 16) != 0x4E4F534A || 28 + n > len(data) do return {}, "damaged: its first part is not whole"
	doc: Glb
	if json.unmarshal(data[20:][:n], &doc, allocator = context.temp_allocator) != nil do return {}, NOT_OURS
	bin := data[28 + n:]
	if len(bin) < int(u32_at(data, 20 + n)) do return {}, "damaged: it ends early"
	if len(doc.meshes) != 1 || len(doc.meshes[0].primitives) != 1 do return {}, NOT_OURS
	prim := doc.meshes[0].primitives[0]
	colour, has_colour := prim.attributes.COLOR_0.?
	index, has_index := prim.indices.?
	if !has_colour || !has_index do return {}, NOT_OURS

	// an accessor's numbers, tightly packed as we write them
	rows :: proc(doc: Glb, bin: []u8, k, component: int, type: string, $E: typeid) -> (r: []E, ok: bool) {
		if k < 0 || k >= len(doc.accessors) do return
		a := doc.accessors[k]
		if a.componentType != component || a.type != type || a.bufferView < 0 || a.bufferView >= len(doc.bufferViews) || a.count < 0 do return
		v := doc.bufferViews[a.bufferView]
		at, bytes := v.byteOffset + a.byteOffset, a.count * size_of(E)
		if v.byteStride != 0 || at < 0 || a.byteOffset + bytes > v.byteLength || at + bytes > len(bin) || at % align_of(E) != 0 do return
		return slice.reinterpret([]E, bin[at:][:bytes]), true
	}
	pos, pos_ok := rows(doc, bin, prim.attributes.POSITION, 5126, "VEC3", [3]f32)
	col, col_ok := rows(doc, bin, colour, 5123, "VEC4", [4]u16)
	idx, idx_ok := rows(doc, bin, index, 5125, "SCALAR", u32)
	if !pos_ok || !col_ok || !idx_ok || len(col) != len(pos) || len(idx) % 3 != 0 do return {}, NOT_OURS
	for i in idx do if int(i) >= len(pos) do return {}, "damaged: a triangle without its corners"

	srgb := make([]u8, 1 << 16)
	defer delete(srgb)
	for &s, i in srgb do s = u8(linear_to_srgb(f32(i) / 65535) * 255 + 0.5)
	m.verts = make([]Mesh_Vertex, len(pos))
	for &v, i in m.verts do v = {pos[i], {srgb[col[i][0]], srgb[col[i][1]], srgb[col[i][2]], 255}}
	m.index = make([][3]u32, len(idx) / 3)
	copy(slice.reinterpret([]u32, m.index), idx)
	return m, ""
}

@(private)
linear_to_srgb :: proc(c: f32) -> f32 {
	return c * 12.92 if c <= 0.0031308 else 1.055 * math.pow(c, 1 / f32(2.4)) - 0.055
}

// Where it is, as robust_bounds & height_quantile say of splats: of its corners.
mesh_file_bounds :: proc(m: Mesh_File) -> (center: Vec3, extent, low, high: f32) {
	at := make([]Packed_Splat, len(m.verts))
	defer delete(at)
	for &s, i in at do s.pos = m.verts[i].pos
	center, extent = robust_bounds(at, 0.02, 0.98)
	return center, extent, height_quantile(at, 0.05), height_quantile(at, 0.95)
}

// To go on with: all solid, & without Adam's moments.
tri_from_file :: proc(m: Mesh_File) -> (mesh: Tri_Mesh) {
	LOGIT :: 12 // over TRI_FLOOR_END
	mesh.verts = make([dynamic]Tri_Vertex_32, len(m.verts))
	mesh.m = make([dynamic]Tri_Vertex_32, len(m.verts))
	mesh.v = make([dynamic]Tri_Vertex_32, len(m.verts))
	for v, i in m.verts do mesh.verts[i] = {pos = v.pos, logit = LOGIT, colour = {f32(v.colour.r), f32(v.colour.g), f32(v.colour.b)} / 255}
	append(&mesh.index, ..m.index)
	tri_reach(&mesh)
	return
}
