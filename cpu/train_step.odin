package cpu

// A whole training step on the CPU: the reference stage 3c runs on the GPU
// (train/step.odin), every stage the GPU has, in the GPU's order:
//   project      project_train per splat, culls as there
//   compact      the visible splats in index order, each with its 16-bit
//                depth key (depth_key of the view depth in f32, as the GPU
//                computes it)
//   depth sort   radix_sort_pairs on the keys, stable: equal keys keep index
//                order, so the GPU's scan compaction and its sort give this
//                order exactly
//   blend        blend_forward and blend_backward on that order (their tile
//                lists are the binning)
//   back         project_train_backward of each visible splat
// The image and every parameter's gradient come out; nothing is updated.
//
// keys: per splat, the depth keys to sort by instead of train_depth_key's.
// The GPU's check passes the GPU's own: its f32 log puts a few splats in
// 1e-3 a key step off, and a key one step off moves a splat past the few
// whose keys it crosses, which changes the blend where they overlap. The
// keys are compared on their own; with the same keys, the order must be
// the same entry for entry.

Train_Step :: struct {
	blend:       []Blend_Splat, // per splat; zero if culled
	culls:       []Cull,
	keys:        []u32,         // per visible splat after the sort, far to near
	order:       []u32,         // splat indices, the same order
	image:       [][3]f64,
	pixels:      []Blend_Pixel,
	blend_grads: []Blend_Grad,  // per splat
	grads:       []Train_Grad,  // per splat; zero if culled
	refine:      []f64,         // 0062: per splat, Brush's refine weight of the step (blend_backward's)
	extent:      []f64,         // 0062: per splat, Brush's on-screen extent (brush_screen_extent); 0 if culled
	drawn:       []bool,        // per splat: a fragment of it was blended (blend_forward's; Brush's visible)
}

// The key the GPU's compaction writes: the view depth from f32 maths.
train_depth_key :: proc(s: Train_Splat, cam: Project_Camera) -> u32 {
	v := cam.view * [4]f32{f32(s.pos.x), f32(s.pos.y), f32(s.pos.z), 1}
	return depth_key(-v.z, cam.near, cam.far)
}

train_step :: proc(splats: []Train_Splat, cam: Project_Camera, background: [3]f64, alpha_max: f64, dL_dC: [][3]f64, keys: []u32 = nil, allocator := context.allocator, solid: f64 = 0) -> (st: Train_Step) {
	context.allocator = allocator
	n := len(splats)
	w, h := int(cam.screen.x), int(cam.screen.y)
	st.blend = make([]Blend_Splat, n)
	st.culls = make([]Cull, n)
	visible := 0
	for s, i in splats {
		st.blend[i], st.culls[i] = project_train(s, cam)
		if st.culls[i] == .Visible do visible += 1
	}
	st.keys = make([]u32, visible)
	st.order = make([]u32, visible)
	k := 0
	for s, i in splats {
		if st.culls[i] != .Visible do continue
		st.keys[k] = keys[i] if keys != nil else train_depth_key(s, cam)
		st.order[k] = u32(i)
		k += 1
	}
	tmp_k := make([]u32, visible, context.temp_allocator)
	tmp_v := make([]u32, visible, context.temp_allocator)
	radix_sort_pairs(st.keys, st.order, tmp_k, tmp_v, DEPTH_KEY_BITS)
	st.drawn = make([]bool, n)
	st.image, st.pixels = blend_forward(st.blend, st.order, w, h, background, alpha_max, drawn = st.drawn)
	st.blend_grads = make([]Blend_Grad, n)
	st.refine = make([]f64, n)
	blend_backward(st.blend, st.order, w, h, background, alpha_max, st.pixels, dL_dC, st.blend_grads, st.refine, solid)
	st.extent = make([]f64, n)
	for i in st.order do st.extent[i] = brush_screen_extent(st.blend[i], w, h)
	st.grads = make([]Train_Grad, n)
	for i in st.order do st.grads[i] = project_train_backward(splats[i], cam, st.blend_grads[i])
	return
}

train_step_destroy :: proc(st: ^Train_Step, allocator := context.allocator) {
	context.allocator = allocator
	delete(st.blend)
	delete(st.culls)
	delete(st.keys)
	delete(st.order)
	delete(st.image)
	delete(st.pixels)
	delete(st.blend_grads)
	delete(st.grads)
	delete(st.refine)
	delete(st.extent)
	delete(st.drawn)
	st^ = {}

}
