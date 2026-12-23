package train

// The camera's gradient on the GPU (--photo-poses; cpu/pose.odin has the
// maths and cpu.pose_gradient the reference): after the projection's
// backward, six sums over the splats' gradients, 256 splats to a workgroup
// first, then one f32 atomicAdd a workgroup. The CPU reads them and steps the
// photo's correction before the photo is drawn again.

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"

import "vendor:wgpu"

import "../cpu"
import "../../owgpu/gpu"

POSE_WGSL :: `
struct Train_Splat {
	pos: vec3<f32>,
	opacity_logit: f32,
	log_scale: vec3<f32>,
	_a: f32,
	rot: vec4<f32>,
	colour: vec3<f32>,
	_b: f32,
}
struct Camera {
	view: mat4x4<f32>,
	proj: mat4x4<f32>,
	screen: vec2<f32>,
	ortho: u32,
	margin: f32,
	n: u32,
	near: f32,
	far: f32,
	_c: u32,
}

@group(0) @binding(0) var<uniform> C: Camera;
@group(0) @binding(1) var<storage, read> params: array<Train_Splat>;
@group(0) @binding(2) var<storage, read> grads: array<Train_Splat>;
@group(0) @binding(3) var<storage, read> culls: array<u32>;
@group(0) @binding(4) var<storage, read_write> sums: array<atomic<f32>, 6>;

var<workgroup> turns: array<vec3<f32>, 256>;
var<workgroup> shifts: array<vec3<f32>, 256>;

@compute @workgroup_size(256)
fn pose(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
	let i = gid.x + gid.y * nwg.x * 256u;
	var turn = vec3<f32>(0.0);
	var shift = vec3<f32>(0.0);
	if (i < C.n && culls[i] == 0u) {
		let eye = -(transpose(C.view) * vec4<f32>(C.view[3].xyz, 0.0)).xyz;
		let p = params[i];
		let d = grads[i];
		shift = -d.pos;
		turn = -(cross(p.pos - eye, d.pos) + 0.5 * (p.rot.w * d.rot.xyz + cross(p.rot.xyz, d.rot.xyz) - d.rot.w * p.rot.xyz));
	}
	turns[li] = turn;
	shifts[li] = shift;
	workgroupBarrier();
	if (li == 0u) {
		var t = vec3<f32>(0.0);
		var s = vec3<f32>(0.0);
		for (var k = 0u; k < 256u; k++) {
			t += turns[k];
			s += shifts[k];
		}
		atomicAdd(&sums[0], t.x);
		atomicAdd(&sums[1], t.y);
		atomicAdd(&sums[2], t.z);
		atomicAdd(&sums[3], s.x);
		atomicAdd(&sums[4], s.y);
		atomicAdd(&sums[5], s.z);
	}
}
`

Pose_Sum :: struct {
	n:        u32,
	sums:     wgpu.Buffer, // dL/dturn, dL/dshift: cpu.pose_gradient's
	readback: wgpu.Buffer,
	module:   wgpu.ShaderModule,
	bgl:      wgpu.BindGroupLayout,
	pl:       wgpu.PipelineLayout,
	pose:     wgpu.ComputePipeline,
	group:    wgpu.BindGroup,
}

pose_sum_init :: proc(g: ^gpu.Device, tp: ^Project) -> (s: Pose_Sum, ok: bool) {
	s.n = tp.n
	nn := u64(tp.n)
	s.sums = wgpu.DeviceCreateBuffer(g.device, &{label = "pose sums", usage = {.Storage, .CopySrc, .CopyDst}, size = 24})
	s.readback = wgpu.DeviceCreateBuffer(g.device, &{label = "pose readback", usage = {.MapRead, .CopyDst}, size = 24})
	s.module = wgpu.DeviceCreateShaderModule(g.device, &{label = "train_pose.wgsl", nextInChain = &wgpu.ShaderSourceWGSL{sType = .ShaderSourceWGSL, code = POSE_WGSL}})
	buf :: proc(binding: u32, kind: wgpu.BufferBindingType) -> wgpu.BindGroupLayoutEntry {
		return {binding = binding, visibility = {.Compute}, buffer = {type = kind}}
	}
	entries := [5]wgpu.BindGroupLayoutEntry{buf(0, .Uniform), buf(1, .ReadOnlyStorage), buf(2, .ReadOnlyStorage), buf(3, .ReadOnlyStorage), buf(4, .Storage)}
	s.bgl = wgpu.DeviceCreateBindGroupLayout(g.device, &{label = "pose", entryCount = len(entries), entries = &entries[0]})
	s.pl = wgpu.DeviceCreatePipelineLayout(g.device, &{label = "pose", bindGroupLayoutCount = 1, bindGroupLayouts = &s.bgl})
	s.pose = wgpu.DeviceCreateComputePipeline(g.device, &{label = "pose", layout = s.pl, compute = {module = s.module, entryPoint = "pose"}})
	if s.pose == nil {
		fmt.eprintln("pose: no pipeline (the error is printed above)")
		return s, false
	}
	e := [5]wgpu.BindGroupEntry{
		{binding = 0, buffer = tp.camera, size = size_of(Camera)},
		{binding = 1, buffer = tp.params, size = nn * 64},
		{binding = 2, buffer = tp.grads, size = nn * 64},
		{binding = 3, buffer = tp.culls, size = nn * 4},
		{binding = 4, buffer = s.sums, size = 24},
	}
	s.group = wgpu.DeviceCreateBindGroup(g.device, &{label = "pose", layout = s.bgl, entryCount = len(e), entries = &e[0]})
	return s, true
}

// After the projection's backward and before Adam moves the splats.
pose_sum_encode :: proc(s: ^Pose_Sum, enc: wgpu.CommandEncoder) {
	wgpu.CommandEncoderClearBuffer(enc, s.sums, 0, 24)
	pass := wgpu.CommandEncoderBeginComputePass(enc, &{label = "pose"})
	wgpu.ComputePassEncoderSetBindGroup(pass, 0, s.group)
	wgpu.ComputePassEncoderSetPipeline(pass, s.pose)
	x, y := gpu.dispatch_2d(s.n, 256)
	wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
	wgpu.ComputePassEncoderEnd(pass)
	wgpu.ComputePassEncoderRelease(pass)
	wgpu.CommandEncoderCopyBufferToBuffer(enc, s.sums, 0, s.readback, 0, 24)
}

// The step's sums, once it was submitted.
pose_sum_read :: proc(g: ^gpu.Device, s: ^Pose_Sum) -> (out: [6]f64, ok: bool) {
	if !gpu.map_wait(g, s.readback, 24) do return
	for v, k in wgpu.BufferGetConstMappedRangeSlice(s.readback, 0, 6, f32) do out[k] = f64(v)
	wgpu.BufferUnmap(s.readback)
	return out, true
}

pose_sum_destroy :: proc(s: ^Pose_Sum) {
	if s.group != nil do wgpu.BindGroupRelease(s.group)
	if s.pose != nil do wgpu.ComputePipelineRelease(s.pose)
	if s.pl != nil do wgpu.PipelineLayoutRelease(s.pl)
	if s.bgl != nil do wgpu.BindGroupLayoutRelease(s.bgl)
	if s.module != nil do wgpu.ShaderModuleRelease(s.module)
	gpu.release_buffer(s.sums)
	gpu.release_buffer(s.readback)
	s^ = {}
}

// Every photo's correction, none yet. otherwise: metres, for a photo that
// shows none of COLMAP's points.
photo_poses_init :: proc(ps: ^Photo_Set, otherwise: f64) {
	points := make(map[int][3]f64, len(ps.model.points))
	defer delete(points)
	for p in ps.model.points do points[p.id] = cpu.colmap_point_rub(p.xyz)
	ps.poses = make([]cpu.Pose, len(ps.model.images))
	for im, i in ps.model.images do ps.poses[i] = cpu.pose_none(cpu.pose_distance(ps.model, im, points, otherwise))
}

// After a pass over the training photos (cpu.pose_take_out_common).
photo_poses_settle :: proc(ps: ^Photo_Set, used: []int) {
	views := make([]matrix[4, 4]f64, len(ps.model.images))
	defer delete(views)
	for im, i in ps.model.images do views[i] = cpu.colmap_view_f64(im)
	cpu.pose_take_out_common(ps.poses, views, used)
}

// Photo i's view, corrected.
photo_view :: proc(ps: ^Photo_Set, i: int) -> matrix[4, 4]f64 {
	v := cpu.colmap_view_f64(ps.model.images[i])
	return cpu.pose_view(ps.poses[i], v) if ps.poses != nil else v
}

// The corrected cameras as COLMAP's images.txt, without the points each saw:
// OUT_images.txt, to put in the model's place or compare with it.
photo_poses_write :: proc(ps: ^Photo_Set, path: string) -> bool {
	b := strings.builder_make()
	defer strings.builder_destroy(&b)
	fmt.sbprintln(&b, "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME: corrected by osplat --photo-poses")
	for i in ps.order {
		im := ps.model.images[i]
		q, t := cpu.colmap_pose(photo_view(ps, i))
		fmt.sbprintf(&b, "%d %.12f %.12f %.12f %.12f %.9f %.9f %.9f %d %s\n\n", im.id, q[0], q[1], q[2], q[3], t.x, t.y, t.z, im.camera_id, im.name)
	}
	if err := os.write_entire_file(path, b.buf[:]); err != nil {
		fmt.eprintfln("train: %s: %v", path, err)
		return false
	}
	fmt.printfln("train: the corrected cameras are in %s", path)
	return true
}

// How far the cameras have moved from COLMAP's, as a line.
photo_poses_line :: proc(ps: ^Photo_Set, used: []int) {
	turn := make([]f64, len(used))
	shift := make([]f64, len(used))
	pixels := make([]f64, len(used))
	defer delete(turn)
	defer delete(shift)
	defer delete(pixels)
	length :: proc(v: [3]f64) -> f64 {return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)}
	for i, k in used {
		p := ps.poses[i]
		c := cpu.colmap_camera(ps.model, ps.model.images[i].camera_id)
		w := cpu.turn_vector(p.turn)
		turn[k] = math.to_degrees(length(w))
		shift[k] = 1000 * length(p.shift) * p.distance
		// at the picture's middle: a shift to the right & a turn to the right move it the same way
		pixels[k] = c.fx * f64(ps.w) / f64(c.width) * math.sqrt(math.pow(p.shift.x - w.y, 2) + math.pow(p.shift.y + w.x, 2))
	}
	for v in ([][]f64{turn, shift, pixels}) do slice.sort(v)
	q :: proc(v: []f64, p: f64) -> f64 {return v[min(len(v) - 1, int(p * f64(len(v))))] if len(v) > 0 else 0}
	fmt.printfln(
		"train: cameras moved from COLMAP's (median, 90%%, most): turned %.3f %.3f %.3f degrees, shifted %.1f %.1f %.1f mm; together %.2f %.2f %.2f px at the picture's middle",
		q(turn, 0.5), q(turn, 0.9), q(turn, 1), q(shift, 0.5), q(shift, 0.9), q(shift, 1), q(pixels, 0.5), q(pixels, 0.9), q(pixels, 1),
	)
}
