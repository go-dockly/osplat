package cpu

// A small network that knows what sky looks like: U²-Net's smallest (u2netp),
// trained on sky by xiongzhu666 (assets/skynet, MIT:
// github.com/xiongzhu666/Sky-Segmentation-and-Post-processing), run here on
// the CPU (about 2 s a photo on one core). It is built into the program: nothing to install, and no photo
// leaves the machine.
//
// Its files are ncnn's: a text graph of 331 layers, seven kinds in all, and
// the weights in 16 bits. Only what this graph uses is read; anything else is
// refused. Against ncnn itself, on six photos: 0.0005 apart on average, 0.04 at
// the worst pixel, and at most 1 pixel in 2,000 on the other side of a half.

import "base:intrinsics"
import "core:math"
import "core:simd"
import "core:strconv"
import "core:strings"

SKY_NET_SIZE :: 384 // it sees every photo as a square of this many pixels
SKY_NET_OUT :: "1959" // the blob with the answer; the six after it are its drafts

@(private = "file")
Net_Op :: enum u8 {
	Conv, // 1 x 1 or 3 x 3, the size kept
	Pool, // the largest of 2 x 2
	Resize,
	Concat,
	Add,
}

@(private = "file")
Net_Layer :: struct {
	op:              Net_Op,
	inputs:          [6]int,
	n_inputs:        int,
	out:             int,
	channels, side:  int, // of the result: Conv; Resize
	kernel, spacing: int,
	relu, sigmoid:   bool,
	weights, bias:   []f32,
}

Sky_Net :: struct {
	layers: []Net_Layer,
	blobs:  int,
	uses:   []int, // how many layers read each blob
	input:  int,
	answer: int,
}

@(private = "file")
GRAPH := #load("../assets/skynet/sky.param", string)
@(private = "file")
WEIGHTS := #load("../assets/skynet/sky.weights")

sky_net_init :: proc(allocator := context.allocator) -> (net: Sky_Net, ok: bool) {
	names := make(map[string]int, context.temp_allocator)
	layers := make([dynamic]Net_Layer, allocator)
	at := 0
	lines := strings.split_lines(GRAPH, context.temp_allocator)
	if len(lines) < 3 || lines[0] != "7767517" do return
	graph: for line in lines[2:] {
		f := strings.fields(line, context.temp_allocator)
		if len(f) < 4 do continue
		kind := f[0]
		n_in := strconv.parse_int(f[2]) or_return
		n_out := strconv.parse_int(f[3]) or_return
		ins, outs := f[4:][:n_in], f[4 + n_in:][:n_out]
		p: [12]int
		for s in f[4 + n_in + n_out:] {
			eq := strings.index_byte(s, '=')
			k := strconv.parse_int(s[:eq]) or_return
			if k < 0 || k >= len(p) do return
			p[k] = strconv.parse_int(s[eq + 1:]) or_return
		}
		if kind == "Input" {
			net.input = net.blobs
			names[outs[0]] = net.blobs
			net.blobs += 1
			continue
		}
		if kind == "Split" { // the same blob under other names
			for o in outs do names[o] = names[ins[0]]
			continue
		}
		if n_in > 6 || n_out != 1 do return
		l := Net_Layer{n_inputs = n_in, out = net.blobs}
		for name, k in ins do l.inputs[k] = names[name] or_return
		names[outs[0]] = net.blobs
		net.blobs += 1
		switch kind {
		case "Convolution":
			l.op, l.channels, l.kernel, l.spacing = .Conv, p[0], p[1], max(p[2], 1)
			if l.kernel != 1 && l.kernel != 3 || p[4] != l.spacing * (l.kernel / 2) || p[3] > 1 || p[9] != 0 && p[9] != 1 && p[9] != 4 do return
			l.relu, l.sigmoid = p[9] == 1, p[9] == 4
			// a tag, the weights as halves, padded to whole words; the bias as floats
			tag := (^u32le)(&WEIGHTS[at])^
			if tag != 0x01306B47 do return
			at += 4
			l.weights = make([]f32, p[6], allocator)
			for &v, k in l.weights do v = f32(transmute(f16)u16((^u16le)(&WEIGHTS[at + 2 * k])^))
			at += (2 * p[6] + 3) &~ 3
			l.bias = make([]f32, l.channels, allocator)
			for &v, k in l.bias do v = transmute(f32)u32(intrinsics.unaligned_load((^u32le)(&WEIGHTS[at + 4 * k])))
			at += 4 * l.channels
		case "Pooling":
			if p[0] != 0 || p[1] != 2 || p[2] != 2 do return
			l.op = .Pool
		case "Interp":
			if p[0] != 2 || p[3] != p[4] || p[6] != 0 do return
			l.op, l.side = .Resize, p[3]
		case "Concat":
			l.op = .Concat
		case "BinaryOp":
			if p[0] != 0 || n_in != 2 do return
			l.op = .Add
		case: return
		}
		append(&layers, l)
		if outs[0] == SKY_NET_OUT {
			net.answer = l.out
			break graph
		}
	}
	net.layers = layers[:]
	net.uses = make([]int, net.blobs, allocator)
	for l in net.layers do for k in 0 ..< l.n_inputs do net.uses[l.inputs[k]] += 1
	return net, net.answer > 0
}

sky_net_destroy :: proc(net: ^Sky_Net) {
	for l in net.layers {
		delete(l.weights)
		delete(l.bias)
	}
	delete(net.layers)
	delete(net.uses)
	net^ = {}
}

@(private = "file")
Net_Blob :: struct {
	c, side: int,
	v:       []f32, // channel by channel, rows from the top
}

// How sure it is that each pixel is sky, 0 to 1, at w x h.
sky_net_run :: proc(net: Sky_Net, rgb: []u8, w, h: int, allocator := context.allocator) -> []f32 {
	N :: SKY_NET_SIZE
	blobs := make([]Net_Blob, net.blobs)
	left := make([]int, net.blobs)
	defer delete(blobs)
	defer delete(left)
	copy(left, net.uses)
	defer for b in blobs do delete(b.v)

	in_ := Net_Blob{3, N, make([]f32, 3 * N * N)}
	mean, dev := [3]f32{0.485, 0.456, 0.406}, [3]f32{0.229, 0.224, 0.225}
	for y in 0 ..< N {
		y0, y1, ty := between(y, N, h)
		for x in 0 ..< N {
			x0, x1, tx := between(x, N, w)
			for c in 0 ..< 3 {
				a := math.lerp(f32(rgb[3 * (y0 * w + x0) + c]), f32(rgb[3 * (y0 * w + x1) + c]), tx)
				b := math.lerp(f32(rgb[3 * (y1 * w + x0) + c]), f32(rgb[3 * (y1 * w + x1) + c]), tx)
				in_.v[(c * N + y) * N + x] = (math.lerp(a, b, ty) / 255 - mean[c]) / dev[c]
			}
		}
	}
	blobs[net.input] = in_

	for l in net.layers {
		a := blobs[l.inputs[0]]
		out: Net_Blob
		switch l.op {
		case .Conv:
			out = net_conv(a, l)
		case .Pool:
			out = {a.c, a.side / 2, make([]f32, a.c * (a.side / 2) * (a.side / 2))}
			for c in 0 ..< a.c do for y in 0 ..< out.side {
				r := a.v[(c * a.side + 2 * y) * a.side:][:2 * a.side]
				o := out.v[(c * out.side + y) * out.side:][:out.side]
				for &v, x in o do v = max(r[2 * x], r[2 * x + 1], r[a.side + 2 * x], r[a.side + 2 * x + 1])
			}
		case .Resize:
			out = {a.c, l.side, make([]f32, a.c * l.side * l.side)}
			for y in 0 ..< l.side {
				y0, y1, ty := between(y, l.side, a.side)
				for c in 0 ..< a.c {
					u, d := a.v[(c * a.side + y0) * a.side:][:a.side], a.v[(c * a.side + y1) * a.side:][:a.side]
					o := out.v[(c * l.side + y) * l.side:][:l.side]
					for &v, x in o {
						x0, x1, tx := between(x, l.side, a.side)
						v = math.lerp(math.lerp(u[x0], u[x1], tx), math.lerp(d[x0], d[x1], tx), ty)
					}
				}
			}
		case .Concat:
			out.side = a.side
			for k in 0 ..< l.n_inputs do out.c += blobs[l.inputs[k]].c
			out.v = make([]f32, out.c * out.side * out.side)
			n := 0
			for k in 0 ..< l.n_inputs do n += copy(out.v[n:], blobs[l.inputs[k]].v)
		case .Add:
			out = {a.c, a.side, make([]f32, len(a.v))}
			b := blobs[l.inputs[1]]
			for &v, k in out.v do v = a.v[k] + b.v[k]
		}
		blobs[l.out] = out
		// what nothing further reads goes, or all of them would be kept
		for k in 0 ..< l.n_inputs {
			i := l.inputs[k]
			left[i] -= 1
			if left[i] == 0 {
				delete(blobs[i].v)
				blobs[i].v = nil
			}
		}
	}

	p := blobs[net.answer].v
	out := make([]f32, w * h, allocator)
	for y in 0 ..< h {
		y0, y1, ty := between(y, h, N)
		for x in 0 ..< w {
			x0, x1, tx := between(x, w, N)
			out[y * w + x] = math.lerp(math.lerp(p[y0 * N + x0], p[y0 * N + x1], tx), math.lerp(p[y1 * N + x0], p[y1 * N + x1], tx), ty)
		}
	}
	return out
}

// Pixel i of `to` lies between which two of `from`, and how far along.
@(private = "file")
between :: #force_inline proc(i, to, from: int) -> (a, b: int, t: f32) {
	f := (f32(i) + 0.5) * f32(from) / f32(to) - 0.5
	if f <= 0 do return 0, 0, 0
	a = int(f)
	if a >= from - 1 do return from - 1, from - 1, 0
	return a, a + 1, f - f32(a)
}

// Zeros past the border. Row by row over the results' channels, so the few
// rows it reads stay in the cache; eight pixels at a time.
@(private = "file")
net_conv :: proc(a: Net_Blob, l: Net_Layer) -> (out: Net_Blob) {
	V :: #simd[8]f32
	n, pad := a.side, l.spacing * (l.kernel / 2)
	out = {l.channels, n, make([]f32, l.channels * n * n)}
	m := n + 2 * pad
	wide := a.v
	if pad > 0 {
		wide = make([]f32, a.c * m * m)
		for c in 0 ..< a.c do for y in 0 ..< n do copy(wide[(c * m + y + pad) * m + pad:][:n], a.v[(c * n + y) * n:][:n])
	}
	defer if pad > 0 do delete(wide)
	k2 := l.kernel * l.kernel
	for y in 0 ..< n do for o in 0 ..< l.channels {
		sum := raw_data(out.v[(o * n + y) * n:])
		for x in 0 ..< n do sum[x] = l.bias[o]
		for c in 0 ..< a.c {
			q := l.weights[(o * a.c + c) * k2:][:k2]
			if l.kernel == 1 {
				r := raw_data(a.v[(c * n + y) * n:])
				for x in 0 ..< n do sum[x] += q[0] * r[x]
				continue
			}
			s := l.spacing
			r0 := raw_data(wide[(c * m + y) * m:])
			r1 := raw_data(wide[(c * m + y + s) * m:])
			r2 := raw_data(wide[(c * m + y + 2 * s) * m:])
			w: [9]V
			for &v, i in w do v = V(q[i])
			#assert(SKY_NET_SIZE % 32 == 0)
			at :: #force_inline proc(r: [^]f32, i: int) -> V {return intrinsics.unaligned_load((^V)(&r[i]))}
			x := 0
			for ; x + 8 <= n; x += 8 {
				t := at(sum, x)
				t = simd.add(t, simd.mul(w[0], at(r0, x)))
				t = simd.add(t, simd.mul(w[1], at(r0, x + s)))
				t = simd.add(t, simd.mul(w[2], at(r0, x + 2 * s)))
				t = simd.add(t, simd.mul(w[3], at(r1, x)))
				t = simd.add(t, simd.mul(w[4], at(r1, x + s)))
				t = simd.add(t, simd.mul(w[5], at(r1, x + 2 * s)))
				t = simd.add(t, simd.mul(w[6], at(r2, x)))
				t = simd.add(t, simd.mul(w[7], at(r2, x + s)))
				t = simd.add(t, simd.mul(w[8], at(r2, x + 2 * s)))
				intrinsics.unaligned_store((^V)(&sum[x]), t)
			}
			for ; x < n; x += 1 {
				for i in 0 ..< 3 do sum[x] += q[i] * r0[x + i * s] + q[3 + i] * r1[x + i * s] + q[6 + i] * r2[x + i * s]
			}
		}
		if l.relu do for x in 0 ..< n do sum[x] = max(sum[x], 0)
		if l.sigmoid do for x in 0 ..< n do sum[x] = 1 / (1 + math.exp(-sum[x]))
	}
	return
}
