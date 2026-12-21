package cpu

// CPU reference of the GPU radix sort (render/sort.odin): least significant digit
// first, 8 bits a pass, stable. Stable LSD radix sort has exactly one answer
// for a given input, so the GPU's result can be compared with this one entry
// for entry, not just checked for order.

RADIX_BITS :: 8
RADIX_BINS :: 1 << RADIX_BITS

// Sorts (keys, vals) by key, ascending, on the low `bits` bits (a multiple of
// 8). `tmp_keys` and `tmp_vals` are scratch of the same length.
radix_sort_pairs :: proc(keys, vals, tmp_keys, tmp_vals: []u32, bits := 32) {
	assert(len(keys) == len(vals) && len(tmp_keys) >= len(keys) && len(tmp_vals) >= len(keys))
	assert(bits % RADIX_BITS == 0 && bits <= 32)
	src_k, src_v := keys, vals
	dst_k, dst_v := tmp_keys[:len(keys)], tmp_vals[:len(keys)]
	for shift := u32(0); shift < u32(bits); shift += RADIX_BITS {
		counts: [RADIX_BINS]int
		for k in src_k do counts[(k >> shift) & (RADIX_BINS - 1)] += 1
		sum := 0
		for d in 0 ..< RADIX_BINS {
			c := counts[d]
			counts[d] = sum
			sum += c
		}
		for k, i in src_k {
			d := (k >> shift) & (RADIX_BINS - 1)
			dst_k[counts[d]] = k
			dst_v[counts[d]] = src_v[i]
			counts[d] += 1
		}
		src_k, dst_k = dst_k, src_k
		src_v, dst_v = dst_v, src_v
	}
	// an odd number of passes leaves the result in the scratch
	if (bits / RADIX_BITS) % 2 == 1 {
		copy(keys, src_k)
		copy(vals, src_v)
	}
}
