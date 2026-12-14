package cpu

import "core:math/rand"
import "core:slice"
import "core:testing"

Pair :: struct {
	key, val: u32,
}

@(private = "file")
check_against_stable_sort :: proc(t: ^testing.T, keys: []u32, bits: int) {
	n := len(keys)
	vals := make([]u32, n, context.temp_allocator)
	for i in 0 ..< n do vals[i] = u32(i)
	want := make([]Pair, n, context.temp_allocator)
	mask := u32(0xffffffff) if bits == 32 else (u32(1) << u32(bits)) - 1
	for i in 0 ..< n do want[i] = {keys[i] & mask, u32(i)}
	slice.stable_sort_by(want, proc(a, b: Pair) -> bool {return a.key < b.key})

	k := slice.clone(keys, context.temp_allocator)
	tk := make([]u32, n, context.temp_allocator)
	tv := make([]u32, n, context.temp_allocator)
	radix_sort_pairs(k, vals, tk, tv, bits)
	for i in 0 ..< n {
		if k[i] & mask != want[i].key || vals[i] != want[i].val {
			testing.expectf(t, false, "bits %d, entry %d: got (%x, %d) want (%x, %d)", bits, i, k[i] & mask, vals[i], want[i].key, want[i].val)
			return
		}
	}
}

// Same answer as a stable comparison sort, value for value: duplicates keep
// their input order, which is what makes the GPU result checkable exactly.
@(test)
radix_matches_stable_sort :: proc(t: ^testing.T) {
	rng := rand.create(3)
	context.random_generator = rand.default_random_generator(&rng)
	keys := make([]u32, 100_000, context.temp_allocator)
	for &k in keys do k = rand.uint32()
	check_against_stable_sort(t, keys, 32)
	// many duplicates, as quantised depths have
	for &k in keys do k = rand.uint32() % 300
	check_against_stable_sort(t, keys, 32)
	// 16 and 24 bits: high bits ignored; odd pass count ends in the scratch
	for &k in keys do k = rand.uint32()
	check_against_stable_sort(t, keys, 16)
	check_against_stable_sort(t, keys, 24)
	check_against_stable_sort(t, nil, 32)
	check_against_stable_sort(t, []u32{7}, 32)
}

// Depth keys from cpu.depth_key come out back to front.
@(test)
radix_depth_keys_back_to_front :: proc(t: ^testing.T) {
	depths := []f32{1, 50, 0.5, 12, 12, 3}
	keys := make([]u32, len(depths), context.temp_allocator)
	vals := make([]u32, len(depths), context.temp_allocator)
	for d, i in depths {
		keys[i] = depth_key(d, 0.05, 400)
		vals[i] = u32(i)
	}
	tk := make([]u32, len(depths), context.temp_allocator)
	tv := make([]u32, len(depths), context.temp_allocator)
	radix_sort_pairs(keys, vals, tk, tv, DEPTH_KEY_BITS)
	testing.expect_value(t, vals[0], u32(1)) // 50 m first
	testing.expect_value(t, vals[1], u32(3)) // then the two at 12 m, in input order
	testing.expect_value(t, vals[2], u32(4))
	testing.expect_value(t, vals[5], u32(2)) // 0.5 m last
}
