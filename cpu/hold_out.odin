package cpu

// Which photos are held out: kept for judging and never trained on.
//
// Every 8th by name is the usual, as `brush-splat --eval-split-every 8`. But
// a drone's neighbouring photos are a fraction of a second apart, so that
// score says little of angles nobody flew. A whole pass (--hold-out-video) or
// a list of photos (--hold-out) says more; a model for daily use trains on
// everything and holds out every 8th.

import "core:fmt"
import "core:strings"

HOLD_OUT_EVERY :: 8

Hold_Out :: struct {
	file:  string, // --hold-out: a photo's name a line; "": none
	video: string, // --hold-out-video: the video's name, with or without its ending
}

// The name's part before the frame's number: which video a photo is of. The
// collector (collector/extract.odin, source_id) names DJI_0004.MP4's photos
// dji_0004_1a2b3c4d_000001.jpg, the eight hex digits telling apart videos of
// one name in two folders. "" if the name has no number at its end.
photo_video :: proc(name: string) -> string {
	base := name[strings.last_index_byte(name, '/') + 1:]
	if dot := strings.last_index_byte(base, '.'); dot >= 0 do base = base[:dot]
	at := strings.last_index_byte(base, '_')
	if at <= 0 || at == len(base) - 1 do return ""
	for c in base[at + 1:] do if c < '0' || c > '9' do return ""
	return base[:at]
}

// names: the photos', sorted. listed: the lines of --hold-out's file. held is
// in `allocator`, one a name; err (temp) says what does not fit.
hold_out :: proc(names: []string, listed: []string, video: string, allocator := context.allocator) -> (held: []bool, err: string) {
	held = make([]bool, len(names), allocator)
	if len(listed) == 0 && video == "" {
		for &h, k in held do h = k % HOLD_OUT_EVERY == 0
		return
	}
	if len(listed) > 0 {
		at := make(map[string]int, context.temp_allocator)
		for n, k in names do at[n] = k
		unknown, wanted := 0, 0
		first: string
		for line in listed {
			l := strings.trim_space(line)
			if l == "" || l[0] == '#' do continue
			wanted += 1
			if k, has := at[l]; has {
				held[k] = true
			} else {
				if unknown == 0 do first = l
				unknown += 1
			}
		}
		if unknown > 0 do return held, fmt.tprintf("%d of the %d photos to hold out are not in the model, the first %s (names are like %s)", unknown, wanted, first, names[0])
		if wanted == 0 do return held, "the list of photos to hold out is empty"
	}
	if video != "" {
		want := video_id(video)
		n := 0
		for name, k in names do if of_video(photo_video(name), want) {
			held[k] = true
			n += 1
		}
		if n == 0 {
			b := strings.builder_make(context.temp_allocator)
			last := ""
			for name in names do if v := photo_video(name); v != "" && v != last {
				fmt.sbprintf(&b, "%s%s", ", " if last != "" else "", v)
				last = v
			}
			return held, fmt.tprintf("no photo is of the video %s; the videos are: %s", want, strings.to_string(b) if last != "" else "not to be told from the photos' names")
		}
	}
	all := true
	for h in held do all &&= h
	if all do return held, "that holds out every photo: none is left to train on"
	return
}

// id: photo_video's; want: video_id's, with the eight hex digits or without.
@(private = "file")
of_video :: proc(id, want: string) -> bool {
	if id == want do return true
	if len(id) != len(want) + 9 || !strings.has_prefix(id, want) || id[len(want)] != '_' do return false
	for c in id[len(want) + 1:] do if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') do return false
	return true
}

// A video's name as sourceID has it: lower case, a run of anything else an underscore.
@(private = "file")
video_id :: proc(video: string) -> string {
	s := video[strings.last_index_byte(video, '/') + 1:]
	if dot := strings.last_index_byte(s, '.'); dot > 0 do s = s[:dot]
	b := strings.builder_make(context.temp_allocator)
	gap := false
	for r in strings.to_lower(s, context.temp_allocator) {
		if r >= 'a' && r <= 'z' || r >= '0' && r <= '9' {
			if gap && strings.builder_len(b) > 0 do strings.write_byte(&b, '_')
			strings.write_rune(&b, r)
			gap = false
		} else {
			gap = true
		}
	}
	return strings.to_string(b)
}
