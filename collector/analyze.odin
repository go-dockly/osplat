package collector

import "core:fmt"
import "core:os"
import "core:slice"
import "core:sync"
import "core:thread"
import "core:time"

import "../progress"

ANALYSIS_VERSION :: 2

Frame_Analysis :: struct {
	path:        string,
	// size and mod_time_ns identify the file the scores belong to, so a
	// re-run only measures frames that are new or were re-extracted.
	size:        i64,
	mod_time_ns: i64,
	using _:     Metrics,
	error:       string `json:"error,omitempty"`,
}

Analysis :: struct {
	version:      int,
	generated_at: string,
	work_height:  int,
	frames:       []Frame_Analysis,
}

Analyze_Options :: struct {
	dataset: string `usage:"dataset directory written by extract"`,
	workers: int `usage:"parallel decoders (default: every core)"`,
	force:   bool `usage:"measure every frame again, ignoring the cache"`,
}

analyze_defaults :: proc() -> Analyze_Options {
	return {workers = os.get_processor_core_count()}
}

analyze :: proc(o: Analyze_Options) -> Error {
	if o.dataset == "" do return fail("--dataset is required")
	m := read_manifest(o.dataset) or_return
	path := join(o.dataset, "analysis.json")
	old: Analysis
	cached: map[string]int // into old.frames
	defer delete(cached)
	if !o.force && os.exists(path) && read_json(path, &old) == nil && old.version == ANALYSIS_VERSION && old.work_height == WORK_HEIGHT {
		for f, i in old.frames do cached[f.path] = i
	}

	Work :: struct {
		dataset:  string,
		frames:   []Frame_Analysis,
		todo:     [dynamic]int,
		next:     int,
		saying:   sync.Mutex,
		done:     int,
	}
	work := Work{dataset = o.dataset, frames = make([]Frame_Analysis, len(m.frames))}
	defer delete(work.todo)
	for f, i in m.frames {
		work.frames[i].path = f.path
		info, err := os.stat(join(o.dataset, f.path), context.temp_allocator)
		if err != nil {
			work.frames[i].error = fmt.aprint(err)
			continue
		}
		work.frames[i].size, work.frames[i].mod_time_ns = info.size, info.modification_time._nsec
		if k, ok := cached[f.path]; ok {
			if c := old.frames[k]; c.error == "" && c.size == info.size && c.mod_time_ns == info.modification_time._nsec {
				work.frames[i] = c
				continue
			}
		}
		append(&work.todo, i)
	}
	fmt.printfln("%d frame(s): %d cached, %d to measure", len(work.frames), len(work.frames) - len(work.todo), len(work.todo))

	start := time.tick_now()
	threads := make([]^thread.Thread, clamp(min(o.workers, len(work.todo)), 1, 256))
	defer delete(threads)
	for &t in threads do t = thread.create_and_start_with_poly_data(&work, proc(w: ^Work) {
		put :: proc(to: ^Metrics, m: Metrics) {to^ = m}
		for {
			k := sync.atomic_add(&w.next, 1)
			if k >= len(w.todo) do return
			defer free_all(context.temp_allocator)
			f := &w.frames[w.todo[k]]
			measured, err := measure_file(fmt.tprintf("%s/%s", w.dataset, f.path))
			if err != nil do f.error = why(err)
			else do put(f, measured)
			sync.guard(&w.saying)
			w.done += 1
			progress.count("measure", w.done, len(w.todo))
			if w.done % 100 == 0 || w.done == len(w.todo) do fmt.printfln("  %d/%d", w.done, len(w.todo))
		}
	})
	for t in threads {
		thread.join(t)
		thread.destroy(t)
	}

	failed := 0
	for f in work.frames do if f.error != "" {
		failed += 1
		fmt.eprintfln("  %s: %s", f.path, f.error)
	}
	slice.sort_by(work.frames, proc(a, b: Frame_Analysis) -> bool {return a.path < b.path})
	write_json(path, Analysis{ANALYSIS_VERSION, now(), WORK_HEIGHT, work.frames}) or_return
	fmt.printfln("Measured %d in %v; %d failed\nAnalysis: %s", len(work.todo), rounded(start, time.Millisecond), failed, path)
	return nil
}
