package viewer

// The splats opened last, for the start screen: a small file of their paths
// where this machine keeps programs' settings. Nothing beside people's own
// files, and nothing that leaves the machine.

import "core:encoding/json"
import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:time"

import "../ui"

RECENT_MOST :: 12

@(private)
Recent :: struct {
	path:   string `json:"path"`,
	photos: string `json:"photos,omitempty"`,
	mesh:   string `json:"mesh,omitempty"`,
	opened: i64    `json:"opened"`, // unix seconds
}

@(private = "file")
recent_file :: proc() -> string {
	dir, err := os.user_config_dir(context.temp_allocator)
	return fmt.tprintf("%s/osplat/recent.json", dir) if err == nil && dir != "" else ""
}

// Those that are still there; a file that cannot be read is an empty list.
@(private)
recent_load :: proc(list: ^[dynamic]Recent) {
	data, err := os.read_entire_file(recent_file(), context.temp_allocator)
	if err != nil do return
	all: []Recent
	if json.unmarshal(data, &all) != nil do return
	defer delete(all)
	for r in all do if len(list) < RECENT_MOST && os.exists(r.path) do append(list, r)
}

// To the front, and written.
@(private)
recent_add :: proc(list: ^[dynamic]Recent, path, photos, mesh: string) {
	full :: proc(p: string) -> string {
		if p == "" do return ""
		return os.get_absolute_path(p, context.allocator) or_else p
	}
	r := Recent{full(path), full(photos), full(mesh), time.time_to_unix(time.now())}
	for old, i in list do if old.path == r.path {
		if r.photos == "" do r.photos = old.photos
		if r.mesh == "" do r.mesh = old.mesh
		ordered_remove(list, i)
		break
	}
	inject_at(list, 0, r)
	if len(list) > RECENT_MOST do resize(list, RECENT_MOST)
	file := recent_file()
	if file == "" do return
	os.make_directory_all(filepath.dir(file))
	data, err := json.marshal(list[:], {pretty = true}, context.temp_allocator)
	if err != nil do return
	// whole or not at all: another window may be reading it
	part := fmt.tprintf("%s.%d", file, os.get_pid())
	if os.write_entire_file(part, data) == nil && os.rename(part, file) != nil do os.remove(part)
}

@(private)
recent_view :: proc(list: []Recent, seen: ^[dynamic]ui.Recent) -> []ui.Recent {
	clear(seen)
	now := time.time_to_unix(time.now())
	for r in list {
		append(seen, ui.Recent{name = filepath.base(r.path), place = filepath.dir(r.path), when_ = ui.ago(now - r.opened)})
	}
	return seen[:]
}
