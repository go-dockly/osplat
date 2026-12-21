package gpu

// Instance, adapter, device and surface. Everything here is about getting a
// device that can hold 8.5 M splats and about never failing silently: on
// 12-13 Dec macOS OpenGL rejected a texture and the only trace was one log
// line, so every wgpu error is printed and counted from the first frame.

import "base:runtime"
import "core:fmt"
import "core:strings"
import "core:time"

import "vendor:glfw"
import "vendor:wgpu"
import "vendor:wgpu/glfwglue"
import "../check"

// One storage buffer of all 8.54 M splats at ~32 bytes each (plan step 2).
// The device must allow a binding at least this big; WebGPU's default of
// 128 MiB does not.
SPLAT_BUFFER_BYTES :: u64(8_540_000 * 32)

Device :: struct {
	instance:       wgpu.Instance,
	surface:        wgpu.Surface,
	adapter:        wgpu.Adapter,
	device:         wgpu.Device,
	queue:          wgpu.Queue,
	config:         wgpu.SurfaceConfiguration,
	limits:         wgpu.Limits, // what the device was created with
	backend:        wgpu.BackendType,
	adapter_name:   string,
	has_float_atomics: bool, // ShaderFloat32Atomic requested, for the training backward
	has_timestamps: bool, // timestamp queries, for per-pass GPU times in the benchmark
}

// Callbacks run on the C side; they need an Odin context to print.
main_ctx: runtime.Context

// Uncaptured wgpu errors so far. main prints the total on exit and the title
// shows it, so a broken frame cannot pass as a working one.
errors: int

Options :: struct {
	vsync: bool,
}

// width, height: the surface's size in pixels (main's surface_size).
init :: proc(window: glfw.WindowHandle, opts: Options, width, height: i32) -> (g: Device, ok: bool) {
	main_ctx = context

	// wgpu-native's own log: warnings and errors that never reach a callback
	// (backend selection, Metal shader compile failures).
	wgpu.SetLogLevel(.Warn)
	wgpu.SetLogCallback(on_log, nil)

	// CreateInstance panics here if the linked wgpu-native is not the version
	// the bindings were generated for (vendor/wgpu/doc.odin).
	g.instance = wgpu.CreateInstance(nil)
	if g.instance == nil {
		fmt.eprintln("wgpu: no instance")
		return
	}
	g.surface = glfwglue.GetSurface(g.instance, window)
	if g.surface == nil {
		fmt.eprintln("wgpu: no surface for the window")
		return
	}
	request_adapter(&g) or_return
	take_limits(&g) or_return
	features, n_features := pick_features(&g)
	request_device(&g, features, n_features) or_return
	configure_surface(&g, opts, width, height) or_return
	return g, true
}

// The adapter, and what it is.
@(private = "file")
request_adapter :: proc(g: ^Device) -> (ok: bool) {
	Adapter_Reply :: struct {
		done:    bool,
		status:  wgpu.RequestAdapterStatus,
		adapter: wgpu.Adapter,
		message: string,
	}
	ar: Adapter_Reply
	wgpu.InstanceRequestAdapter(
		g.instance,
		&{compatibleSurface = g.surface, powerPreference = .HighPerformance},
		{mode = .AllowProcessEvents, callback = on_adapter, userdata1 = &ar},
	)
	on_adapter :: proc "c" (status: wgpu.RequestAdapterStatus, adapter: wgpu.Adapter, message: string, ud1, ud2: rawptr) {
		context = main_ctx
		r := (^Adapter_Reply)(ud1)
		r.status, r.adapter, r.done = status, adapter, true
		r.message = strings.clone(message) // only valid during the callback
	}
	if !wait_for(g.instance, &ar.done) || ar.status != .Success || ar.adapter == nil {
		fmt.eprintfln("wgpu: no adapter: %v %s", ar.status, ar.message)
		return
	}
	g.adapter = ar.adapter

	info, info_status := wgpu.AdapterGetInfo(g.adapter)
	if info_status == .Success {
		g.backend = info.backendType
		g.adapter_name = strings.clone(info.device)
		fmt.printfln("adapter: %s (%v, %v, driver: %s)", info.device, info.backendType, info.adapterType, info.description)
		wgpu.AdapterInfoFreeMembers(info)
	}
	return true
}

// Ask for everything the adapter offers. The defaults are WebGPU's portable
// minimum (maxBufferSize 256 MiB, maxStorageBufferBindingSize 128 MiB), far
// below one buffer of 8.5 M splats.
@(private = "file")
take_limits :: proc(g: ^Device) -> (ok: bool) {
	adapter_limits, limits_status := wgpu.AdapterGetLimits(g.adapter)
	if limits_status != .Success {
		fmt.eprintln("wgpu: could not read the adapter's limits")
		return
	}
	if check.print_setup do fmt.printfln(
		"limits: maxBufferSize %v MiB, maxStorageBufferBindingSize %v MiB, maxComputeWorkgroupsPerDimension %v, maxComputeInvocationsPerWorkgroup %v, maxComputeWorkgroupStorageSize %v B",
		adapter_limits.maxBufferSize >> 20,
		adapter_limits.maxStorageBufferBindingSize >> 20,
		adapter_limits.maxComputeWorkgroupsPerDimension,
		adapter_limits.maxComputeInvocationsPerWorkgroup,
		adapter_limits.maxComputeWorkgroupStorageSize,
	)
	if adapter_limits.maxStorageBufferBindingSize < SPLAT_BUFFER_BYTES || adapter_limits.maxBufferSize < SPLAT_BUFFER_BYTES {
		fmt.eprintfln(
			"wgpu: WARNING the adapter cannot bind %v MiB in one storage buffer: the 8.54 M splat file will need splitting",
			SPLAT_BUFFER_BYTES >> 20,
		)
	}
	g.limits = adapter_limits
	return true
}

// The optional features the adapter has, to request with the device:
// timestamp queries and f32 atomics.
@(private = "file")
pick_features :: proc(g: ^Device) -> (features: [2]wgpu.FeatureName, n_features: int) {
	if wgpu.AdapterHasFeature(g.adapter, .TimestampQuery) {
		features[n_features] = .TimestampQuery
		n_features += 1
		g.has_timestamps = true
	}
	// f32 atomicAdd on storage buffers (not workgroup memory: naga refuses
	// that address space), for the training backward's per-splat sums.
	// Metal with MSL 3.0 and Apple7+, Vulkan with VK_EXT_shader_atomic_float.
	if wgpu.AdapterHasFeature(g.adapter, .ShaderFloat32Atomic) {
		features[n_features] = .ShaderFloat32Atomic
		n_features += 1
		g.has_float_atomics = true
	}
	// Subgroups (Apple's SIMD-group operations) would let the sort rank keys
	// with a few votes instead of workgroup barriers; not requested yet.
	fmt.printfln(
		"features: timestamp queries %s, subgroups %s, f32 atomics %s",
		"yes" if g.has_timestamps else "no (benchmark will report frame times only)",
		"yes" if wgpu.AdapterHasFeature(g.adapter, .Subgroups) else "no",
		"yes" if g.has_float_atomics else "no",
	)
	return
}

// The device, with the limits and features chosen, and its queue.
@(private = "file")
request_device :: proc(g: ^Device, features: [2]wgpu.FeatureName, n_features: int) -> (ok: bool) {
	features := features
	Device_Reply :: struct {
		done:    bool,
		status:  wgpu.RequestDeviceStatus,
		device:  wgpu.Device,
		message: string,
	}
	dr: Device_Reply
	wgpu.AdapterRequestDevice(
		g.adapter,
		&{
			label = "osplat",
			requiredFeatureCount = uint(n_features),
			requiredFeatures = &features[0],
			requiredLimits = &g.limits,
			// "Spontaneos": the bindings spell it so (webgpu.h: AllowSpontaneous)
			deviceLostCallbackInfo = {mode = .AllowSpontaneos, callback = on_device_lost},
			uncapturedErrorCallbackInfo = {callback = on_uncaptured_error},
		},
		{mode = .AllowProcessEvents, callback = on_device, userdata1 = &dr},
	)
	on_device :: proc "c" (status: wgpu.RequestDeviceStatus, device: wgpu.Device, message: string, ud1, ud2: rawptr) {
		context = main_ctx
		r := (^Device_Reply)(ud1)
		r.status, r.device, r.done = status, device, true
		r.message = strings.clone(message)
	}
	if !wait_for(g.instance, &dr.done) || dr.status != .Success || dr.device == nil {
		fmt.eprintfln("wgpu: no device: %v %s", dr.status, dr.message)
		return
	}
	g.device = dr.device
	g.queue = wgpu.DeviceGetQueue(g.device)
	return true
}

// The surface at width x height: its format, present mode and alpha.
@(private = "file")
configure_surface :: proc(g: ^Device, opts: Options, width, height: i32) -> (ok: bool) {
	caps, caps_status := wgpu.SurfaceGetCapabilities(g.surface, g.adapter)
	if caps_status != .Success || caps.formatCount == 0 {
		fmt.eprintln("wgpu: the surface reports no formats")
		return
	}
	defer wgpu.SurfaceCapabilitiesFreeMembers(caps)

	format, format_ok := pick_format(caps.formats[:caps.formatCount])
	if !format_ok {
		fmt.eprintfln("wgpu: WARNING only sRGB surface formats (%v): colours will be gamma-encoded twice and look washed out", caps.formats[:caps.formatCount])
	}
	present := pick_present_mode(caps.presentModes[:caps.presentModeCount], opts.vsync)
	alpha := caps.alphaModes[0] if caps.alphaModeCount > 0 else wgpu.CompositeAlphaMode.Auto
	for i in 0 ..< caps.alphaModeCount do if caps.alphaModes[i] == .Opaque do alpha = .Opaque

	fw, fh := width, height
	g.config = {
		device      = g.device,
		usage       = {.RenderAttachment},
		format      = format,
		width       = u32(max(fw, 1)),
		height      = u32(max(fh, 1)),
		presentMode = present,
		alphaMode   = alpha,
	}
	wgpu.SurfaceConfigure(g.surface, &g.config)
	if check.print_setup do fmt.printfln("surface: %v, present %v (offered %v), %d x %d px", format, present, caps.presentModes[:caps.presentModeCount], fw, fh)
	return true
}

resize :: proc(g: ^Device, w, h: i32) {
	if w <= 0 || h <= 0 do return // minimised: keep the old size, skip frames
	g.config.width, g.config.height = u32(w), u32(h)
	wgpu.SurfaceConfigure(g.surface, &g.config)
}

destroy :: proc(g: ^Device) {
	if g.queue != nil do wgpu.QueueRelease(g.queue)
	if g.device != nil {
		wgpu.DeviceDestroy(g.device)
		wgpu.DeviceRelease(g.device)
	}
	if g.adapter != nil do wgpu.AdapterRelease(g.adapter)
	if g.surface != nil do wgpu.SurfaceRelease(g.surface)
	if g.instance != nil do wgpu.InstanceRelease(g.instance)
	delete(g.adapter_name)
	g^ = {}
}

// Splat colours are display-referred: sandtable writes them to a plain
// (non-sRGB) framebuffer as they are. An *-srgb surface would encode them a
// second time, so prefer the unorm formats.
pick_format :: proc(formats: []wgpu.TextureFormat) -> (f: wgpu.TextureFormat, ok: bool) {
	for want in ([]wgpu.TextureFormat{.BGRA8Unorm, .RGBA8Unorm}) {
		for have in formats do if have == want do return want, true
	}
	return formats[0], false
}

// vsync: Fifo, which every surface has. Without: Immediate, else Mailbox, so
// frame times measure the renderer and not the display's refresh.
pick_present_mode :: proc(modes: []wgpu.PresentMode, vsync: bool) -> wgpu.PresentMode {
	if vsync do return .Fifo
	for want in ([]wgpu.PresentMode{.Immediate, .Mailbox}) {
		for have in modes do if have == want do return want
	}
	fmt.eprintln("wgpu: no uncapped present mode offered; frame times will be capped at the refresh rate")
	return .Fifo
}

// The request callbacks fire from InstanceProcessEvents. wgpu-native usually
// answers at once; the bound is only so a broken driver cannot hang start-up.
@(private = "file")
wait_for :: proc(instance: wgpu.Instance, done: ^bool) -> bool {
	deadline := time.tick_now()
	for !done^ {
		wgpu.InstanceProcessEvents(instance)
		if done^ do break
		if time.tick_since(deadline) > 10 * time.Second do return false
		time.sleep(time.Millisecond)
	}
	return true
}

@(private = "file")
on_uncaptured_error :: proc "c" (device: ^wgpu.Device, type: wgpu.ErrorType, message: string, ud1, ud2: rawptr) {
	context = main_ctx
	errors += 1
	// The first few in full; after that a validation error usually repeats
	// every frame and would bury everything else.
	if errors <= 10 {
		fmt.eprintfln("wgpu %v error: %s", type, message)
	} else if errors == 11 {
		fmt.eprintln("wgpu: more errors follow; only the count is kept")
	}
}

@(private = "file")
on_device_lost :: proc "c" (device: ^wgpu.Device, reason: wgpu.DeviceLostReason, message: string, ud1, ud2: rawptr) {
	context = main_ctx
	if reason == .Destroyed || reason == .CallbackCancelled do return // our own shutdown
	fmt.eprintfln("wgpu: device lost (%v): %s", reason, message)
}

@(private = "file")
on_log :: proc "c" (level: wgpu.LogLevel, message: string, userdata: rawptr) {
	context = main_ctx
	fmt.eprintfln("wgpu-native %v: %s", level, message)
}
