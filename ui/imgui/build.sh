#!/usr/bin/env bash
# Dear ImGui as the static library ui/imgui/lib/imgui.odin links: its core and
# the C functions the Odin bindings call, which dear_bindings generates from
# imgui.h. Needed once, for -define:GUI=true. macOS and Linux:
#
#   ui/imgui/build.sh
#
# The versions are the bindings' own; a different one is refused at start
# (adapter.odin, init). None of ImGui's backends is built: osplat has the
# events and draws the triangles itself.
set -euo pipefail
IMGUI_TAG=v1.92.9b-docking
IMGUI_COMMIT=b48d1afbe8ee8b238e2961dc363a949dd7304e23
BINDINGS_TAG=DearBindings_v0.21_ImGui_v1.92.9b-docking
BINDINGS_COMMIT=c9ff64913915df41c0f4beef485b98a1c685eda5

here=$(cd "$(dirname "$0")" && pwd)
deps=$here/deps # not in the repository
mkdir -p "$deps"

# fetch DIR URL TAG COMMIT: at that commit, or nothing is built from it
fetch() {
	[ -d "$deps/$1" ] || git clone -q --depth 1 --branch "$3" "$2" "$deps/$1"
	local have
	have=$(git -C "$deps/$1" rev-parse HEAD)
	if [ "$have" != "$4" ]; then
		echo "build.sh: $deps/$1 is at $have, wanted $4 ($3): remove the folder and run this again" >&2
		exit 1
	fi
}
fetch imgui https://github.com/ocornut/imgui "$IMGUI_TAG" "$IMGUI_COMMIT"
fetch dear_bindings https://github.com/dearimgui/dear_bindings "$BINDINGS_TAG" "$BINDINGS_COMMIT"

[ -x "$deps/venv/bin/python" ] || python3 -m venv "$deps/venv"
"$deps/venv/bin/python" -m pip install -q -r "$deps/dear_bindings/requirements.txt"
mkdir -p "$deps/generated" "$deps/obj"
"$deps/venv/bin/python" "$deps/dear_bindings/dear_bindings.py" --nogeneratedefaultargfunctions \
	-o "$deps/generated/dcimgui" "$deps/imgui/imgui.h" > "$deps/generated/log.txt"

case "$(uname -s)" in
Darwin) os=macosx ;;
Linux) os=linux ;;
*) echo "build.sh: macOS and Linux only" >&2 && exit 1 ;;
esac
case "$(uname -m)" in
arm64 | aarch64) arch=arm64 ;;
x86_64) arch=x86_64 ;;
*) echo "build.sh: no library name for $(uname -m)" >&2 && exit 1 ;;
esac

objects=()
for src in "$deps"/imgui/*.cpp "$deps"/generated/*.cpp; do
	obj=$deps/obj/$(basename "$src" .cpp).o
	"${CXX:-c++}" -std=c++17 -O2 -fPIC -fno-exceptions -fno-rtti -fno-threadsafe-statics \
		-DIMGUI_DISABLE_OBSOLETE_FUNCTIONS -DIMGUI_DISABLE_OBSOLETE_KEYIO \
		-I"$deps/imgui" -I"$deps/generated" -c "$src" -o "$obj"
	objects+=("$obj")
done
lib=$here/lib/libimgui_${os}_${arch}.a
rm -f "$lib"
ar rcs "$lib" "${objects[@]}"
echo "built $lib"
echo "now: odin build . -out:osplat -o:speed -define:GUI=true"
