package collector

// Finding numbers in what other programs print. Each takes from the front of
// `rest` and moves it on.

import "core:encoding/json"
import "core:strconv"
import "core:strings"

@(private)
json_from :: proc(text: string, into: ^$T) -> Error {
	if err := json.unmarshal(transmute([]u8)text, into); err != nil do return fail("%v in %q", err, text)
	return nil
}

// To just after the next `word`; false, and nothing moved, when there is none.
@(private)
skip_past :: proc(rest: ^string, word: string) -> bool {
	i := strings.index(rest^, word)
	if i < 0 do return false
	rest^ = rest[i + len(word):]
	return true
}

// A number after any spaces: digits and dots, signed if so asked.
@(private)
take_number :: proc(rest: ^string, signed := false) -> (x: f64, ok: bool) {
	s := strings.trim_left_space(rest^)
	n := 1 if signed && strings.has_prefix(s, "-") else 0
	from := n
	for n < len(s) && (s[n] == '.' || s[n] >= '0' && s[n] <= '9') do n += 1
	if n == from do return 0, false
	rest^ = s[n:]
	return strconv.parse_f64(s[:n])
}

@(private)
take_int :: proc(rest: ^string) -> (x: int, ok: bool) {
	s := strings.trim_left_space(rest^)
	n := 0
	for n < len(s) && s[n] >= '0' && s[n] <= '9' do n += 1
	if n == 0 do return 0, false
	rest^ = s[n:]
	return strconv.parse_int(s[:n], 10)
}

// The number after the first `word` that one follows.
@(private)
number_after :: proc(text, word: string) -> (x: f64, ok: bool) {
	rest := text
	for skip_past(&rest, word) do if x, ok = take_number(&rest); ok do return
	return 0, false
}

@(private)
take_literal :: proc(rest: ^string, word: string) -> bool {
	if !strings.has_prefix(rest^, word) do return false
	rest^ = rest[len(word):]
	return true
}
