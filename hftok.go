package main

// Reader for Hugging Face tokenizer.json files using a byte-level BPE model
// (GPT-2 / Qwen / SmolLM style).
//
// Independent re-implementation of the behaviour of Hugging Face tokenizers
// (Apache-2.0, https://github.com/huggingface/tokenizers) and of the GPT-2
// byte-to-unicode table (OpenAI, https://github.com/openai/gpt-2). No source
// code was copied; see THIRD_PARTY_NOTICES.md.

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

const gpt2Pattern = `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`

type hfPre struct {
	kind           string // split, bytelevel, digits
	rx             *Regex
	behavior       string
	addPrefixSpace bool
	useRegex       bool
	individual     bool
}

type hfAdded struct {
	content string
	id      int
	special bool
}

type HFTokenizer struct {
	vocab        map[string]int
	idTok        []string
	ranks        map[string]int // "a\x00b" -> rank
	added        []hfAdded      // longest first
	addedByID    map[int]hfAdded
	pre          []hfPre
	byteEnc      [256]rune
	byteDec      map[rune]byte
	ignoreMerges bool
	unkID        int
	cache        map[string][]int
	Warnings     []string
}

func bytesToUnicode() ([256]rune, map[rune]byte) {
	var enc [256]rune
	dec := map[rune]byte{}
	n := 0
	for b := 0; b < 256; b++ {
		if (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF) {
			enc[b] = rune(b)
		} else {
			enc[b] = rune(256 + n)
			n++
		}
		dec[enc[b]] = byte(b)
	}
	return enc, dec
}

func LoadHFTokenizer(path string) (*HFTokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var raw struct {
		AddedTokens []struct {
			ID      int    `json:"id"`
			Content string `json:"content"`
			Special bool   `json:"special"`
		} `json:"added_tokens"`
		Normalizer   json.RawMessage `json:"normalizer"`
		PreTokenizer json.RawMessage `json:"pre_tokenizer"`
		Model        struct {
			Type         string            `json:"type"`
			Vocab        map[string]int    `json:"vocab"`
			Merges       []json.RawMessage `json:"merges"`
			IgnoreMerges bool              `json:"ignore_merges"`
			UnkToken     *string           `json:"unk_token"`
		} `json:"model"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, err
	}
	if raw.Model.Type != "BPE" {
		return nil, fmt.Errorf("tokenizer.json: unsupported model type %q (only BPE)", raw.Model.Type)
	}
	t := &HFTokenizer{vocab: raw.Model.Vocab, ranks: map[string]int{}, addedByID: map[int]hfAdded{},
		ignoreMerges: raw.Model.IgnoreMerges, unkID: -1, cache: map[string][]int{}}
	t.byteEnc, t.byteDec = bytesToUnicode()
	for i, m := range raw.Model.Merges {
		var a, b string
		var s string
		if json.Unmarshal(m, &s) == nil {
			parts := strings.SplitN(s, " ", 2)
			if len(parts) != 2 {
				continue
			}
			a, b = parts[0], parts[1]
		} else {
			var arr []string
			if json.Unmarshal(m, &arr) != nil || len(arr) != 2 {
				continue
			}
			a, b = arr[0], arr[1]
		}
		key := a + "\x00" + b
		if _, ok := t.ranks[key]; !ok {
			t.ranks[key] = i
		}
	}
	maxID := 0
	for _, id := range t.vocab {
		if id > maxID {
			maxID = id
		}
	}
	for _, a := range raw.AddedTokens {
		if a.ID > maxID {
			maxID = a.ID
		}
	}
	t.idTok = make([]string, maxID+1)
	for s, id := range t.vocab {
		t.idTok[id] = s
	}
	for _, a := range raw.AddedTokens {
		h := hfAdded{a.Content, a.ID, a.Special}
		t.added = append(t.added, h)
		t.addedByID[a.ID] = h
		t.idTok[a.ID] = a.Content
	}
	sort.SliceStable(t.added, func(i, j int) bool { return len(t.added[i].content) > len(t.added[j].content) })
	if raw.Model.UnkToken != nil {
		if id, ok := t.vocab[*raw.Model.UnkToken]; ok {
			t.unkID = id
		}
	}
	// normalizer
	if len(raw.Normalizer) > 0 && string(raw.Normalizer) != "null" {
		var n struct {
			Type string `json:"type"`
		}
		json.Unmarshal(raw.Normalizer, &n)
		if n.Type == "NFC" {
			t.Warnings = append(t.Warnings, "normalizer NFC is not applied (input is assumed to be NFC already)")
		} else {
			t.Warnings = append(t.Warnings, "normalizer "+n.Type+" is not supported and is ignored")
		}
	}
	if err := t.parsePre(raw.PreTokenizer); err != nil {
		return nil, err
	}
	hasBL := false
	for _, p := range t.pre {
		if p.kind == "bytelevel" {
			hasBL = true
		}
	}
	if !hasBL {
		return nil, fmt.Errorf("tokenizer.json: only byte-level BPE tokenizers are supported")
	}
	return t, nil
}

func (t *HFTokenizer) parsePre(rawPre json.RawMessage) error {
	var p struct {
		Type           string            `json:"type"`
		Pretokenizers  []json.RawMessage `json:"pretokenizers"`
		Pattern        map[string]string `json:"pattern"`
		Behavior       string            `json:"behavior"`
		Invert         bool              `json:"invert"`
		AddPrefixSpace bool              `json:"add_prefix_space"`
		UseRegex       *bool             `json:"use_regex"`
		Individual     bool              `json:"individual_digits"`
	}
	if len(rawPre) == 0 || string(rawPre) == "null" {
		return nil
	}
	if err := json.Unmarshal(rawPre, &p); err != nil {
		return err
	}
	switch p.Type {
	case "Sequence":
		for _, s := range p.Pretokenizers {
			if err := t.parsePre(s); err != nil {
				return err
			}
		}
	case "Split":
		if p.Invert {
			return fmt.Errorf("tokenizer.json: Split with invert is not supported")
		}
		var pat string
		if r, ok := p.Pattern["Regex"]; ok {
			pat = r
		} else if s, ok := p.Pattern["String"]; ok {
			pat = regexQuote(s)
		}
		rx, err := CompileRegex(pat)
		if err != nil {
			return err
		}
		t.pre = append(t.pre, hfPre{kind: "split", rx: rx, behavior: p.Behavior})
	case "ByteLevel":
		use := true
		if p.UseRegex != nil {
			use = *p.UseRegex
		}
		h := hfPre{kind: "bytelevel", addPrefixSpace: p.AddPrefixSpace, useRegex: use}
		if use {
			h.rx, _ = CompileRegex(gpt2Pattern)
		}
		t.pre = append(t.pre, h)
	case "Digits":
		t.pre = append(t.pre, hfPre{kind: "digits", individual: p.Individual})
	default:
		return fmt.Errorf("tokenizer.json: pre_tokenizer %s is not supported", p.Type)
	}
	return nil
}

func regexQuote(s string) string {
	var b strings.Builder
	for _, r := range s {
		if strings.ContainsRune(`\.+*?()|[]{}^$`, r) {
			b.WriteRune('\\')
		}
		b.WriteRune(r)
	}
	return b.String()
}

// splitBy applies a split behaviour to one piece.
func splitBy(s string, spans [][2]int, rs []rune, behavior string) []string {
	var out []string
	prev := 0
	switch behavior {
	case "Removed":
		for _, sp := range spans {
			if sp[0] > prev {
				out = append(out, string(rs[prev:sp[0]]))
			}
			prev = sp[1]
		}
		if prev < len(rs) {
			out = append(out, string(rs[prev:]))
		}
	case "MergedWithPrevious":
		for _, sp := range spans {
			out = append(out, string(rs[prev:sp[1]]))
			prev = sp[1]
		}
		if prev < len(rs) {
			out = append(out, string(rs[prev:]))
		}
	case "MergedWithNext":
		for _, sp := range spans {
			if sp[0] > prev {
				out = append(out, string(rs[prev:sp[0]]))
			}
			prev = sp[0]
		}
		if prev < len(rs) {
			out = append(out, string(rs[prev:]))
		}
	default: // Isolated (also used for Contiguous)
		for _, sp := range spans {
			if sp[0] > prev {
				out = append(out, string(rs[prev:sp[0]]))
			}
			out = append(out, string(rs[sp[0]:sp[1]]))
			prev = sp[1]
		}
		if prev < len(rs) {
			out = append(out, string(rs[prev:]))
		}
	}
	return out
}

func splitDigits(s string, individual bool) []string {
	var out []string
	var cur []rune
	curDigit := false
	flush := func() {
		if len(cur) > 0 {
			out = append(out, string(cur))
			cur = cur[:0]
		}
	}
	for _, r := range s {
		d := unicode.IsNumber(r)
		if d && individual {
			flush()
			out = append(out, string(r))
			curDigit = false
			continue
		}
		if d != curDigit {
			flush()
			curDigit = d
		}
		cur = append(cur, r)
	}
	flush()
	return out
}

// PreTokenize returns byte-level mapped pieces.
func (t *HFTokenizer) PreTokenize(text string) []string {
	pieces := []string{text}
	for _, p := range t.pre {
		var next []string
		for _, s := range pieces {
			switch p.kind {
			case "split":
				rs := []rune(s)
				next = append(next, splitBy(s, p.rx.FindAll(rs), rs, p.behavior)...)
			case "digits":
				next = append(next, splitDigits(s, p.individual)...)
			case "bytelevel":
				if s == "" {
					continue
				}
				if p.addPrefixSpace && !strings.HasPrefix(s, " ") {
					s = " " + s
				}
				parts := []string{s}
				if p.useRegex {
					rs := []rune(s)
					parts = splitBy(s, p.rx.FindAll(rs), rs, "Isolated")
				}
				for _, part := range parts {
					var b strings.Builder
					for i := 0; i < len(part); i++ {
						b.WriteRune(t.byteEnc[part[i]])
					}
					next = append(next, b.String())
				}
			}
		}
		pieces = next
	}
	return pieces
}

func (t *HFTokenizer) bpe(word string) []int {
	if ids, ok := t.cache[word]; ok {
		return ids
	}
	if t.ignoreMerges {
		if id, ok := t.vocab[word]; ok {
			return []int{id}
		}
	}
	var syms []string
	for _, r := range word {
		syms = append(syms, string(r))
	}
	for len(syms) > 1 {
		best, bi := -1, -1
		for i := 0; i+1 < len(syms); i++ {
			if r, ok := t.ranks[syms[i]+"\x00"+syms[i+1]]; ok && (bi < 0 || r < best) {
				best, bi = r, i
			}
		}
		if bi < 0 {
			break
		}
		// merge every occurrence of this pair, left to right
		a, b := syms[bi], syms[bi+1]
		var ns []string
		for i := 0; i < len(syms); {
			if i+1 < len(syms) && syms[i] == a && syms[i+1] == b {
				ns = append(ns, a+b)
				i += 2
			} else {
				ns = append(ns, syms[i])
				i++
			}
		}
		syms = ns
	}
	ids := make([]int, 0, len(syms))
	for _, s := range syms {
		if id, ok := t.vocab[s]; ok {
			ids = append(ids, id)
		} else if t.unkID >= 0 {
			ids = append(ids, t.unkID)
		}
	}
	if len(t.cache) < 100000 {
		t.cache[word] = ids
	}
	return ids
}

func (t *HFTokenizer) encodePlain(text string) []int {
	if text == "" {
		return nil
	}
	var ids []int
	for _, w := range t.PreTokenize(text) {
		ids = append(ids, t.bpe(w)...)
	}
	return ids
}

// Encode splits out added tokens, then encodes the rest.
func (t *HFTokenizer) Encode(text string) []int {
	var ids []int
	seg := 0
	for i := 0; i < len(text); {
		matched := false
		for _, a := range t.added {
			if a.content != "" && strings.HasPrefix(text[i:], a.content) {
				ids = append(ids, t.encodePlain(text[seg:i])...)
				ids = append(ids, a.id)
				i += len(a.content)
				seg = i
				matched = true
				break
			}
		}
		if !matched {
			_, sz := utf8.DecodeRuneInString(text[i:])
			i += sz
		}
	}
	return append(ids, t.encodePlain(text[seg:])...)
}

func (t *HFTokenizer) ID(s string) int {
	if id, ok := t.vocab[s]; ok {
		return id
	}
	for _, a := range t.added {
		if a.content == s {
			return a.id
		}
	}
	return -1
}

func (t *HFTokenizer) PieceBytes(id int) []byte {
	if id < 0 || id >= len(t.idTok) {
		return nil
	}
	if a, ok := t.addedByID[id]; ok {
		if a.special {
			return nil
		}
		return []byte(a.content)
	}
	var out []byte
	for _, r := range t.idTok[id] {
		if b, ok := t.byteDec[r]; ok {
			out = append(out, b)
		} else {
			out = append(out, string(r)...)
		}
	}
	return out
}

func (t *HFTokenizer) Label(id int) string {
	if id < 0 || id >= len(t.idTok) {
		return "?"
	}
	if _, ok := t.addedByID[id]; ok {
		return t.idTok[id]
	}
	return bytesLabel(t.PieceBytes(id))
}

// bytesLabel renders token bytes for the panel: visible spaces/newlines,
// hex for incomplete UTF-8.
func bytesLabel(b []byte) string {
	if utf8.Valid(b) {
		s := string(b)
		s = strings.ReplaceAll(s, " ", "␣")
		s = strings.ReplaceAll(s, "\n", "⏎")
		s = strings.ReplaceAll(s, "\t", "⇥")
		if s == "" {
			return "∅"
		}
		return s
	}
	var parts []string
	for _, c := range b {
		parts = append(parts, fmt.Sprintf("%02X", c))
	}
	return "<" + strings.Join(parts, " ") + ">"
}

func (t *HFTokenizer) StripsLeadingSpace() bool { return false }
func (t *HFTokenizer) Size() int                { return len(t.idTok) }
