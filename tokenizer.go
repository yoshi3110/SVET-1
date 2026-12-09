package main

// A self-contained SentencePiece tokenizer that reads tokenizer.model
// (protobuf) directly. Supports Unigram and BPE models, the precompiled
// normalization charsmap (e.g. nmt_nfkc), user-defined symbols and
// byte fallback.
//
// This is an independent Go re-implementation written to reproduce the
// behaviour and file formats of Google's SentencePiece (Apache-2.0,
// https://github.com/google/sentencepiece) and the darts-clone double-array
// trie used inside its charsmap (BSD-2-Clause, Susumu Yata,
// https://github.com/s-yata/darts-clone). No source code was copied; see
// THIRD_PARTY_NOTICES.md.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"unicode/utf8"
)

const (
	pieceNormal      = 1
	pieceUnknown     = 2
	pieceControl     = 3
	pieceUserDefined = 4
	pieceUnused      = 5
	pieceByte        = 6
)

const spaceSymbol = "▁"

type spPiece struct {
	Text  string
	Score float32
	Type  int
}

type Tokenizer struct {
	Pieces    []spPiece
	pieceID   map[string]int
	modelType int // 1 unigram, 2 bpe
	byteFB    bool
	unkID     int
	byteID    [256]int

	// normalizer
	addDummyPrefix  bool
	removeExtraWS   bool
	escapeWS        bool
	treatWSAsSuffix bool
	charsTrie       []uint32
	charsNorm       []byte

	// piece trie (map by first byte -> candidates) for prefix matching
	trie      *byteTrie
	userTrie  *byteTrie
	minScore  float32
	maxScore  float32
	specialRe []specialTok // tokens matched in raw text, e.g. <|user|>
}

type specialTok struct {
	text string
	id   int
}

// ---------------- protobuf helpers ----------------

type pbReader struct {
	b []byte
	i int
}

func (r *pbReader) varint() (uint64, error) {
	var x uint64
	var s uint
	for {
		if r.i >= len(r.b) {
			return 0, errors.New("pb: eof")
		}
		c := r.b[r.i]
		r.i++
		x |= uint64(c&0x7f) << s
		if c < 0x80 {
			return x, nil
		}
		s += 7
	}
}

// next returns field number, wire type, and for wire type 2 the bytes,
// for 0 the varint, for 5 the fixed32.
func (r *pbReader) next() (field int, wt int, v uint64, bs []byte, err error) {
	key, err := r.varint()
	if err != nil {
		return
	}
	field, wt = int(key>>3), int(key&7)
	switch wt {
	case 0:
		v, err = r.varint()
	case 1:
		if r.i+8 > len(r.b) {
			err = errors.New("pb: eof")
			return
		}
		v = binary.LittleEndian.Uint64(r.b[r.i:])
		r.i += 8
	case 2:
		var n uint64
		n, err = r.varint()
		if err != nil {
			return
		}
		if r.i+int(n) > len(r.b) {
			err = errors.New("pb: eof")
			return
		}
		bs = r.b[r.i : r.i+int(n)]
		r.i += int(n)
	case 5:
		if r.i+4 > len(r.b) {
			err = errors.New("pb: eof")
			return
		}
		v = uint64(binary.LittleEndian.Uint32(r.b[r.i:]))
		r.i += 4
	default:
		err = fmt.Errorf("pb: wire type %d", wt)
	}
	return
}

// ---------------- byte trie ----------------

type byteTrie struct {
	next map[byte]*byteTrie
	id   int // -1 if none
}

func newTrie() *byteTrie { return &byteTrie{next: map[byte]*byteTrie{}, id: -1} }

func (t *byteTrie) insert(s string, id int) {
	n := t
	for i := 0; i < len(s); i++ {
		c := s[i]
		nx, ok := n.next[c]
		if !ok {
			nx = newTrie()
			n.next[c] = nx
		}
		n = nx
	}
	n.id = id
}

// ---------------- loading ----------------

func LoadTokenizer(path string) (*Tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	tk := &Tokenizer{
		pieceID:        map[string]int{},
		modelType:      1,
		unkID:          0,
		addDummyPrefix: true,
		removeExtraWS:  true,
		escapeWS:       true,
	}
	r := &pbReader{b: data}
	for r.i < len(r.b) {
		f, wt, _, bs, err := r.next()
		if err != nil {
			return nil, err
		}
		if wt != 2 {
			continue
		}
		switch f {
		case 1: // SentencePiece
			p := spPiece{Type: pieceNormal}
			pr := &pbReader{b: bs}
			for pr.i < len(pr.b) {
				ff, _, vv, bb, err := pr.next()
				if err != nil {
					return nil, err
				}
				switch ff {
				case 1:
					p.Text = string(bb)
				case 2:
					p.Score = math.Float32frombits(uint32(vv))
				case 3:
					p.Type = int(vv)
				}
			}
			tk.Pieces = append(tk.Pieces, p)
		case 2: // TrainerSpec
			pr := &pbReader{b: bs}
			for pr.i < len(pr.b) {
				ff, _, vv, _, err := pr.next()
				if err != nil {
					return nil, err
				}
				switch ff {
				case 3:
					tk.modelType = int(vv)
				case 35:
					tk.byteFB = vv != 0
				case 24:
					tk.treatWSAsSuffix = vv != 0
				}
			}
		case 3: // NormalizerSpec
			pr := &pbReader{b: bs}
			for pr.i < len(pr.b) {
				ff, _, vv, bb, err := pr.next()
				if err != nil {
					return nil, err
				}
				switch ff {
				case 2:
					if err := tk.loadCharsmap(bb); err != nil {
						return nil, err
					}
				case 3:
					tk.addDummyPrefix = vv != 0
				case 4:
					tk.removeExtraWS = vv != 0
				case 5:
					tk.escapeWS = vv != 0
				}
			}
		}
	}
	if len(tk.Pieces) == 0 {
		return nil, errors.New("tokenizer.model にピースがありません")
	}
	for i := range tk.byteID {
		tk.byteID[i] = -1
	}
	tk.trie = newTrie()
	tk.userTrie = newTrie()
	first := true
	for id, p := range tk.Pieces {
		if _, dup := tk.pieceID[p.Text]; !dup {
			tk.pieceID[p.Text] = id
		}
		switch p.Type {
		case pieceNormal, pieceUserDefined, pieceUnused:
			tk.trie.insert(p.Text, id)
			if p.Type == pieceUserDefined {
				tk.userTrie.insert(p.Text, id)
			}
			if p.Type == pieceNormal {
				if first || p.Score < tk.minScore {
					tk.minScore = p.Score
				}
				if first || p.Score > tk.maxScore {
					tk.maxScore = p.Score
				}
				first = false
			}
		case pieceUnknown:
			tk.unkID = id
		case pieceByte:
			var b int
			if _, err := fmt.Sscanf(p.Text, "<0x%02X>", &b); err == nil && b >= 0 && b < 256 {
				tk.byteID[b] = id
			}
		}
	}
	return tk, nil
}

// AddSpecial registers a string that should be matched in raw text and
// mapped directly to an id (e.g. "<|user|>"). Longest match wins.
func (tk *Tokenizer) AddSpecial(text string, id int) {
	tk.specialRe = append(tk.specialRe, specialTok{text, id})
	sort.Slice(tk.specialRe, func(i, j int) bool { return len(tk.specialRe[i].text) > len(tk.specialRe[j].text) })
}

func (tk *Tokenizer) loadCharsmap(b []byte) error {
	if len(b) < 4 {
		return nil
	}
	n := binary.LittleEndian.Uint32(b[:4])
	if int(n)+4 > len(b) || n%4 != 0 {
		return errors.New("precompiled_charsmap が壊れています")
	}
	tk.charsTrie = make([]uint32, n/4)
	for i := range tk.charsTrie {
		tk.charsTrie[i] = binary.LittleEndian.Uint32(b[4+i*4:])
	}
	tk.charsNorm = b[4+n:]
	return nil
}

// darts-clone common prefix search; returns the longest match (len, value).
func (tk *Tokenizer) dartsLongest(key string) (int, int) {
	a := tk.charsTrie
	if len(a) == 0 {
		return 0, 0
	}
	offset := func(u uint32) uint32 { return (u >> 10) << ((u & (1 << 9)) >> 6) }
	label := func(u uint32) uint32 { return u & ((1 << 31) | 0xff) }
	hasLeaf := func(u uint32) bool { return (u>>8)&1 == 1 }
	value := func(u uint32) int { return int(u & ((1 << 31) - 1)) }
	bestLen, bestVal := 0, 0
	pos := uint32(0)
	unit := a[pos]
	pos ^= offset(unit)
	for i := 0; i < len(key); i++ {
		c := uint32(key[i])
		pos ^= c
		if int(pos) >= len(a) {
			break
		}
		unit = a[pos]
		if label(unit) != c {
			break
		}
		pos ^= offset(unit)
		if hasLeaf(unit) {
			if int(pos) < len(a) {
				bestLen, bestVal = i+1, value(a[pos])
			}
		}
	}
	return bestLen, bestVal
}

func (tk *Tokenizer) normalizePrefix(s string) (string, int) {
	// user defined symbols are passed through untouched
	if l, _ := trieLongest(tk.userTrie, s); l > 0 {
		return s[:l], l
	}
	if l, v := tk.dartsLongest(s); l > 0 {
		end := v
		for end < len(tk.charsNorm) && tk.charsNorm[end] != 0 {
			end++
		}
		return string(tk.charsNorm[v:end]), l
	}
	r, size := utf8.DecodeRuneInString(s)
	if r == utf8.RuneError && size <= 1 {
		return "�", 1
	}
	return s[:size], size
}

func trieLongest(t *byteTrie, s string) (int, int) {
	n := t
	bestL, bestID := 0, -1
	for i := 0; i < len(s); i++ {
		nx, ok := n.next[s[i]]
		if !ok {
			break
		}
		n = nx
		if n.id >= 0 {
			bestL, bestID = i+1, n.id
		}
	}
	return bestL, bestID
}

// Normalize reproduces the observable behaviour of SentencePiece's normalizer.
func (tk *Tokenizer) Normalize(in string) string {
	if tk.removeExtraWS {
		for len(in) > 0 {
			p, n := tk.normalizePrefix(in)
			if p != " " {
				break
			}
			in = in[n:]
		}
	}
	if len(in) == 0 {
		return ""
	}
	var sb strings.Builder
	ws := " "
	if tk.escapeWS {
		ws = spaceSymbol
	}
	if !tk.treatWSAsSuffix && tk.addDummyPrefix {
		sb.WriteString(ws)
	}
	isPrevSpace := tk.removeExtraWS
	for len(in) > 0 {
		p, n := tk.normalizePrefix(in)
		for isPrevSpace && strings.HasPrefix(p, " ") {
			p = p[1:]
		}
		if len(p) > 0 {
			if tk.escapeWS {
				sb.WriteString(strings.ReplaceAll(p, " ", spaceSymbol))
			} else {
				sb.WriteString(p)
			}
			isPrevSpace = strings.HasSuffix(p, " ")
		}
		in = in[n:]
		isPrevSpace = isPrevSpace && tk.removeExtraWS
	}
	out := sb.String()
	if tk.removeExtraWS {
		for strings.HasSuffix(out, ws) {
			out = out[:len(out)-len(ws)]
		}
	}
	if tk.treatWSAsSuffix && tk.addDummyPrefix {
		out += ws
	}
	return out
}

type tokPiece struct {
	text string
	id   int
}

func (tk *Tokenizer) encodeUnigram(s string) []tokPiece {
	type node struct {
		start int
		id    int
		score float32
	}
	n := len(s)
	nodes := make([]node, n+1)
	for i := range nodes {
		nodes[i].start = -1
	}
	nodes[0].start = 0
	unkScore := tk.minScore - 10.0
	for pos := 0; pos < n; {
		if nodes[pos].start == -1 && pos != 0 {
			// unreachable position (should not happen)
		}
		base := nodes[pos].score
		_, mblen := utf8.DecodeRuneInString(s[pos:])
		if mblen < 1 {
			mblen = 1
		}
		single := false
		t := tk.trie
		for k := pos; k < n; k++ {
			nx, ok := t.next[s[k]]
			if !ok {
				break
			}
			t = nx
			if t.id < 0 {
				continue
			}
			id := t.id
			p := tk.Pieces[id]
			if p.Type == pieceUnused {
				continue
			}
			length := k + 1 - pos
			var sc float32
			if p.Type == pieceUserDefined {
				sc = float32(length)*tk.maxScore - 0.1
			} else {
				sc = p.Score
			}
			cand := sc + base
			tg := &nodes[k+1]
			if tg.start == -1 || cand > tg.score {
				tg.start, tg.id, tg.score = pos, id, cand
			}
			if !single && length == mblen {
				single = true
			}
		}
		if !single {
			tg := &nodes[pos+mblen]
			cand := unkScore + base
			if tg.start == -1 || cand > tg.score {
				tg.start, tg.id, tg.score = pos, tk.unkID, cand
			}
		}
		pos += mblen
	}
	var res []tokPiece
	for e := n; e > 0; {
		st := nodes[e].start
		res = append(res, tokPiece{s[st:e], nodes[e].id})
		e = st
	}
	for i, j := 0, len(res)-1; i < j; i, j = i+1, j-1 {
		res[i], res[j] = res[j], res[i]
	}
	return res
}

func (tk *Tokenizer) encodeBPE(s string) []tokPiece {
	// split into symbols (user defined symbols are atomic)
	var syms []string
	for i := 0; i < len(s); {
		if l, _ := trieLongest(tk.userTrie, s[i:]); l > 0 {
			syms = append(syms, s[i:i+l])
			i += l
			continue
		}
		_, sz := utf8.DecodeRuneInString(s[i:])
		if sz < 1 {
			sz = 1
		}
		syms = append(syms, s[i:i+sz])
		i += sz
	}
	score := func(t string) (float32, bool) {
		id, ok := tk.pieceID[t]
		if !ok {
			return 0, false
		}
		p := tk.Pieces[id]
		if p.Type != pieceNormal && p.Type != pieceUserDefined && p.Type != pieceUnused {
			return 0, false
		}
		return p.Score, true
	}
	for len(syms) > 1 {
		best, bi := float32(0), -1
		for i := 0; i+1 < len(syms); i++ {
			if sc, ok := score(syms[i] + syms[i+1]); ok && (bi < 0 || sc > best) {
				best, bi = sc, i
			}
		}
		if bi < 0 {
			break
		}
		syms[bi] = syms[bi] + syms[bi+1]
		syms = append(syms[:bi+1], syms[bi+2:]...)
	}
	res := make([]tokPiece, 0, len(syms))
	for _, t := range syms {
		id, ok := tk.pieceID[t]
		if !ok || tk.Pieces[id].Type == pieceControl || tk.Pieces[id].Type == pieceByte || tk.Pieces[id].Type == pieceUnknown {
			id = tk.unkID
		}
		res = append(res, tokPiece{t, id})
	}
	return res
}

// EncodePlain encodes text with SentencePiece semantics (no special tokens).
func (tk *Tokenizer) EncodePlain(text string) []int {
	norm := tk.Normalize(text)
	if norm == "" {
		return nil
	}
	var ps []tokPiece
	if tk.modelType == 2 {
		ps = tk.encodeBPE(norm)
	} else {
		ps = tk.encodeUnigram(norm)
	}
	var ids []int
	prevUnk := false
	for _, p := range ps {
		isUnk := p.id == tk.unkID
		if isUnk && tk.byteFB {
			for i := 0; i < len(p.text); i++ {
				if bid := tk.byteID[p.text[i]]; bid >= 0 {
					ids = append(ids, bid)
				} else {
					ids = append(ids, tk.unkID)
				}
			}
			prevUnk = false
			continue
		}
		if isUnk && prevUnk {
			continue // merge consecutive unknowns
		}
		ids = append(ids, p.id)
		prevUnk = isUnk
	}
	return ids
}

// Encode splits out registered special tokens first, then encodes each
// plain segment.
func (tk *Tokenizer) Encode(text string) []int {
	var ids []int
	seg := 0
	for i := 0; i < len(text); {
		matched := false
		for _, sp := range tk.specialRe {
			if strings.HasPrefix(text[i:], sp.text) {
				ids = append(ids, tk.EncodePlain(text[seg:i])...)
				ids = append(ids, sp.id)
				i += len(sp.text)
				seg = i
				matched = true
				break
			}
		}
		if !matched {
			i++
		}
	}
	return append(ids, tk.EncodePlain(text[seg:])...)
}

func (tk *Tokenizer) ID(text string) int {
	if id, ok := tk.pieceID[text]; ok {
		return id
	}
	return -1
}

// PieceBytes returns the raw bytes a piece contributes to output text.
func (tk *Tokenizer) PieceBytes(id int) []byte {
	if id < 0 || id >= len(tk.Pieces) {
		return nil
	}
	p := tk.Pieces[id]
	switch p.Type {
	case pieceByte:
		var b int
		if _, err := fmt.Sscanf(p.Text, "<0x%02X>", &b); err == nil {
			return []byte{byte(b)}
		}
		return nil
	case pieceControl:
		return nil
	case pieceUnknown:
		return []byte(" ⁇ ")
	}
	return []byte(strings.ReplaceAll(p.Text, spaceSymbol, " "))
}

// Label is a short human readable form of a piece for the panel.
func (tk *Tokenizer) Label(id int) string {
	if id < 0 || id >= len(tk.Pieces) {
		return "?"
	}
	p := tk.Pieces[id]
	if p.Type == pieceByte || p.Type == pieceControl || p.Type == pieceUnknown {
		return p.Text
	}
	return strings.ReplaceAll(p.Text, spaceSymbol, "␣")
}

// Decode turns ids into a string (used by tests).
func (tk *Tokenizer) Decode(ids []int) string {
	var b []byte
	for _, id := range ids {
		b = append(b, tk.PieceBytes(id)...)
	}
	s := strings.ToValidUTF8(string(b), "�")
	if tk.addDummyPrefix {
		s = strings.TrimPrefix(s, " ")
	}
	return s
}

func (tk *Tokenizer) StripsLeadingSpace() bool { return tk.addDummyPrefix }
func (tk *Tokenizer) Size() int                { return len(tk.Pieces) }

// Tok is what the generator needs from a tokenizer.
type Tok interface {
	Encode(text string) []int
	ID(text string) int
	Label(id int) string
	PieceBytes(id int) []byte
	StripsLeadingSpace() bool
	Size() int
}

// StreamDecoder emits complete UTF-8 text as tokens arrive.
type StreamDecoder struct {
	tk      Tok
	pending []byte
	started bool
}

func (d *StreamDecoder) Push(id int) string {
	d.pending = append(d.pending, d.tk.PieceBytes(id)...)
	// find longest valid prefix
	cut := 0
	for i := 0; i < len(d.pending); {
		r, sz := utf8.DecodeRune(d.pending[i:])
		if r == utf8.RuneError && sz <= 1 {
			if len(d.pending)-i < 4 && !utf8.FullRune(d.pending[i:]) {
				break // incomplete sequence, wait
			}
			i++
			cut = i
			continue
		}
		i += sz
		cut = i
	}
	out := string(d.pending[:cut])
	d.pending = d.pending[cut:]
	if !d.started && len(out) > 0 {
		if d.tk.StripsLeadingSpace() {
			out = strings.TrimPrefix(out, " ")
		}
		if len(out) > 0 {
			d.started = true
		}
	}
	return strings.ToValidUTF8(out, "�")
}
