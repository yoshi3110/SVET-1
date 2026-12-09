package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand"
	"sort"
	"time"
)

type GenRequest struct {
	Mode        string  `json:"mode"` // "chat" or "raw"
	System      string  `json:"system"`
	Prompt      string  `json:"prompt"`
	MaxTokens   int     `json:"maxTokens"`
	Temperature float64 `json:"temperature"`
	TopP        float64 `json:"topP"`
	RepPenalty  float64 `json:"repPenalty"`
	Seed        int64   `json:"seed"`
}

type Cand struct {
	ID    int     `json:"id"`
	Label string  `json:"label"`
	P     float64 `json:"p"`
}

type FrameMeta struct {
	Kind       string      `json:"kind"` // "prefill" | "gen"
	Pos        int         `json:"pos"`
	InID       int         `json:"inId"`
	InLabel    string      `json:"inLabel"`
	OutID      int         `json:"outId"`
	OutLabel   string      `json:"outLabel"`
	Emitted    string      `json:"emitted"`
	Final      bool        `json:"final"`
	TopK       []Cand      `json:"topk"`
	Ops        []string    `json:"ops"`
	Segs       [][4]int    `json:"segs"` // op, layer, start, len
	NVals      int         `json:"nVals"`
	NLayers    int         `json:"nLayers"`
	HiddenDim  int         `json:"hiddenDim"`
	HiddenRows int         `json:"hiddenRows"`
	Attn       [][]float32 `json:"attn"`
	ComputeMs  int64       `json:"computeMs"`
	PromptLen  int         `json:"promptLen"`
}

// encodeFrame: [u32 json length][json][padding to 4][f32 vals][f32 hidden]
func encodeFrame(meta *FrameMeta, tr *Trace) []byte {
	meta.Ops = OpNames
	meta.NVals = len(tr.Vals)
	meta.HiddenRows = len(tr.Hidden)
	if len(tr.Hidden) > 0 {
		meta.HiddenDim = len(tr.Hidden[0])
	}
	meta.Segs = make([][4]int, len(tr.Segs))
	for i, s := range tr.Segs {
		meta.Segs[i] = [4]int{s.Op, s.Layer, s.Start, s.Len}
	}
	meta.Attn = tr.Attn
	js, _ := json.Marshal(meta)
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, uint32(len(js)))
	buf.Write(js)
	for buf.Len()%4 != 0 {
		buf.WriteByte(' ')
	}
	f := make([]byte, 4)
	for _, v := range tr.Vals {
		binary.LittleEndian.PutUint32(f, math.Float32bits(v))
		buf.Write(f)
	}
	for _, h := range tr.Hidden {
		for _, v := range h {
			binary.LittleEndian.PutUint32(f, math.Float32bits(v))
			buf.Write(f)
		}
	}
	return buf.Bytes()
}

func buildPrompt(tk Tok, cf *ChatFormat, req GenRequest) []int {
	ids := tk.Encode(cf.Prompt(req))
	if len(ids) == 0 {
		for _, b := range []string{"<s>", "<|endoftext|>", "<|im_start|>"} {
			if id := tk.ID(b); id >= 0 {
				return []int{id}
			}
		}
		ids = []int{0}
	}
	return ids
}

func softmaxTemp(logits []float32, temp float64) []float64 {
	if temp <= 0 {
		temp = 1e-6
	}
	p := make([]float64, len(logits))
	mx := math.Inf(-1)
	for _, l := range logits {
		if float64(l) > mx {
			mx = float64(l)
		}
	}
	var sum float64
	for i, l := range logits {
		p[i] = math.Exp((float64(l) - mx) / temp)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}

type sampler struct {
	rng  *rand.Rand
	req  GenRequest
	seen map[int]bool
}

// step applies repetition penalty, returns display candidates and the sampled id.
func (s *sampler) step(logits []float32, tk Tok) ([]Cand, int) {
	lg := append([]float32(nil), logits...)
	if s.req.RepPenalty > 0 && s.req.RepPenalty != 1 {
		rp := float32(s.req.RepPenalty)
		for id := range s.seen {
			if id < len(lg) {
				if lg[id] < 0 {
					lg[id] *= rp
				} else {
					lg[id] /= rp
				}
			}
		}
	}
	probs := softmaxTemp(lg, s.req.Temperature)
	idx := make([]int, len(probs))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return probs[idx[a]] > probs[idx[b]] })
	var cands []Cand
	for i := 0; i < 8 && i < len(idx); i++ {
		cands = append(cands, Cand{idx[i], tk.Label(idx[i]), probs[idx[i]]})
	}
	var chosen int
	if s.req.Temperature <= 0 {
		chosen = idx[0]
	} else {
		topP := s.req.TopP
		if topP <= 0 || topP > 1 {
			topP = 1
		}
		var cum float64
		n := 0
		for n < len(idx) {
			cum += probs[idx[n]]
			n++
			if cum >= topP {
				break
			}
		}
		r := s.rng.Float64() * cum
		chosen = idx[n-1]
		var acc float64
		for i := 0; i < n; i++ {
			acc += probs[idx[i]]
			if r < acc {
				chosen = idx[i]
				break
			}
		}
	}
	return cands, chosen
}

// Generate runs the whole request and sends encoded frames to out.
func Generate(ctx context.Context, m *Model, tk Tok, cf *ChatFormat, req GenRequest, out chan<- []byte) {
	defer close(out)
	m.Reset()
	ids := buildPrompt(tk, cf, req)
	if req.MaxTokens <= 0 {
		req.MaxTokens = 64
	}
	seed := req.Seed
	if seed == 0 {
		seed = time.Now().UnixNano()
	}
	sm := &sampler{rng: rand.New(rand.NewSource(seed)), req: req, seen: map[int]bool{}}
	for _, id := range ids {
		sm.seen[id] = true
	}
	dec := &StreamDecoder{tk: tk}
	maxPos := 8192
	logf("generate: prompt %d tokens", len(ids))

	send := func(b []byte) bool {
		select {
		case out <- b:
			return true
		case <-ctx.Done():
			return false
		}
	}

	pos := 0
	var cur int
	// read (prefill) the prompt, one token per frame
	for i, id := range ids {
		if ctx.Err() != nil {
			return
		}
		t0 := time.Now()
		tr := &Trace{}
		logits := m.Forward(id, pos, tr)
		meta := &FrameMeta{Kind: "prefill", Pos: pos, InID: id, InLabel: tk.Label(id), OutID: -1,
			NLayers: len(m.Layers), PromptLen: len(ids)}
		cands, chosen := sm.step(logits, tk)
		meta.TopK = cands
		if i == len(ids)-1 {
			meta.OutID, meta.OutLabel = chosen, tk.Label(chosen)
			meta.Emitted = dec.Push(chosen)
			cur = chosen
		}
		meta.ComputeMs = time.Since(t0).Milliseconds()
		pos++
		if i == len(ids)-1 && cf.IsStop(chosen) {
			meta.Final = true
			send(encodeFrame(meta, tr))
			return
		}
		if !send(encodeFrame(meta, tr)) {
			return
		}
	}
	for n := 1; n < req.MaxTokens && pos < maxPos; n++ {
		if ctx.Err() != nil {
			return
		}
		sm.seen[cur] = true
		t0 := time.Now()
		tr := &Trace{}
		logits := m.Forward(cur, pos, tr)
		cands, chosen := sm.step(logits, tk)
		meta := &FrameMeta{Kind: "gen", Pos: pos, InID: cur, InLabel: tk.Label(cur),
			OutID: chosen, OutLabel: tk.Label(chosen), TopK: cands,
			NLayers: len(m.Layers), PromptLen: len(ids)}
		meta.Emitted = dec.Push(chosen)
		meta.ComputeMs = time.Since(t0).Milliseconds()
		pos++
		stop := cf.IsStop(chosen) || n == req.MaxTokens-1
		meta.Final = stop
		if !send(encodeFrame(meta, tr)) {
			return
		}
		if stop {
			return
		}
		cur = chosen
	}
}
