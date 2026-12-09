package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
)

type Config struct {
	HiddenSize        int      `json:"hidden_size"`
	IntermediateSize  int      `json:"intermediate_size"`
	NumLayers         int      `json:"num_hidden_layers"`
	NumHeads          int      `json:"num_attention_heads"`
	NumKVHeads        int      `json:"num_key_value_heads"`
	HeadDim           int      `json:"head_dim"`
	VocabSize         int      `json:"vocab_size"`
	RMSNormEps        float64  `json:"rms_norm_eps"`
	RopeTheta         float64  `json:"rope_theta"`
	TieWordEmbeddings bool     `json:"tie_word_embeddings"`
	HiddenAct         string   `json:"hidden_act"`
	ModelType         string   `json:"model_type"`
	Architectures     []string `json:"architectures"`
	RopeScaling       any      `json:"rope_scaling"`
	RopeParameters    *struct {
		RopeTheta float64 `json:"rope_theta"`
		RopeType  string  `json:"rope_type"`
	} `json:"rope_parameters"`
	BosTokenID any `json:"bos_token_id"`
	EosTokenID any `json:"eos_token_id"`
}

// Operation codes. The order here is the order of the lamps on the panel.
var OpNames = []string{
	"embed", "attn_norm", "q", "k", "v", "score", "mix", "o",
	"ffn_norm", "gate", "up", "act", "down", "final_norm", "head",
}

const (
	OpEmbed = iota
	OpAttnNorm
	OpQ
	OpK
	OpV
	OpScore
	OpMix
	OpO
	OpFFNNorm
	OpGate
	OpUp
	OpAct
	OpDown
	OpFinalNorm
	OpHead
)

type Layer struct {
	AttnNorm, Q, K, V, O, FFNNorm, Gate, Up, Down *Tensor
	// optional biases (Qwen2 has q/k/v biases; Llama may have attention_bias / mlp_bias)
	QB, KB, VB, OB, GateB, UpB, DownB *Tensor
	kcache, vcache                    []float32
}

type Model struct {
	Cfg      Config
	Embed    *Tensor
	Layers   []*Layer
	Norm     *Tensor
	LMHead   *Tensor
	invFreq  []float64
	nWorkers int
}

// Seg is one contiguous run of recorded values produced by one operation.
type Seg struct {
	Op    int `json:"op"`
	Layer int `json:"layer"`
	Start int `json:"start"`
	Len   int `json:"len"`
}

// Trace collects every intermediate result of one forward pass, in the
// order the "machine" produced them.
type Trace struct {
	Vals   []float32
	Segs   []Seg
	Hidden [][]float32 // residual stream after embed and after each layer
	Attn   [][]float32 // per layer: attention weight per position, averaged over heads
}

func (t *Trace) begin(op, layer, n int) []float32 {
	if t == nil {
		return nil
	}
	start := len(t.Vals)
	t.Vals = append(t.Vals, make([]float32, n)...)
	t.Segs = append(t.Segs, Seg{op, layer, start, n})
	return t.Vals[start : start+n]
}

func (t *Trace) record(op, layer int, v []float32) {
	if t == nil {
		return
	}
	copy(t.begin(op, layer, len(v)), v)
}

func LoadModel(dir string) (*Model, error) {
	cb, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var cfg Config
	if err := json.Unmarshal(cb, &cfg); err != nil {
		return nil, err
	}
	switch cfg.ModelType {
	case "", "llama", "qwen2", "mistral":
	default:
		return nil, fmt.Errorf("unsupported model_type %q (supported: llama, qwen2, mistral)", cfg.ModelType)
	}
	if cfg.HeadDim == 0 {
		cfg.HeadDim = cfg.HiddenSize / cfg.NumHeads
	}
	if cfg.NumKVHeads == 0 {
		cfg.NumKVHeads = cfg.NumHeads
	}
	if cfg.RMSNormEps == 0 {
		cfg.RMSNormEps = 1e-6
	}
	if cfg.RopeTheta == 0 && cfg.RopeParameters != nil {
		cfg.RopeTheta = cfg.RopeParameters.RopeTheta
		if t := cfg.RopeParameters.RopeType; t != "" && t != "default" {
			logf("warning: rope_type=%s is not supported; using plain RoPE", t)
		}
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000
	}
	if cfg.RopeScaling != nil {
		logf("warning: rope_scaling is not supported and is ignored (little effect on short contexts)")
	}
	ts, err := LoadSafetensors(dir)
	if err != nil {
		return nil, err
	}
	get := func(name string) (*Tensor, error) {
		t, ok := ts[name]
		if !ok {
			return nil, fmt.Errorf("テンソルが見つかりません: %s", name)
		}
		return t, nil
	}
	m := &Model{Cfg: cfg}
	if m.Embed, err = get("model.embed_tokens.weight"); err != nil {
		return nil, err
	}
	if m.Norm, err = get("model.norm.weight"); err != nil {
		return nil, err
	}
	if t, ok := ts["lm_head.weight"]; ok && !cfg.TieWordEmbeddings {
		m.LMHead = t
	} else {
		m.LMHead = m.Embed
	}
	for i := 0; i < cfg.NumLayers; i++ {
		p := fmt.Sprintf("model.layers.%d.", i)
		L := &Layer{}
		for _, x := range []struct {
			dst  **Tensor
			name string
		}{
			{&L.AttnNorm, "input_layernorm.weight"},
			{&L.Q, "self_attn.q_proj.weight"},
			{&L.K, "self_attn.k_proj.weight"},
			{&L.V, "self_attn.v_proj.weight"},
			{&L.O, "self_attn.o_proj.weight"},
			{&L.FFNNorm, "post_attention_layernorm.weight"},
			{&L.Gate, "mlp.gate_proj.weight"},
			{&L.Up, "mlp.up_proj.weight"},
			{&L.Down, "mlp.down_proj.weight"},
		} {
			if *x.dst, err = get(p + x.name); err != nil {
				return nil, err
			}
		}
		for _, x := range []struct {
			dst  **Tensor
			name string
		}{
			{&L.QB, "self_attn.q_proj.bias"}, {&L.KB, "self_attn.k_proj.bias"}, {&L.VB, "self_attn.v_proj.bias"},
			{&L.OB, "self_attn.o_proj.bias"}, {&L.GateB, "mlp.gate_proj.bias"}, {&L.UpB, "mlp.up_proj.bias"},
			{&L.DownB, "mlp.down_proj.bias"},
		} {
			*x.dst = ts[p+x.name]
		}
		m.Layers = append(m.Layers, L)
	}
	half := cfg.HeadDim / 2
	m.invFreq = make([]float64, half)
	for i := 0; i < half; i++ {
		m.invFreq[i] = 1.0 / math.Pow(cfg.RopeTheta, float64(2*i)/float64(cfg.HeadDim))
	}
	m.nWorkers = runtime.NumCPU()
	if m.nWorkers < 1 {
		m.nWorkers = 1
	}
	return m, nil
}

// Reset clears the KV cache.
func (m *Model) Reset() {
	for _, L := range m.Layers {
		L.kcache = L.kcache[:0]
		L.vcache = L.vcache[:0]
	}
}

// matvec computes out[r] = dot(W[r], x) for every row, in parallel.
func (m *Model) matvec(W *Tensor, x, out []float32) {
	rows := W.Rows()
	if W.Cols() != len(x) {
		panic(fmt.Sprintf("shape mismatch %s %v vs %d", W.Name, W.Shape, len(x)))
	}
	nw := m.nWorkers
	if rows < 256 || nw == 1 {
		for r := 0; r < rows; r++ {
			out[r] = W.RowDot(r, x)
		}
		return
	}
	var wg sync.WaitGroup
	chunk := (rows + nw - 1) / nw
	for w := 0; w < nw; w++ {
		a, b := w*chunk, (w+1)*chunk
		if b > rows {
			b = rows
		}
		if a >= b {
			break
		}
		wg.Add(1)
		go func(a, b int) {
			defer wg.Done()
			for r := a; r < b; r++ {
				out[r] = W.RowDot(r, x)
			}
		}(a, b)
	}
	wg.Wait()
}

func (m *Model) rmsnorm(x []float32, w *Tensor, out []float32) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1.0 / math.Sqrt(ss/float64(len(x))+m.Cfg.RMSNormEps))
	for i, v := range x {
		out[i] = w.At(i) * (v * inv)
	}
}

func (m *Model) rope(vec []float32, nHeads, pos int) {
	d := m.Cfg.HeadDim
	half := d / 2
	for i := 0; i < half; i++ {
		ang := float64(pos) * m.invFreq[i]
		c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
		for h := 0; h < nHeads; h++ {
			b := h * d
			x1, x2 := vec[b+i], vec[b+i+half]
			vec[b+i] = x1*c - x2*s
			vec[b+i+half] = x2*c + x1*s
		}
	}
}

func addBias(v []float32, b *Tensor) {
	if b == nil {
		return
	}
	for i := range v {
		v[i] += b.At(i)
	}
}

// ValuesPerToken estimates how many values one forward pass records
// (excluding the attention scores, which grow with the context).
func (m *Model) ValuesPerToken() int {
	c := m.Cfg
	q, kv := c.NumHeads*c.HeadDim, c.NumKVHeads*c.HeadDim
	per := c.HiddenSize*2 + q*2 + kv*2 + c.HiddenSize*2 + c.IntermediateSize*3
	return c.HiddenSize + c.NumLayers*per + c.HiddenSize + m.LMHead.Rows()
}

func silu(x float32) float32 { return x / (1 + float32(math.Exp(float64(-x)))) }

// Forward runs one token at position pos (which must equal the current
// cache length) and returns the logits. If tr is non-nil every
// intermediate result is recorded into it.
func (m *Model) Forward(token, pos int, tr *Trace) []float32 {
	c := m.Cfg
	H, D := c.HiddenSize, c.HeadDim
	nh, nkv := c.NumHeads, c.NumKVHeads
	qDim, kvDim := nh*D, nkv*D
	grp := nh / nkv

	x := make([]float32, H)
	m.Embed.Row(token, x)
	tr.record(OpEmbed, -1, x)
	if tr != nil {
		tr.Hidden = append(tr.Hidden, append([]float32(nil), x...))
	}

	xn := make([]float32, H)
	q := make([]float32, qDim)
	k := make([]float32, kvDim)
	v := make([]float32, kvDim)
	att := make([]float32, qDim)
	o := make([]float32, H)
	g := make([]float32, c.IntermediateSize)
	u := make([]float32, c.IntermediateSize)
	dn := make([]float32, H)
	scale := float32(1 / math.Sqrt(float64(D)))
	T := pos + 1

	for li, L := range m.Layers {
		m.rmsnorm(x, L.AttnNorm, xn)
		tr.record(OpAttnNorm, li, xn)

		m.matvec(L.Q, xn, q)
		addBias(q, L.QB)
		tr.record(OpQ, li, q)
		m.matvec(L.K, xn, k)
		addBias(k, L.KB)
		tr.record(OpK, li, k)
		m.matvec(L.V, xn, v)
		addBias(v, L.VB)
		tr.record(OpV, li, v)

		m.rope(q, nh, pos)
		m.rope(k, nkv, pos)
		L.kcache = append(L.kcache[:pos*kvDim], k...)
		L.vcache = append(L.vcache[:pos*kvDim], v...)

		// attention scores: one dot product per (head, past position)
		scores := tr.begin(OpScore, li, nh*T)
		if scores == nil {
			scores = make([]float32, nh*T)
		}
		probs := make([]float32, nh*T)
		avg := make([]float32, T)
		for h := 0; h < nh; h++ {
			qh := q[h*D : (h+1)*D]
			kh := (h / grp) * D
			mx := float32(math.Inf(-1))
			for t := 0; t < T; t++ {
				kt := L.kcache[t*kvDim+kh : t*kvDim+kh+D]
				var s float32
				for i := 0; i < D; i++ {
					s += qh[i] * kt[i]
				}
				s *= scale
				scores[h*T+t] = s
				if s > mx {
					mx = s
				}
			}
			var sum float64
			for t := 0; t < T; t++ {
				e := math.Exp(float64(scores[h*T+t] - mx))
				probs[h*T+t] = float32(e)
				sum += e
			}
			for t := 0; t < T; t++ {
				probs[h*T+t] = float32(float64(probs[h*T+t]) / sum)
				avg[t] += probs[h*T+t] / float32(nh)
			}
		}
		if tr != nil {
			tr.Attn = append(tr.Attn, avg)
		}
		// weighted mix of values
		for h := 0; h < nh; h++ {
			kh := (h / grp) * D
			for i := 0; i < D; i++ {
				var s float32
				for t := 0; t < T; t++ {
					s += probs[h*T+t] * L.vcache[t*kvDim+kh+i]
				}
				att[h*D+i] = s
			}
		}
		tr.record(OpMix, li, att)

		m.matvec(L.O, att, o)
		addBias(o, L.OB)
		tr.record(OpO, li, o)
		for i := range x {
			x[i] += o[i]
		}

		m.rmsnorm(x, L.FFNNorm, xn)
		tr.record(OpFFNNorm, li, xn)
		m.matvec(L.Gate, xn, g)
		addBias(g, L.GateB)
		tr.record(OpGate, li, g)
		m.matvec(L.Up, xn, u)
		addBias(u, L.UpB)
		tr.record(OpUp, li, u)
		for i := range g {
			g[i] = silu(g[i]) * u[i]
		}
		tr.record(OpAct, li, g)
		m.matvec(L.Down, g, dn)
		addBias(dn, L.DownB)
		tr.record(OpDown, li, dn)
		for i := range x {
			x[i] += dn[i]
		}
		if tr != nil {
			tr.Hidden = append(tr.Hidden, append([]float32(nil), x...))
		}
	}
	m.rmsnorm(x, m.Norm, xn)
	tr.record(OpFinalNorm, -1, xn)
	logits := make([]float32, m.LMHead.Rows())
	m.matvec(m.LMHead, xn, logits)
	tr.record(OpHead, -1, logits)
	return logits
}
