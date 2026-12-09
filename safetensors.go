package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"unsafe"
)

// Tensor holds weights in their stored format (bf16 / f16 / f32).
// Values are converted to float32 only at the moment they are used.
type Tensor struct {
	Name  string
	DType string
	Shape []int
	u16   []uint16  // bf16 or f16
	f32   []float32 // f32
}

func (t *Tensor) Rows() int { return t.Shape[0] }
func (t *Tensor) Cols() int {
	if len(t.Shape) < 2 {
		return 1
	}
	return t.Shape[1]
}

func bf16ToF32(h uint16) float32 { return math.Float32frombits(uint32(h) << 16) }

func f16ToF32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := uint32(h>>10) & 0x1f
	man := uint32(h) & 0x3ff
	switch {
	case exp == 0:
		if man == 0 {
			return math.Float32frombits(sign << 31)
		}
		// subnormal
		e := uint32(127 - 15 + 1)
		for man&0x400 == 0 {
			man <<= 1
			e--
		}
		man &= 0x3ff
		return math.Float32frombits(sign<<31 | e<<23 | man<<13)
	case exp == 0x1f:
		return math.Float32frombits(sign<<31 | 0xff<<23 | man<<13)
	}
	return math.Float32frombits(sign<<31 | (exp+127-15)<<23 | man<<13)
}

// At returns element i as float32.
func (t *Tensor) At(i int) float32 {
	switch t.DType {
	case "BF16":
		return bf16ToF32(t.u16[i])
	case "F16":
		return f16ToF32(t.u16[i])
	}
	return t.f32[i]
}

// RowDot computes dot(row r of t, x).
func (t *Tensor) RowDot(r int, x []float32) float32 {
	n := len(x)
	off := r * n
	var s0, s1, s2, s3 float32
	switch t.DType {
	case "BF16":
		w := t.u16[off : off+n]
		i := 0
		for ; i+4 <= n; i += 4 {
			s0 += math.Float32frombits(uint32(w[i])<<16) * x[i]
			s1 += math.Float32frombits(uint32(w[i+1])<<16) * x[i+1]
			s2 += math.Float32frombits(uint32(w[i+2])<<16) * x[i+2]
			s3 += math.Float32frombits(uint32(w[i+3])<<16) * x[i+3]
		}
		for ; i < n; i++ {
			s0 += math.Float32frombits(uint32(w[i])<<16) * x[i]
		}
	case "F16":
		w := t.u16[off : off+n]
		for i := 0; i < n; i++ {
			s0 += f16ToF32(w[i]) * x[i]
		}
	default:
		w := t.f32[off : off+n]
		i := 0
		for ; i+4 <= n; i += 4 {
			s0 += w[i] * x[i]
			s1 += w[i+1] * x[i+1]
			s2 += w[i+2] * x[i+2]
			s3 += w[i+3] * x[i+3]
		}
		for ; i < n; i++ {
			s0 += w[i] * x[i]
		}
	}
	return (s0 + s1) + (s2 + s3)
}

// Row copies row r into dst as float32.
func (t *Tensor) Row(r int, dst []float32) {
	n := t.Cols()
	off := r * n
	for i := 0; i < n; i++ {
		dst[i] = t.At(off + i)
	}
}

// LoadSafetensors loads every *.safetensors file in dir.
func LoadSafetensors(dir string) (map[string]*Tensor, error) {
	files, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(files) == 0 {
		return nil, fmt.Errorf("safetensors ファイルが見つかりません: %s", dir)
	}
	out := map[string]*Tensor{}
	for _, f := range files {
		if err := loadOne(f, out); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func loadOne(path string, out map[string]*Tensor) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if len(data) < 8 {
		return fmt.Errorf("壊れたファイル: %s", path)
	}
	hlen := binary.LittleEndian.Uint64(data[:8])
	if 8+hlen > uint64(len(data)) {
		return fmt.Errorf("壊れたヘッダ: %s", path)
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+hlen], &hdr); err != nil {
		return err
	}
	body := data[8+hlen:]
	for name, raw := range hdr {
		if name == "__metadata__" {
			continue
		}
		var info struct {
			DType   string `json:"dtype"`
			Shape   []int  `json:"shape"`
			Offsets [2]int `json:"data_offsets"`
		}
		if err := json.Unmarshal(raw, &info); err != nil {
			return err
		}
		b := body[info.Offsets[0]:info.Offsets[1]]
		t := &Tensor{Name: name, DType: info.DType, Shape: info.Shape}
		switch info.DType {
		case "BF16", "F16":
			if len(b) > 0 {
				if uintptr(unsafe.Pointer(&b[0]))%2 == 0 {
					t.u16 = unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), len(b)/2)
				} else {
					t.u16 = make([]uint16, len(b)/2)
					for i := range t.u16 {
						t.u16[i] = binary.LittleEndian.Uint16(b[i*2:])
					}
				}
			}
		case "F32":
			if len(b) > 0 {
				// copy to guarantee 4-byte alignment
				t.f32 = make([]float32, len(b)/4)
				for i := range t.f32 {
					t.f32[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
				}
			}
		default:
			return fmt.Errorf("未対応の型 %s (%s)", info.DType, name)
		}
		out[name] = t
	}
	return nil
}
