package main

import (
	"encoding/json"
	"os"
	"path/filepath"
)

// ChatFormat says how a conversation is turned into tokens for a model.
type ChatFormat struct {
	Kind          string `json:"kind"` // "sarashina", "chatml" or "none"
	DefaultSystem string `json:"defaultSystem"`
	stops         map[int]bool
}

// DetectChat picks the prompt format from the tokens the tokenizer knows.
func DetectChat(tk Tok, dir string, cfg Config, entry *CatalogEntry) *ChatFormat {
	cf := &ChatFormat{Kind: "none", stops: map[int]bool{}}
	switch {
	case tk.ID("<|im_start|>") >= 0 && tk.ID("<|im_end|>") >= 0:
		cf.Kind = "chatml"
	case tk.ID("<|user|>") >= 0 && tk.ID("<|assistant|>") >= 0:
		cf.Kind = "sarashina"
	}
	if entry != nil {
		cf.DefaultSystem = entry.DefaultSystem
	}
	for _, s := range []string{"</s>", "<|im_end|>", "<|endoftext|>", "<|user|>", "<|im_start|>", "<|eot_id|>", "<end_of_turn>"} {
		if id := tk.ID(s); id >= 0 {
			cf.stops[id] = true
		}
	}
	addIDs := func(v any) {
		switch x := v.(type) {
		case float64:
			cf.stops[int(x)] = true
		case []any:
			for _, e := range x {
				if f, ok := e.(float64); ok {
					cf.stops[int(f)] = true
				}
			}
		}
	}
	addIDs(cfg.EosTokenID)
	if b, err := os.ReadFile(filepath.Join(dir, "generation_config.json")); err == nil {
		var g struct {
			Eos any `json:"eos_token_id"`
		}
		if json.Unmarshal(b, &g) == nil {
			addIDs(g.Eos)
		}
	}
	// SmolLM2's BOS is <|im_start|> and must not stop generation by config
	return cf
}

func (cf *ChatFormat) IsStop(id int) bool { return cf.stops[id] }

// Prompt builds the prompt text (special tokens are matched by the tokenizer).
func (cf *ChatFormat) Prompt(req GenRequest) string {
	if req.Mode == "raw" || cf.Kind == "none" {
		return req.Prompt
	}
	sys := req.System
	if sys == "" {
		sys = cf.DefaultSystem
	}
	switch cf.Kind {
	case "chatml":
		s := ""
		if sys != "" {
			s += "<|im_start|>system\n" + sys + "<|im_end|>\n"
		}
		return s + "<|im_start|>user\n" + req.Prompt + "<|im_end|>\n<|im_start|>assistant\n"
	case "sarashina":
		s := ""
		if sys != "" {
			s += "<|system|>" + sys + "</s>"
		}
		return s + "<|user|>" + req.Prompt + "</s><|assistant|>"
	}
	return req.Prompt
}
