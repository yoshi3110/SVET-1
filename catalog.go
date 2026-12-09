package main

import (
	"path"
	"strings"
)

// CatalogEntry describes a model that can be downloaded from the UI.
// Only models this engine can run (Llama / Qwen2 architecture, SentencePiece
// or byte-level BPE tokenizer) belong here.
type CatalogEntry struct {
	ID            string   `json:"id"`
	Repo          string   `json:"repo"`
	Name          string   `json:"name"`
	Langs         []string `json:"langs"`     // languages the model is good at
	Recommend     []string `json:"recommend"` // UI languages for which this is the recommended model
	Params        string   `json:"params"`
	SizeMB        int      `json:"sizeMB"`
	License       string   `json:"license"`
	Files         []string `json:"-"`
	Optional      []string `json:"-"`
	DefaultSystem string   `json:"defaultSystem"`
}

var Catalog = []CatalogEntry{
	{
		ID: "sarashina2.2-0.5b-instruct-v0.1", Repo: "sbintuitions/sarashina2.2-0.5b-instruct-v0.1",
		Name: "Sarashina2.2 0.5B Instruct", Langs: []string{"ja", "en"}, Recommend: []string{"ja"},
		Params: "0.8B", SizeMB: 1590, License: "MIT",
		Files:    []string{"config.json", "tokenizer.model", "tokenizer_config.json", "model-00001-of-00001.safetensors"},
		Optional: []string{"generation_config.json", "special_tokens_map.json", "LICENSE", "README.md"},
	},
	{
		ID: "SmolLM2-360M-Instruct", Repo: "HuggingFaceTB/SmolLM2-360M-Instruct",
		Name: "SmolLM2 360M Instruct", Langs: []string{"en"}, Recommend: []string{"en"},
		Params: "0.36B", SizeMB: 724, License: "Apache-2.0",
		Files:         []string{"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"},
		Optional:      []string{"generation_config.json", "special_tokens_map.json", "README.md"},
		DefaultSystem: "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
	},
	{
		ID: "SmolLM2-135M-Instruct", Repo: "HuggingFaceTB/SmolLM2-135M-Instruct",
		Name: "SmolLM2 135M Instruct", Langs: []string{"en"}, Recommend: []string{},
		Params: "0.135B", SizeMB: 269, License: "Apache-2.0",
		Files:         []string{"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"},
		Optional:      []string{"generation_config.json", "special_tokens_map.json", "README.md"},
		DefaultSystem: "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
	},
	{
		ID: "Qwen2.5-0.5B-Instruct", Repo: "Qwen/Qwen2.5-0.5B-Instruct",
		Name: "Qwen2.5 0.5B Instruct", Langs: []string{"zh", "en", "ko", "ja", "fr", "es", "de", "ru", "multi"},
		Recommend: []string{"zh", "ko", "multi"},
		Params:    "0.5B", SizeMB: 988, License: "Apache-2.0",
		Files:         []string{"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"},
		Optional:      []string{"generation_config.json", "LICENSE", "README.md"},
		DefaultSystem: "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
	},
}

func catalogByID(id string) *CatalogEntry {
	for i := range Catalog {
		if Catalog[i].ID == id {
			return &Catalog[i]
		}
	}
	return nil
}

// catalogForFolder finds the catalog entry a model folder came from.
func catalogForFolder(folder string) *CatalogEntry {
	for i := range Catalog {
		if strings.EqualFold(Catalog[i].ID, folder) || strings.EqualFold(path.Base(Catalog[i].Repo), folder) {
			return &Catalog[i]
		}
	}
	return nil
}
