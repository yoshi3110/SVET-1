# Third-party notices

SVET-1 has **no third-party code dependencies**. It is built only with the Go
standard library, and the web page uses no external libraries or fonts.

## 1. Included in every binary

### Go standard library and runtime
Compiled into the executable. BSD 3-Clause License, Copyright 2009 The Go Authors.
Full text: [`licenses/Go-BSD-3-Clause.txt`](licenses/Go-BSD-3-Clause.txt)

## 2. Independent re-implementations (acknowledgements)

The following projects define algorithms and file formats that SVET-1 reads.
SVET-1 contains its own Go implementations written to reproduce their observable
behaviour so that it can load the same model files; **no source code from these
projects is included**. They are credited here, and their licenses are noted,
out of respect and as a conservative measure.

| Project | What SVET-1 re-implements | License |
|---|---|---|
| [SentencePiece](https://github.com/google/sentencepiece) (Google) | `tokenizer.model` format, normalizer, Unigram / BPE encoding (`tokenizer.go`) | Apache-2.0 ([`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt)) |
| [darts-clone](https://github.com/s-yata/darts-clone) (Susumu Yata) | reading the double-array trie inside SentencePiece's normalization charsmap (`tokenizer.go`) | BSD-2-Clause |
| [Hugging Face tokenizers](https://github.com/huggingface/tokenizers) | `tokenizer.json` byte-level BPE, pre-tokenizers (`hftok.go`, `regex.go`) | Apache-2.0 ([`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt)) |
| [GPT-2](https://github.com/openai/gpt-2) (OpenAI) | the byte-to-unicode mapping table used by byte-level BPE (`hftok.go`) | Modified MIT |
| [Hugging Face transformers](https://github.com/huggingface/transformers) | used only as the reference for checking numerical results (not distributed) | Apache-2.0 |

## 3. Model weights (not included)

No model weights are stored in this repository or in release archives. The
application downloads them on the user's request from Hugging Face into the
`model` folder. Each model has its own license, which applies to the downloaded
files:

| Model | License |
|---|---|
| [sbintuitions/sarashina2.2-0.5b-instruct-v0.1](https://huggingface.co/sbintuitions/sarashina2.2-0.5b-instruct-v0.1) | MIT |
| [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | Apache-2.0 |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | Apache-2.0 |
| [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Apache-2.0 |

If you redistribute a package that includes model files, include that model's
license and notices with it.

## 4. Test data

`tests/` contains a few sentences from 夏目漱石『吾輩は猫である』 (Natsume Sōseki,
1905), which is in the public domain. All other test sentences were written for
this project.
