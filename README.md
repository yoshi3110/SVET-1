# СВЕТ-1 (SVET-1) — an LLM inference engine you can see and hear

[日本語版 README](README.ja.md)

> **About the Russian text on the panel**
> The look of SVET-1 is modelled on the Soviet **BESM-6** (БЭСМ-6) computer, so the
> panel labels are written in Russian (Cyrillic), as on Soviet machines. "СВЕТ" means
> "light". Every label also has a description in your UI language next to it, and the
> table in [Reading the panel](#reading-the-panel) explains each section.

SVET-1 runs a small language model on your CPU and turns **every value it computes**
into light and sound, in the spirit of old computers such as the BESM-6 whose
front-panel lamps leaked what the machine was doing.

Nothing on the panel is decorative animation: each lamp and each audio sample comes
from a number the engine actually produced while generating the next token.

- **One computed value = one audio sample.** A 0.5B-parameter model produces about
  640,000 values per token, so at 44.1 kHz one token takes about 14 seconds
  (2–64× speed-up available).
- **Self-contained.** One executable plus a `web` folder; no installation, no Python,
  no GPU. The whole folder can be moved to another PC or a USB stick.
- **Multilingual UI** (日本語 / English / 简体中文) with a recommended model for each language.
- **Recording** of the panel and sound to WebM, ready for video sites.

## Quick start

1. Download the archive for your OS from [Releases](https://github.com/yoshi3110/SVET-1/releases) and unpack it.
2. Run `SVET-1.exe` (Windows) or `./SVET-1` (Linux/macOS). A console window opens and
   your browser shows the panel.
   - Windows may warn that the app is unrecognized because it is not signed:
     choose "More info" → "Run anyway".
   - macOS blocks unsigned downloads: right-click `SVET-1` → Open, or run
     `xattr -d com.apple.quarantine SVET-1` once.
3. Pick a model under **Model** and press **Download**. It is saved into the `model` folder.
4. Type a prompt and press **Start**. Close the console window to quit.

## Recommended models

| UI language | Model | Size | License |
|---|---|---|---|
| 日本語 | [Sarashina2.2 0.5B Instruct](https://huggingface.co/sbintuitions/sarashina2.2-0.5b-instruct-v0.1) | 1.6 GB | MIT |
| English | [SmolLM2 360M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | 0.7 GB | Apache-2.0 |
| English (tiny) | [SmolLM2 135M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | 0.3 GB | Apache-2.0 |
| 中文 and others | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 1.0 GB | Apache-2.0 |

Other models can be placed by hand in `model/<name>/` if they are:
- architecture `llama`, `qwen2` or `mistral` (`config.json`),
- weights in `*.safetensors` (bf16 / f16 / f32),
- tokenizer `tokenizer.model` (SentencePiece) or `tokenizer.json` (byte-level BPE).

Chat formats are detected from the tokenizer (ChatML `<|im_start|>…` or Sarashina
`<|user|>…`); otherwise use "Continue text" mode.

## Reading the panel

| Section | Meaning |
|---|---|
| СЛОЙ | the layer being computed |
| ОПЕРАЦИЯ | the operation (embedding, norms, Q/K/V, attention scores and mix, output projection, FFN gate/up/act/down, vocabulary logits) |
| АДРЕС | index of the output being produced, in binary |
| РЕГИСТР | float16 bits of the latest value (brightness = share of time the bit was 1) |
| ОЗУ | the current operation's outputs, one lamp per value (long ones are compressed) |
| ПОТОК | residual stream after each layer |
| ВНИМАНИЕ | attention over the last 32 tokens |
| ПРОГНОЗ | next-token candidates and probabilities |
| ЛЕНТА | token ids punched as holes, and the text read and written |

**Sound** mixes three voices: a raw bit of each value (1-bit audio), the raw values as
a waveform, and a 4-voice chiptune whose pitches are derived from the values
(attention → pulse 1, FFN → pulse 2, layer depth → triangle bass, vocabulary → noise,
token decided → bell).

## System requirements

| | Minimum | Recommended |
|---|---|---|
| CPU | 2 cores | 4+ cores (for recording or high speed) |
| Memory | 4 GB | 8 GB |
| Disk | 2 GB free | plus space for recordings |
| Browser | Chrome / Edge (Firefox and Safari mostly work) | |

## Building from source

Requires Go 1.22 or newer. There are no other dependencies.

```sh
git clone https://github.com/yoshi3110/SVET-1.git
cd SVET-1
go build -o SVET-1 .             # current OS
./build.sh                       # release folders and zips for Windows/Linux/macOS in dist/
```

Command-line options: `-port 8765`, `-nobrowser`, `-dir <folder>`.

The page (`web/`) is plain HTML/JavaScript and can be edited without rebuilding:
if a `web` folder sits next to the executable it is used instead of the built-in copy.
UI strings live in `web/i18n.js`; adding a language means adding one block there.

## How it works

- `model.go` — a plain Llama/Qwen2 forward pass in Go (RMSNorm, RoPE, grouped-query
  attention, SwiGLU) that records every intermediate result in order.
- `tokenizer.go` — SentencePiece `tokenizer.model` reader (Unigram/BPE, normalization
  charsmap, byte fallback).
- `hftok.go`, `regex.go` — `tokenizer.json` byte-level BPE with a small backtracking
  regex engine for the pre-tokenizer patterns.
- `gen.go` — sampling and the binary frame format sent to the page.
- `web/app.js` — panel rendering (Canvas) and sound synthesis (Web Audio), driven by
  the audio clock.

Numerical results match Hugging Face transformers to a relative error of about 3×10⁻⁶,
and tokenization matches sentencepiece / tokenizers exactly on the test sets in `tests/`.

## License

Copyright (c) 2026 Yoshi3110 (LaboNijidra)

MIT — see [LICENSE](LICENSE). Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Model weights are not part of this project; each downloaded model has its own license.
