# Tests

These scripts check SVET-1 against the reference Python libraries. They are not
needed to build or use the app.

```sh
pip install sentencepiece tokenizers transformers torch safetensors numpy
go build -o svet-test .          # from the repository root (svet-test.exe on Windows)
python tests/test_sentencepiece.py   # tokenizer.model vs. sentencepiece
python tests/test_hf_tokenizer.py    # tokenizer.json vs. Hugging Face tokenizers
python tests/test_model.py           # forward pass vs. transformers (Llama / Qwen2)
```

Each script exits with a non-zero status on any mismatch. Set `SVET_BIN` to use
a binary at another path.
