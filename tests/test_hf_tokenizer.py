"""Compare SVET-1's tokenizer.json (byte-level BPE) support with Hugging Face tokenizers."""
import os, json, random
from tokenizers import Tokenizer, Regex, models, pre_tokenizers, trainers, decoders
from common import run, corpus, jsonl, WORK

QWEN = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
CL100K = QWEN.replace(r"|\p{N}|", r"|\p{N}{1,3}|")
O200K = r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
split = lambda p: pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(p), behavior="isolated", invert=False), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
configs = {
    "qwen": split(QWEN), "cl100k": split(CL100K), "o200k": split(O200K),
    "smollm": pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)]),
    "gpt2prefix": pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=True),
}
lines, train = corpus()
extra = ["def foo(x):\n    return x**2  # comment\n\n\tindent", "multiple   spaces    and\ttabs\r\nCRLF\n\n\nend   ", "1234567890 3.14159 1,000,000",
         "ＡＢＣ　全角スペース　１２３", "x" * 50, "   leading", "trailing   ", "\n", " ", "", "a　b",
         "<|im_start|>user\nこんにちは<|im_end|>\n<|im_start|>assistant\n"]
train = train + extra * 50
random.seed(3)
tests = extra + lines
for _ in range(150):
    a = random.choice(lines + extra); b = random.choice(lines + extra); i = random.randint(0, len(a))
    tests.append(a[:i] + random.choice(["", " ", "  ", "\n", "123", "'s", "😀", "\t"]) + b[i // 2:])
bad = total = 0
for name, pre in configs.items():
    tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre; tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(train, trainers.BpeTrainer(vocab_size=1500, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    path = os.path.join(WORK, f"{name}.json"); tok.save(path)
    j = json.load(open(path, encoding="utf-8"))
    if j["model"]["merges"] and isinstance(j["model"]["merges"][0], list):
        j["model"]["merges"] = [" ".join(m) for m in j["model"]["merges"]]
    path2 = os.path.join(WORK, f"{name}_strmerges.json"); json.dump(j, open(path2, "w", encoding="utf-8"), ensure_ascii=False)
    for p in [path, path2]:
        out = run(["-toktest", p], jsonl(tests)).strip("\n").split("\n")
        nb = 0
        for t, o in zip(tests, out):
            ids = o.split("\t")[0]
            ids = [int(x) for x in ids.split()] if ids else []
            total += 1
            if ids != tok.encode(t).ids:
                nb += 1
                if nb <= 2: print(name, "MISMATCH", repr(t), ids[:12], tok.encode(t).ids[:12])
        bad += nb
        print(f"{name:10s} {os.path.basename(p):24s} mismatches {nb}/{len(tests)}")
print("TOTAL", total, "BAD", bad)
raise SystemExit(1 if bad else 0)
