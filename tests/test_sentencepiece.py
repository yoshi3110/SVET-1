"""Compare SVET-1's SentencePiece tokenizer with the official sentencepiece library."""
import os, json, random
import sentencepiece as spm
from common import run, corpus, write_lines, jsonl, WORK

lines, train = corpus()
write_lines(os.path.join(WORK, "corpus.txt"), train)
configs = {
    "uni_nfkc_bf": dict(model_type="unigram", normalization_rule_name="nmt_nfkc", byte_fallback=True, user_defined_symbols=["<|user|>", "丸の内"], split_digits=True),
    "uni_ident": dict(model_type="unigram", normalization_rule_name="identity", byte_fallback=False, add_dummy_prefix=False),
    "bpe_nfkc_bf": dict(model_type="bpe", normalization_rule_name="nmt_nfkc", byte_fallback=True),
    "uni_keepws": dict(model_type="unigram", normalization_rule_name="nfkc", byte_fallback=True, remove_extra_whitespaces=False),
}
tests = ["吾輩は猫である。", "  先頭と末尾の空白   ", "連続   する  空白", "ｶﾀｶﾅ と ＡＢＣ１２３", "未知の字：鬱龘𠮷😀", "①②③ ㈱ ㍻",
         "tab\tand\nnewline", "丸の内<|user|>テスト", "", " ", "English Only", "ファミコン！？　全角スペース", "ﾊﾟﾋﾟﾌﾟﾍﾟﾎﾟ", "é composed"] + lines
random.seed(2)
for _ in range(200):
    l = random.choice(lines); a = random.randint(0, len(l)); b = random.randint(a, len(l))
    tests.append(l[a:b] + random.choice(["", "  ", " ", "😀", "ﾃｽﾄ"]))
bad = total = 0
os.environ["SVET_PLAIN"] = "1"
for name, cfg in configs.items():
    prefix = os.path.join(WORK, name)
    spm.SentencePieceTrainer.train(input=os.path.join(WORK, "corpus.txt"), model_prefix=prefix, vocab_size=700, hard_vocab_limit=False,
                                   character_coverage=0.9995, minloglevel=2, **cfg)
    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    out = run(["-toktest", prefix + ".model"], jsonl(tests)).strip("\n").split("\n")
    nb = 0
    for t, o in zip(tests, out):
        ids = o.split("\t")[0]
        ids = [int(x) for x in ids.split()] if ids else []
        total += 1
        if ids != sp.encode(t):
            nb += 1
            if nb <= 3: print(name, "MISMATCH", repr(t), ids, sp.encode(t))
    bad += nb
    print(f"{name:12s} mismatches {nb}/{len(tests)}")
print("TOTAL", total, "BAD", bad)
raise SystemExit(1 if bad else 0)
