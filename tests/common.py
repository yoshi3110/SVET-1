"""Shared helpers for the comparison tests. See tests/README.md."""
import os, subprocess, json, random, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("SVET_BIN", os.path.join(ROOT, "svet-test.exe" if os.name == "nt" else "svet-test"))
WORK = tempfile.mkdtemp(prefix="svet-test-")

def run(args, inp=None):
    return subprocess.run([BIN] + args, input=inp, capture_output=True, text=True, encoding="utf-8").stdout

def corpus():
    lines = [l for l in open(os.path.join(ROOT, "tests", "corpus.txt"), encoding="utf-8").read().split("\n") if l]
    random.seed(1)
    out = []
    for i in range(3000):
        out.append(" ".join(random.sample(lines, 2)) if i % 3 == 0 else random.choice(lines))
    return lines, out

def write_lines(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows))

def jsonl(strings):
    return "\n".join(json.dumps(s, ensure_ascii=False) for s in strings) + "\n"
