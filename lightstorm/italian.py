"""#06: ιταλική Wikipedia ως νέα γλώσσα, με τα ΙΔΙΑ merges του corpus_r3 (ο tokenizer δεν αλλάζει: μετράμε πόσο
εύκολα μαθαίνει μια γλώσσα που δεν είδε ποτέ, και τα ιταλικά σπάνε σε περισσότερα tokens για A και B εξίσου).
Split ανά άρθρο με το is_val της wiki.py. Έξοδος: OUT/train.bin, OUT/val.bin (gitignored, ΠΟΤΕ στο GitHub) και
OUT/it_manifest.json (μόνο μετρήσεις και hashes).

    python3 -m lightstorm.italian --parquet corpus_wiki/parquet_it --model corpus_wiki/round2c/merges.json \\
        --out corpus_it --cap 20000000 --val-cap 500000
Τα parquet: HF wikimedia/wikipedia, 20231101.it (στήλες id, text).
"""
import argparse
import glob
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

from .data import md5
from .wiki import is_val
from tokenizer import BYTE_TOKENS, Tokenizer

_tok = None


def _init(model):
    global _tok
    _tok = Tokenizer.load(model)


def _encode(text):
    return np.array(_tok.encode(text + "\n\n"), dtype=np.uint16)


def docs(folder):
    for f in sorted(glob.glob(os.path.join(folder, "*.parquet"))):
        for batch in pq.ParquetFile(f).iter_batches(columns=["id", "text"], batch_size=2048):
            yield from zip(batch.column("id").to_pylist(), batch.column("text").to_pylist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--model", required=True, help="τα merges του corpus_r3 (Γύρος 2γ)")
    ap.add_argument("--out", default="corpus_it")
    ap.add_argument("--cap", type=int, default=20_000_000)
    ap.add_argument("--val-cap", type=int, default=500_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = {"docs": 0, "chars": 0, "train_tokens": 0, "val_tokens": 0, "byte_tokens": 0}
    val, t0, buf = [], time.time(), []
    with Pool(a.workers, _init, (a.model,)) as pool, open(os.path.join(a.out, "train.bin"), "wb") as ft:
        def flush():
            for (key, text), ids in zip(buf, pool.map(_encode, [t for _, t in buf], chunksize=32)):
                st["docs"] += 1
                st["chars"] += len(text)
                st["byte_tokens"] += int((ids < len(BYTE_TOKENS)).sum())
                if is_val(key):
                    if st["val_tokens"] < a.val_cap:
                        val.append(ids)
                        st["val_tokens"] += len(ids)
                elif st["train_tokens"] < a.cap:
                    ids.tofile(ft)
                    st["train_tokens"] += len(ids)
            buf.clear()
        for item in docs(a.parquet):
            if not item[1].strip():
                continue
            buf.append(item)
            if len(buf) == 2048:
                flush()
                print(f"{st['docs']:,} άρθρα · {st['train_tokens']:,} train · {st['val_tokens']:,} val · "
                      f"{time.time() - t0:.0f}s", flush=True)
                if st["train_tokens"] >= a.cap and st["val_tokens"] >= a.val_cap:
                    break
        if buf:
            flush()
    v = np.concatenate(val)[:a.val_cap]
    v.tofile(os.path.join(a.out, "val.bin"))
    st["val_tokens"] = int(len(v))
    st["tokens_per_char"] = round((st["train_tokens"] + st["val_tokens"]) / max(1, st["chars"]), 4)
    st.update({"merges_md5": md5(a.model), "train_md5": md5(os.path.join(a.out, "train.bin")),
               "val_md5": md5(os.path.join(a.out, "val.bin"))})
    json.dump(st, open(os.path.join(a.out, "it_manifest.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
