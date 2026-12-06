"""#06: γλώσσες στη σειρά. Το μοντέλο ξέρει τη Γ1 (Φάση 1 = train.py --sources <Γ1> --train-frac 0 --epochs 1)
και μαθαίνει μόνο τη Γ2 (Φάση 2, εδώ). Κανόνες: METRICS.md «#06 Γλώσσες στη σειρά» (γράφτηκε πριν τρέξει).

Φάση 2: ΟΛΟ το μοντέλο εκπαιδεύσιμο, σταθερό lr 1e-4 (= τελικό lr Φάσης 1), ίδιο loss με τη Φάση 1 (μαζί το lb του A).
Στο B τα κλειδιά συνεχίζουν το som_step με τα τελικά σ, η της Φάσης 1 (0,7 / 0,01): ο χάρτης προσαρμόζεται μόνος του,
χωρίς spatial loss. --perm-seed: τεστ ανακατέματος (Ε3), οι θέσεις των ειδικών του B ανακατεύονται πριν τη Φάση 2.
Μέτρα στα --eval-at tokens: val Γ2 (val_new) και val Γ1 (val_old), ίδια μορφή με το finetune.json (g2dreport.delta).

    python -m lightstorm.seqlang [run] --ckpt R/el/s0/B/epoch1.pt --new wiki_en --old wiki_el --out R/el/s0/p2 --arm B \
        --corpus corpus_r3 --manifest r3_data_manifest.json --seed 0
    python -m lightstorm.seqlang report --root R --out summary_06.txt
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

from .finetune import segments
from .g2dreport import delta
from .model import load_checkpoint
from .train import batches, evaluate, load_bin

MARKS = "0,2.5e5,5e5,1e6,2.5e6,5e6"


def run(a):
    if a.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m, ck = load_checkpoint(a.ckpt, device)
    if m.cfg.arm != "A":
        m.moe.eta = a.eta
        if a.perm_seed is not None:
            g = torch.Generator().manual_seed(a.perm_seed)
            m.moe.set_permutation(torch.randperm(m.cfg.side ** 2, generator=g))
    else:
        assert a.perm_seed is None, "το A δεν έχει θέσεις"
    seg = segments(a.manifest)
    train, val = load_bin(os.path.join(a.corpus, "train.bin")), load_bin(os.path.join(a.corpus, "val.bin"))
    assert max(s[1] for s in seg.values()) == len(train) and max(s[3] for s in seg.values()) == len(val), \
        "το corpus δεν ταιριάζει με το manifest"
    olds = a.old.split(",")
    old_val = torch.cat([val[seg[k][2]:seg[k][3]] for k in olds])
    old_train = [train[seg[k][0]:seg[k][1]] for k in olds] if a.mix_old else None
    if a.new_corpus:                       # νέα γλώσσα έξω από το corpus_r3 (π.χ. ιταλικά, lightstorm.italian)
        new_train = load_bin(os.path.join(a.new_corpus, "train.bin"))
        new_val = load_bin(os.path.join(a.new_corpus, "val.bin"))
    else:
        t0_, t1_, v0_, v1_ = seg[a.new]
        new_train, new_val = train[t0_:t1_].clone(), val[v0_:v1_]
    del train
    if a.new_unique:                       # σπάνια δεδομένα: μόνο τα πρώτα N tokens της νέας γλώσσας (επαναλαμβάνονται)
        assert a.new_unique <= len(new_train), f"η νέα γλώσσα έχει μόνο {len(new_train):,} tokens"
        new_train = new_train[:int(a.new_unique)].clone()

    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))
    tps = a.batch * m.cfg.ctx
    marks = sorted({math.ceil(float(t) / tps) for t in a.eval_at.split(",")})
    total = a.max_steps or marks[-1]
    hist = []

    def measure(step):
        r_new = evaluate(m, new_val, m.cfg.ctx, device, {})["val_loss"]
        r_old = evaluate(m, old_val, m.cfg.ctx, device, {})["val_loss"]
        hist.append({"step": step, "tokens": step * tps, "val_new": r_new, "val_old": r_old})
        print(f"{a.arm} βήμα {step:5d} · {step * tps:,} tok · Γ2 {r_new:.4f} · Γ1 {r_old:.4f}", flush=True)

    measure(0)
    m.train()
    trace = open(a.trace, "w", buffering=1) if a.trace else None     # μία γραμμή ανά βήμα: οι μπάρες του πιλότου
    t0 = time.time()
    for step, (x, y) in enumerate(mixed(new_train, old_train, m.cfg.ctx, a.batch, total, a.seed, a.mix_old), start=1):
        _, loss, _ = m(x.to(device), y.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if m.cfg.arm != "A":
            if a.sigma_pulse:              # παλμός σ (ιδέα σ_floor του IGCT): s0 → s1 εκθετικά στα πρώτα pulse_frac βήματα
                s0, s1 = a.sigma_pulse
                p = min(step / max(1, a.pulse_frac * total), 1.0)
                m.moe.sigma = s0 * (s1 / s0) ** p
            m.moe.som_step()
        if trace is not None:
            trace.write(f"{step}\t{loss.item():.4f}\n")
        if step in marks or step == total:
            measure(step)
            m.train()
    first, last = hist[0], hist[-1]
    info = {"new_unique": len(new_train), "mix_old": a.mix_old, "arm": a.arm, "base_arm": m.cfg.arm, "ckpt": a.ckpt, "new": a.new, "old": a.old, "lr": a.lr,
            "sigma": getattr(m.moe, "sigma", None), "eta": getattr(m.moe, "eta", None), "perm_seed": a.perm_seed, "sigma_pulse": a.sigma_pulse,
            "history": hist, "M": first["val_new"] - last["val_new"], "X": last["val_old"] - first["val_old"],
            "seconds": time.time() - t0}
    out = os.path.join(a.out, a.arm)
    os.makedirs(out, exist_ok=True)
    json.dump(info, open(os.path.join(out, "seqlang.json"), "w"), indent=1, ensure_ascii=False)
    if a.save:
        torch.save({"model": m.state_dict(), "cfg": m.cfg.__dict__, "sigma": info["sigma"]}, os.path.join(out, "p2.pt"))
    print(f"✅ {a.arm}: Μ {info['M']:+.4f} · Ξ {info['X']:+.4f} · {info['seconds']:.0f}s", flush=True)


def mixed(new, olds, ctx, batch, steps, seed, frac):
    """frac = 0: όπως το train.batches (μόνο νέα γλώσσα). frac > 0: σε κάθε batch round(frac·batch) παράθυρα από τις
    παλιές γλώσσες (ισόποσα ανά γλώσσα, κυκλικά), τα υπόλοιπα από τη νέα. Ίδια σειρά για A και B (ίδιο seed)."""
    if not frac:
        yield from batches(new, ctx, batch, steps, seed)
        return
    g = torch.Generator().manual_seed(seed)
    n_old = round(frac * batch)
    for step in range(steps):
        src = [olds[(step * n_old + i) % len(olds)] for i in range(n_old)] + [new] * (batch - n_old)
        start = [int(torch.randint(0, len(d) - ctx - 1, (1,), generator=g)) for d in src]
        yield (torch.stack([d[s:s + ctx] for d, s in zip(src, start)]),
               torch.stack([d[s + 1:s + ctx + 1] for d, s in zip(src, start)]))


# ---------- αναφορά ----------

def tokens_to(r, tau):
    """Tokens μέχρι val Γ2 ≤ τ: γραμμική παρεμβολή σε log(tokens) ανάμεσα στα σημεία μέτρησης· None αν δεν έφτασε."""
    h = r["history"]
    for p, q in zip(h, h[1:]):
        if q["val_new"] <= tau < p["val_new"] or q["val_new"] <= tau == p["val_new"]:
            lp, lq = math.log(max(p["tokens"], 1)), math.log(q["tokens"])
            f = (p["val_new"] - tau) / (p["val_new"] - q["val_new"])
            return math.exp(lp + f * (lq - lp)) if p["tokens"] else q["tokens"] * f
    return 0.0 if h[0]["val_new"] <= tau else None


def area(r):
    return float(np.mean([p["val_new"] for p in r["history"]]))


def scratch_at(phase1_json, tokens):
    """Καμπύλη «από το μηδέν»: history (tokens, val) της Φάσης 1 μιας μόνο γλώσσας, στα ίδια tokens."""
    h = json.load(open(phase1_json))["history"]
    t, v = np.array([p[0] for p in h], float), np.array([p[1] for p in h], float)
    return [float(np.interp(x, t, v)) if x >= t[0] else None for x in tokens]


def report(a):
    lines, verdict = [], {}
    for dr in sorted(glob.glob(os.path.join(a.root, "*"))):           # ένας φάκελος ανά κατεύθυνση, π.χ. el2en
        if not os.path.isdir(dr):
            continue
        name = os.path.basename(dr)
        rows = {}
        for sd in sorted(glob.glob(os.path.join(dr, "s*"))):
            try:
                rows[os.path.basename(sd)] = {os.path.basename(os.path.dirname(f)): json.load(open(f))
                                              for f in glob.glob(os.path.join(sd, "p2", "*", "seqlang.json"))}
                assert "A" in rows[os.path.basename(sd)]
            except (OSError, AssertionError):
                rows.pop(os.path.basename(sd), None)
                lines.append(f"{name}/{os.path.basename(sd)}: λείπει το A")
        if not rows:
            continue
        tau = float(np.mean([r["A"]["history"][-1]["val_new"] for r in rows.values()]))
        lines.append(f"\n== {name} · τ = {tau:.4f} (μέσο val Γ2 του A στο τέλος) · {len(rows)} seeds ==")
        for arm in a.arms.split(","):
            have = {s: r for s, r in rows.items() if arm in r}
            if not have:
                continue
            lines.append(f"-- {arm} έναντι A --")
            lines.append("seed | Τ_A | Τ_B | Τ_B/Τ_A | Ε_A | Ε_B | Ξ_A | Ξ_B | Δ | προέκτ.")
            e1 = e2 = 0
            ds = []
            for s, r in have.items():
                ta, tb = tokens_to(r["A"], tau), tokens_to(r[arm], tau)
                ratio = tb / ta if ta and tb is not None else None
                d, m_b, x_b, xa_at, extra = delta(r["A"], r[arm])
                ds.append(d)
                e1 += bool(d >= a.delta_min)
                e2 += bool(ratio is not None and ratio <= a.speed_max)
                fmt = lambda v: "—" if v is None else f"{v / 1e6:.2f}M"
                lines.append(f"{s} | {fmt(ta)} | {fmt(tb)} | {'—' if ratio is None else f'{ratio:.2f}'} | "
                             f"{area(r['A']):.4f} | {area(r[arm]):.4f} | {r['A']['X']:+.4f} | {r[arm]['X']:+.4f} | "
                             f"{d:+.4f} | {'ναι' if extra else ''}")
            n = len(have)
            need = math.ceil(n * a.share)
            verdict[f"{name}/{arm}"] = {"forget": bool(e1 >= need), "speed": bool(e2 >= need)}
            lines.append(f"ξέχασμα (Δ ≥ {a.delta_min}) {e1}/{n} → {'ΣΤΕΚΕΙ' if e1 >= need else 'ΔΕΝ ΣΤΕΚΕΙ'} · "
                         f"ταχύτητα (Τ_B/Τ_A ≤ {a.speed_max}) {e2}/{n} → {'ΣΤΕΚΕΙ' if e2 >= need else 'ΔΕΝ ΣΤΕΚΕΙ'}")
            lines.append(f"αναφορά: μέσο Δ {np.mean(ds):+.4f}, Δ>0 σε {sum(d > 0 for d in ds)}/{n}")
        opp = os.path.join(a.root, a.opposite.get(name, ""))
        for arm in ("A", "B"):
            p1 = sorted(glob.glob(os.path.join(opp, "s*", arm, "epoch1.json")))
            if not p1:
                continue
            marks = [p["tokens"] for p in next(iter(rows.values()))[arm]["history"]][1:]
            scr = np.array([scratch_at(f, marks) for f in p1], dtype=float)
            seq = np.array([[p["val_new"] for p in r[arm]["history"][1:]] for r in rows.values()])
            lines.append(f"μεταφορά {arm} (από το μηδέν − σειρά, ανά σημείο): " +
                         " · ".join(f"{t / 1e6:g}M {np.nanmean(scr[:, i]) - seq[:, i].mean():+.3f}"
                                    for i, t in enumerate(marks)))
        sh = sorted(glob.glob(os.path.join(dr, "s*", "p2", "B-perm", "seqlang.json")))
        if sh:
            lines.append("Ε3 ανακάτεμα (B-perm): " + " · ".join(
                f"{os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f))))} Ξ {json.load(open(f))['X']:+.4f} "
                f"Γ2 {json.load(open(f))['history'][-1]['val_new']:.4f}" for f in sh))
    lines.append(f"\nΕτυμηγορία: {json.dumps(verdict, ensure_ascii=False)}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")


def unique_needed(budgets, vals, target):
    """Πόσα μοναδικά tokens χρειάζεται για val ≤ target: παρεμβολή σε log(U). None αν δεν φτάνει ούτε στο μέγιστο."""
    u, v = np.log(np.array(budgets, float)), np.array(vals, float)
    if v[-1] > target:
        return None
    for i in range(len(u) - 1):
        if v[i + 1] <= target <= v[i] or (i == 0 and v[0] <= target):
            if v[i] <= target:
                return float(np.exp(u[i]))
            f = (v[i] - target) / (v[i] - v[i + 1])
            return float(np.exp(u[i] + f * (u[i + 1] - u[i])))
    return float(np.exp(u[-1]))


def report_b(a):
    """Μέρος Β (σπάνια δεδομένα): ROOT/s*/U<N>/{A,B}/seqlang.json. Οικονομία S = 1 − U_B*/U_max, όπου U_B* τα μοναδικά
    tokens που θέλει το B για να φτάσει το val νέας γλώσσας του A στο U_max."""
    lines, tally = [], {}
    for sd in sorted(glob.glob(os.path.join(a.root, "s*"))):
        cells = {}
        for f in glob.glob(os.path.join(sd, "U*", "*", "seqlang.json")):
            r = json.load(open(f))
            cells.setdefault(r["arm"], {})[r["new_unique"]] = r["history"][-1]
        if "A" not in cells:
            lines.append(f"{os.path.basename(sd)}: λείπει το A")
            continue
        target = cells["A"][max(cells["A"])]["val_new"]
        for arm in a.arms.split(","):
            if arm not in cells:
                continue
            bud = sorted(cells[arm])
            ub = unique_needed(bud, [cells[arm][u]["val_new"] for u in bud], target)
            save = None if ub is None else 1 - ub / max(bud)
            old_gap = cells[arm][max(bud)]["val_old"] - cells["A"][max(cells["A"])]["val_old"]
            st = tally.setdefault(arm, [0, 0, 0])
            st[0] += 1
            st[1] += bool(save is not None and save >= a.save_min)
            st[2] += bool(old_gap > a.delta_min)
            lines.append(f"{os.path.basename(sd)} {arm} · στόχος {target:.4f} · " +
                         " · ".join(f"U {u / 1e6:g}M A {cells['A'][u]['val_new']:.4f} {arm} {cells[arm][u]['val_new']:.4f}"
                                    for u in bud if u in cells["A"]) +
                         f" · S {'—' if save is None else f'{save:+.0%}'} · παλιές {arm}−A {old_gap:+.4f}")
    for arm, (n, wins, worse) in tally.items():
        need = math.ceil(n * a.share)
        lines.append(f"{arm}: οικονομία (S ≥ {a.save_min:.0%}) {wins}/{n} → "
                     f"{'ΣΤΕΚΕΙ' if wins >= need and not worse else 'ΔΕΝ ΣΤΕΚΕΙ'} · παλιές χειρότερες > {a.delta_min} σε {worse}/{n}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text + "\n")


def main():
    import sys
    is_report = len(sys.argv) > 1 and sys.argv[1] == "report"
    r = argparse.ArgumentParser(prog="seqlang [run]")
    r.add_argument("--trace", default=None, help="γραμμή ανά βήμα (μπάρες της ουράς)")
    r.add_argument("--ckpt", required=True)
    r.add_argument("--arm", required=True, help="φάκελος εξόδου: A, B ή B-perm")
    r.add_argument("--out", required=True)
    r.add_argument("--corpus", default="corpus_r3")
    r.add_argument("--manifest", required=True)
    r.add_argument("--new", required=True, help="Γ2: πηγή του manifest (π.χ. wiki_en) ή όνομα για --new-corpus (wiki_it)")
    r.add_argument("--new-corpus", default=None, help="φάκελος με train.bin/val.bin της νέας γλώσσας")
    r.add_argument("--new-unique", type=float, default=0, help="μόνο τα πρώτα N tokens της νέας γλώσσας")
    r.add_argument("--mix-old", type=float, default=0.0, help="μέρος κάθε batch από τις παλιές γλώσσες (Μέρος Β)")
    r.add_argument("--old", required=True, help="Γ1, π.χ. wiki_el")
    r.add_argument("--eval-at", default=MARKS)
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--eta", type=float, default=0.01, help="η του SOM στη Φάση 2 = τελικό της Φάσης 1")
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--perm-seed", type=int, default=None)
    r.add_argument("--sigma-pulse", type=float, nargs=2, default=None, metavar=("ΑΡΧΗ", "ΠΑΤΩΜΑ"),
                   help="μόνο B: το σ ξαναζεσταίνεται στην ΑΡΧΗ και πέφτει στο ΠΑΤΩΜΑ (π.χ. 1.25 0.85)")
    r.add_argument("--pulse-frac", type=float, default=0.2, help="σε τι μέρος της Φάσης 2 φτάνει το πάτωμα")
    r.add_argument("--save", action="store_true")
    r.add_argument("--deterministic", action="store_true")
    r.add_argument("--max-steps", type=int, default=0, help="μόνο για δοκιμές")
    p = argparse.ArgumentParser(prog="seqlang report")
    p.add_argument("--root", required=True, help="φάκελοι κατεύθυνσης (el2en, en2el) με s*/{A,B}/epoch1.json, s*/p2/*")
    p.add_argument("--out", default=None)
    p.add_argument("--delta-min", type=float, default=0.02)
    p.add_argument("--speed-max", type=float, default=0.9)
    p.add_argument("--share", type=float, default=5 / 6)
    p.add_argument("--save-min", type=float, default=0.10)
    p.add_argument("--part", choices=("A", "B"), default="A")
    p.add_argument("--arms", default="B,B-pulse", help="σκέλη που συγκρίνονται με το A")
    if is_report:
        a = p.parse_args(sys.argv[2:])
        a.opposite = {"el2en": "en2el", "en2el": "el2en"}
        (report if a.part == "A" else report_b)(a)
    else:
        argv = sys.argv[1:]
        run(r.parse_args(argv[1:] if argv[:1] == ["run"] else argv))


if __name__ == "__main__":
    main()
