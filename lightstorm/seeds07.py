"""#07: τι κάνει το seed να αλλάζει τη λήθη. Κανόνες: METRICS.md «#07» (γράφτηκαν πριν τρέξει τίποτα).

Μοντέλο «tiny» (128/4/4), χάρτης 4×4, k=5. Ίδιο σχήμα με το G2δ: Φάση 1 χωρίς UESP, Φάση 2 uesp_en 5M, A-όλοι / B-όλοι.
Δ = λήθη σε ίση μάθηση (delta_eq: όπως G2δ, χωρίς προέκταση).

    python -m lightstorm.seeds07 jobs --stage b1 --root runs_07 > jobs_b1.json
    python -m lightstorm.queue_runs --jobs jobs_b1.json --state runs_07/q_b1
    python -m lightstorm.seeds07 report --root runs_07 [--corpus corpus_r3 --manifest r3_data_manifest.json]

Φάκελοι: ROOT/<stage>/<tag>/{A,B}/epoch1.pt · ROOT/<stage>/<tag>/ft<o>/{A-all,B-all}/finetune.json (o = ft-seed).
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

from .g2dreport import curve

OLD_SRC = "wiki_el,wiki_en,greeklish,clean"
FT_LR = 2e-4                       # = 0,1 × lr Φάσης 1 του tiny (2e-3, κανόνας lr ∝ 1/πλάτος), όπως 1e-4 στο 7M
EVAL_AT = "0,0.5e6,1e6,1.5e6,2.5e6,3.5e6,5e6"
B1_SEEDS = list(range(12))
B4_SEEDS = list(range(12, 20))
B3_VALUES = list(range(1, 7))
N_PERM = 20
M7_SEEDS = list(range(9))
M7_LR = 1e-4
M3_PAIRS = ((0, 8), (0, 1))       # Β3 στο 7M: καλό seed 0 έναντι των δύο χειρότερων (Δ ≈ −0,002 / −0,003)
M3_FT = 0                         # μία σειρά finetune για όλα τα κελιά (SD σειράς 0,0019)
M3_MIN = 0.010                    # όριο κύριας επίδρασης (≈ 5× SD σειράς finetune)
# #08: Φάση 2 με δομή IGCT (τάξη 2 = uesp_en, stratified replay 1 παράθυρο ανά παλιά πηγή, WSD, παλμός σ στο B)
IG_ARMS = {   # όνομα σκέλους → (βάση A/B, επιπλέον ορίσματα finetune)
    "A-rep": ("A", ["--replay", "1"]),
    "B-rep": ("B", ["--replay", "1"]),
    "A-igct": ("A", ["--replay", "1", "--schedule", "wsd"]),
    "B-igctnp": ("B", ["--replay", "1", "--schedule", "wsd"]),
    "B-igct": ("B", ["--replay", "1", "--schedule", "wsd", "--sigma-pulse", "1.25", "0.85"]),
}
IG_MIN = 0.010                    # ≈ 5× SD σειράς finetune (0,0019)
M7_L4 = {0: 0.044, 1: -0.001, 2: 0.030, 3: 0.028, 4: 0.024, 5: 0.026, 6: 0.013, 7: 0.024, 8: -0.004}   # Δ του G2/G2δ (L4)


# ---------------------------------------------------------------- jobs

def _frac(manifest):
    src = {k: v for k, v in json.load(open(manifest))["sources"].items() if isinstance(v, dict) and "train_tokens" in v}
    return sum(src[k]["train_tokens"] for k in OLD_SRC.split(",")) / sum(v["train_tokens"] for v in src.values()) * (1 - 1e-9)


def p1(out, arm, seed, data_seed, key_seed, a, size="tiny"):
    frac = a.train_frac if a.train_frac else _frac(a.manifest)
    args = ["--epochs", "1", "--eval-every", "1000", "--vocab", "16384", "--corpus", a.corpus, "--manifest", a.manifest,
            "--deterministic", "--ckpt-every", "1000", "--size", size, "--side", "4", "--seed", str(seed),
            "--data-seed", str(data_seed), "--sources", OLD_SRC, "--train-frac", f"{frac:.9f}"]
    if key_seed is not None:
        args += ["--key-seed", str(key_seed)]
    return {"out": out, "arm": arm, "gb": a.gb, "args": args}


def p2(base, arm_dir, ft_seed, a):
    name = f"{arm_dir}-all"
    return {"out": os.path.join(base, f"ft{ft_seed}"), "arm": name, "gb": a.gb, "module": "lightstorm.finetune",
            "done": "finetune.json",
            "args": ["--ckpt", os.path.join(base, arm_dir, "epoch1.pt"), "--mode", "all", "--corpus", a.corpus,
                     "--manifest", a.manifest, "--new", "uesp_en", "--old", OLD_SRC, "--seed", str(ft_seed),
                     "--deterministic", "--lr", str(FT_LR), "--eval-at", EVAL_AT]}


def jobs(a):
    R, out = a.root, []
    if a.stage == "b0":
        base = f"{R}/b0/s99"
        out = [p1(base, arm, 99, 99, None, a) for arm in "AB"] + [p2(base, arm, 99, a) for arm in "AB"]
    elif a.stage in ("b1", "b4"):
        seeds = B1_SEEDS if a.stage == "b1" else B4_SEEDS
        out = [p1(f"{R}/{a.stage}/s{s}", arm, s, s, None, a) for s in seeds for arm in "AB"]
        out += [p2(f"{R}/{a.stage}/s{s}", arm, s, a) for s in seeds for arm in "AB"]
    elif a.stage == "b2":
        out = [p2(f"{R}/b1/s{s}", arm, o + s, a) for s in B1_SEEDS for o in (100, 200) for arm in "AB"]
    elif a.stage == "b3":
        # βάση: seed 0 / data 0 / key 0 / ft 0 (= b1/s0). Αλλάζει ένα κομμάτι τη φορά.
        for v in B3_VALUES:
            out.append(p1(f"{R}/b3/key{v}", "B", 0, 0, v, a))            # A δεν έχει χάρτη: το A του b1/s0
            for fam, (sd, dd) in (("w", (v, 0)), ("data", (0, v))):
                out += [p1(f"{R}/b3/{fam}{v}", arm, sd, dd, 0 if fam == "w" else None, a) for arm in "AB"]
        for v in B3_VALUES:
            out.append(p2(f"{R}/b3/key{v}", "B", 0, a))
            out += [p2(f"{R}/b3/{fam}{v}", arm, 0, a) for fam in ("w", "data") for arm in "AB"]
    elif a.stage == "m7":
        # σχέδιο v1 στο 7M (Πέτρος 07/12 14:14): checkpoints Φάσης 1 του G2/G2δ αντιγραμμένα στο ROOT/m7/s<s>/{A,B}/epoch1.pt,
        # 3 σειρές finetune ανά seed (s, 100+s, 200+s), όλα στο ίδιο 3060, lr 1e-4 όπως G2δ.
        out = [dict(p2(f"{R}/m7/s{s}", arm, o + s, a), args=p2(f"{R}/m7/s{s}", arm, o + s, a)["args"][:-4] + ["--lr", str(M7_LR), "--eval-at", EVAL_AT], gb=3.0)
               for s in M7_SEEDS for o in (0, 100, 200) for arm in "AB"]
    elif a.stage == "m7b3":
        # Β3 στο 7M (Πέτρος 07/12 22:58): πλήρες 2×2×2 {βάρη w, σειρά δεδομένων d, κλειδιά k} ανάμεσα σε καλό και κακό seed.
        # A δεν έχει κλειδιά: ένα A ανά (w, d). Πρώτα οι βάσεις (ίδιο seed σε όλα), για χρόνο και αναπαραγωγή.
        cells, acells = [], []
        for g, b in M3_PAIRS:
            for v in ((g, g, g), (b, b, b)):
                cells.append(v); acells.append(v[:2])
        for g, b in M3_PAIRS:
            for w in (g, b):
                for d in (g, b):
                    acells.append((w, d))
                    for k in (g, b):
                        cells.append((w, d, k))
        cells, acells = list(dict.fromkeys(cells)), list(dict.fromkeys(acells))
        ac = {f"{R}/m7b3/w{w}d{d}": (w, d) for w, d in acells}
        bc = {f"{R}/m7b3/w{w}d{d}k{k}": (w, d, k) for w, d, k in cells}
        p1s = [p1(o, "A", w, d, None, a, "7M") for o, (w, d) in ac.items()] + [p1(o, "B", w, d, k, a, "7M") for o, (w, d, k) in bc.items()]
        order = {(w, d, k): i for i, (w, d, k) in enumerate(cells)}
        p1s.sort(key=lambda j: order.get(tuple(int(x) for x in j["args"][j["args"].index("--seed") + 1:j["args"].index("--seed") + 4:2]) + ((int(j["args"][j["args"].index("--key-seed") + 1]),) if "--key-seed" in j["args"] else (int(j["args"][j["args"].index("--seed") + 1]),)), 99))
        for j in p1s:
            j["gb"] = 3.0
        m7ft = lambda base, arm: dict(p2(base, arm, M3_FT, a), gb=3.0, args=p2(base, arm, M3_FT, a)["args"][:-4] + ["--lr", str(M7_LR), "--eval-at", EVAL_AT])
        out = p1s + [m7ft(o, "A") for o in ac] + [m7ft(o, "B") for o in bc]
    elif a.stage == "m7igct":
        # #08 (Μέρος 1): ίδια checkpoints και ίδια σειρά finetune (ft-seed s) με το «σειρά s» του v1· μόνο η Φάση 2 αλλάζει.
        for s in M7_SEEDS:
            for name, (base, extra) in IG_ARMS.items():
                j = p2(f"{R}/m7/s{s}", base, s, a)
                j.update(arm=name, gb=3.0, args=j["args"][:-4] + ["--lr", str(M7_LR), "--eval-at", EVAL_AT] + extra)
                out.append(j)
    if a.phase != "all":                     # η ουρά δεν περιμένει τη Φάση 1: κάθε φάση σε δική της ουρά
        out = [j for j in out if bool(j.get("module")) == (a.phase == "2")]
    json.dump(out, sys.stdout, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- Δ

def _ft(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def d_of(a_dir, b_dir, o):
    """Δ για ζεύγος (A από a_dir, B από b_dir) με ft-seed o. None αν λείπει."""
    fa, fb = _ft(os.path.join(a_dir, f"ft{o}", "A-all", "finetune.json")), _ft(os.path.join(b_dir, f"ft{o}", "B-all", "finetune.json"))
    if fa is None or fb is None:
        return None
    return delta_eq(fa, fb)


def delta_eq(fa, fb):
    """Δ σε ίση μάθηση χωρίς προέκταση. Όποιο σκέλος έμαθε περισσότερο δίνει την καμπύλη· παρεμβάλλεται στο Μ του άλλου.
    Αν Μ_B ≤ Μ_A: Δ = Ξ_A@Μ_B − Ξ_B (όπως G2γ/G2δ). Αλλιώς: Δ = Ξ_A − Ξ_B@Μ_A. Θετικό = το B ξεχνά λιγότερο."""
    ma, xa = curve(fa)
    mb, xb = curve(fb)
    if mb[-1] <= ma[-1]:
        o = np.argsort(ma)
        return float(np.interp(mb[-1], ma[o], xa[o])) - float(xb[-1])
    o = np.argsort(mb)
    return float(xa[-1]) - float(np.interp(ma[-1], mb[o], xb[o]))


def t_one(x):
    """t-test ενός δείγματος, H1: μέσος > 0. Επιστρέφει (t, p μονόπλευρο)."""
    from scipy import stats
    r = stats.ttest_1samp(x, 0.0, alternative="greater")
    return float(r.statistic), float(r.pvalue)


def icc(groups):
    """ICC(1) από ANOVA ενός παράγοντα (ίσα n). Επιστρέφει (icc, F, p)."""
    from scipy import stats
    g = [np.asarray(x, float) for x in groups]
    k, n = len(g), len(g[0])
    grand = np.mean(np.concatenate(g))
    msb = n * sum((x.mean() - grand) ** 2 for x in g) / (k - 1)
    msw = sum(((x - x.mean()) ** 2).sum() for x in g) / (k * (n - 1))
    F = msb / msw if msw > 0 else math.inf
    return (msb - msw) / (msb + (n - 1) * msw), F, float(stats.f.sf(F, k - 1, k * (n - 1)))


# ---------------------------------------------------------------- υποψήφιοι (Β4)

def candidates(a_ck, b_ck, a_json, b_json, corpus, manifest, gold, device):
    """Υ1–Υ6 για ένα ζεύγος checkpoints Φάσης 1, και οι εκδοχές ανακατέματος των Υ2, Υ3 (20 μεταθέσεις)."""
    import torch
    from . import metrics
    from .finetune import routing, segments
    from .model import load_checkpoint
    from .train import load_bin
    from .traps import geometry_traps, homes
    seg = segments(manifest)
    train = load_bin(os.path.join(corpus, "train.bin"))
    val = load_bin(os.path.join(corpus, "val.bin"))
    old_val = torch.cat([val[seg[k][2]:seg[k][3]] for k in OLD_SRC.split(",")])
    out, ms = {}, {}
    for arm, ck in (("A", a_ck), ("B", b_ck)):
        m, _ = load_checkpoint(ck, device)
        ms[arm] = m
        w_new, _ = routing(m, train[seg["uesp_en"][0]:seg["uesp_en"][1]], 200_000, device)
        w_old = sum(routing(m, train[seg[k][0]:seg[k][1]], 200_000, device)[0] for k in OLD_SRC.split(","))
        wn, wo = (w_new / w_new.sum()).numpy(), (w_old / w_old.sum()).numpy()
        out[f"Y1_{arm}"] = float(wn @ wo / (np.linalg.norm(wn) * np.linalg.norm(wo)))
        out[f"Y4_{arm}"] = float(1 / (wn ** 2).sum())
        ex = m.moe.experts
        W = torch.cat([getattr(ex, p).detach().reshape(ex.w1.shape[0], -1) for p in ("w1", "b1", "w2", "b2")], 1).float()
        W = torch.nn.functional.normalize(W, dim=1)
        S = W @ W.T
        n = S.shape[0]
        out[f"Y6_{arm}"] = float((S.sum() - n) / (n * (n - 1)))
    for k in ("Y1", "Y4", "Y6"):
        out[k] = out[f"{k}_B"] - out[f"{k}_A"]
    out["Y5"] = json.load(open(b_json))["val_loss"] - json.load(open(a_json))["val_loss"]
    # Υ2: el↔en χωρίς ίδιο ειδικό (όπως traps), και με τις θέσεις ανακατεμένες
    home, side, _ = homes(b_ck, val, device)
    counts = np.bincount(train.numpy(), minlength=ms["B"].cfg.vocab)
    home = np.asarray(home)
    if sum(1 for g, e in gold if home[g] >= 0 and home[e] >= 0) < 10:       # σχεδόν κανένα ζευγάρι στο val
        out["Y2"], out["Y2_perm"] = float("nan"), [float("nan")] * N_PERM
        gold = None
    if gold is not None:
        out["Y2"] = geometry_traps(home, side, gold, counts)["ratio_no_same"]
        rng = np.random.default_rng(0)
        perm2 = []
        for _ in range(N_PERM):
            pi = rng.permutation(side ** 2)
            h = np.where(home >= 0, pi[np.clip(home, 0, None)], -1)
            perm2.append(geometry_traps(h, side, gold, counts)["ratio_no_same"])
        out["Y2_perm"] = perm2
    # Υ3: ομαλότητα κλειδιών (γείτονες στον σταυρό − μη γείτονες), και με τις θέσεις ανακατεμένες
    K = torch.nn.functional.normalize(ms["B"].moe.keys.float(), dim=1).cpu()
    cross = metrics.cross(side)

    def smooth(Kp):
        C = Kp @ Kp.T
        nb = torch.zeros_like(C, dtype=torch.bool)
        nb[torch.arange(len(C))[:, None], cross[:, 1:]] = True
        off = ~torch.eye(len(C), dtype=torch.bool)
        return float(C[nb].mean() - C[off & ~nb].mean())
    out["Y3"] = smooth(K)
    out["Y3_perm"] = [smooth(K[torch.from_numpy(np.random.default_rng(100 + i).permutation(len(K)))]) for i in range(N_PERM)]
    return out


PRED = {"Y1": -1, "Y2": 0, "Y3": +1, "Y4": +1, "Y5": 0, "Y6": +1}     # πρόσημο πρόβλεψης ρ(Υ, Δ)· 0 = μόνο |ρ|
TOPO = ("Y2", "Y3")


# ---------------------------------------------------------------- αναφορά

def report(a):
    from scipy import stats
    R, L = a.root, []
    say = L.append
    # Β1
    d1 = {s: d_of(f"{R}/b1/s{s}", f"{R}/b1/s{s}", s) for s in B1_SEEDS}
    ok = {s: d for s, d in d1.items() if d is not None}
    say("Β1 Δ ανά seed: " + " · ".join(f"s{s} {d:+.4f}" for s, d in ok.items()))
    if len(ok) < len(B1_SEEDS):
        say(f"Β1: λείπουν {sorted(set(B1_SEEDS) - set(ok))} → ΧΩΡΙΣ ΕΤΥΜΗΓΟΡΙΑ")
        return L
    t, p = t_one(list(ok.values()))
    gate = p < 0.05 and np.mean(list(ok.values())) > 0
    say(f"Β1 ΠΥΛΗ: μέσος {np.mean(list(ok.values())):+.4f} · t {t:.2f} · p {p:.4f} → {'ΠΕΡΝΑ' if gate else 'ΔΕΝ ΠΕΡΝΑ (σταματάμε)'}")
    if not gate:
        return L
    # Β2
    groups = {s: [d1[s]] + [d_of(f"{R}/b1/s{s}", f"{R}/b1/s{s}", o + s) for o in (100, 200)] for s in B1_SEEDS}
    if any(v is None for g in groups.values() for v in g):
        say("Β2: λείπουν runs → ΧΩΡΙΣ ΕΤΥΜΗΓΟΡΙΑ")
        return L
    for s, g in groups.items():
        say(f"Β2 s{s}: " + " / ".join(f"{v:+.4f}" for v in g) + f" · μέσος {np.mean(g):+.4f}")
    r, F, pF = icc(list(groups.values()))
    v2 = "ΣΤΕΚΕΙ" if r >= 0.5 and pF < 0.05 else ("ΔΕΝ ΣΤΕΚΕΙ" if r < 0.2 else "ΧΩΡΙΣ ΣΥΜΠΕΡΑΣΜΑ")
    say(f"Β2 ΧΑΡΑΚΤΗΡΑΣ: ICC {r:.3f} · F {F:.2f} · p {pF:.4f} → {v2}")
    best = max(B1_SEEDS, key=lambda s: d1[s])
    ranks = []
    for i in (1, 2):
        order = sorted(B1_SEEDS, key=lambda s: -groups[s][i])
        ranks.append(order.index(best) + 1)
    say(f"Β2 ΚΑΛΥΤΕΡΟ SEED s{best}: θέση στις νέες σειρές {ranks[0]} / {ranks[1]} → "
        f"{'ΣΤΕΚΕΙ' if max(ranks) <= 3 else 'ΔΕΝ ΣΤΕΚΕΙ (τύχη)'}")
    sd_within = float(np.mean([np.std(g, ddof=1) for g in groups.values()]))
    say(f"Β2 SD από τη σειρά finetune (μέσο εντός checkpoint): {sd_within:.4f}")
    if v2 == "ΔΕΝ ΣΤΕΚΕΙ":
        return L
    # Β3
    for fam in ("key", "w", "data"):
        ds = []
        for v in B3_VALUES:
            a_dir = f"{R}/b1/s0" if fam == "key" else f"{R}/b3/{fam}{v}"
            ds.append(d_of(a_dir, f"{R}/b3/{fam}{v}", 0))
        if any(x is None for x in ds):
            say(f"Β3 {fam}: λείπουν runs")
            continue
        ds = [d1[0]] + ds
        sd = float(np.std(ds, ddof=1))
        say(f"Β3 {fam}: Δ " + " / ".join(f"{x:+.4f}" for x in ds) + f" · SD {sd:.4f} ({sd / sd_within:.2f}× σειράς) → "
            f"{'ΜΕΤΡΑΕΙ' if sd >= 1.5 * sd_within else 'δεν μετράει'}")
    # Β4
    if not (a.corpus and os.path.exists(os.path.join(a.corpus, "train.bin"))):
        say("Β4: χωρίς corpus, παραλείπεται")
        return L
    import torch
    from .train import read_gold
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gold = read_gold(os.path.join(a.corpus, "gold_elen.tsv"))

    def cand(stage, s):
        b = f"{R}/{stage}/s{s}"
        f = os.path.join(b, "cand07.json")
        if not os.path.exists(f):
            c = candidates(f"{b}/A/epoch1.pt", f"{b}/B/epoch1.pt", f"{b}/A/epoch1.json", f"{b}/B/epoch1.json",
                           a.corpus, a.manifest, gold, dev)
            json.dump(c, open(f, "w"), indent=1)
        return json.load(open(f))
    C = {s: cand("b1", s) for s in B1_SEEDS}
    target = np.array([np.mean(groups[s]) for s in B1_SEEDS])
    passed = []
    for k, sign in PRED.items():
        x = np.array([C[s][k] for s in B1_SEEDS])
        rho = float(stats.spearmanr(x, target).correlation)
        okk = abs(rho) >= 0.7 and (sign == 0 or np.sign(rho) == sign)
        line = f"Β4 {k}: ρ {rho:+.3f}"
        if k in TOPO:
            pr = [abs(stats.spearmanr([C[s][f'{k}_perm'][i] for s in B1_SEEDS], target).correlation) for i in range(N_PERM)]
            line += f" · ανακάτεμα μέσο |ρ| {np.mean(pr):.3f}"
            okk = okk and np.mean(pr) < 0.3
        say(line + (" → ΠΕΡΝΑ στο holdout" if okk else ""))
        if okk:
            passed.append((abs(rho), k, rho))
    passed = sorted(passed, reverse=True)[:2]
    say("Β4 προς holdout: " + (", ".join(k for _, k, _ in passed) or "κανένας"))
    # holdout: προβλέψεις (γράφονται πριν τη Φάση 2 των b4) και ετυμηγορία
    for _, k, rho in passed:
        med = float(np.median([C[s][k] for s in B1_SEEDS]))
        hx = {}
        for s in B4_SEEDS:
            if os.path.exists(f"{R}/b4/s{s}/B/epoch1.pt"):
                hx[s] = cand("b4", s)[k]
        if hx:
            hi = {s: (v > med) == (rho > 0) for s, v in hx.items()}       # True = προβλέπει Δ πάνω από τη διάμεσο
            say(f"Β4 ΠΡΟΒΛΕΨΗ {k} (όριο {med:+.4f}): " + " · ".join(f"s{s} {'πάνω' if h else 'κάτω'}" for s, h in hi.items()))
            hd = {s: d_of(f"{R}/b4/s{s}", f"{R}/b4/s{s}", s) for s in hx}
            if all(v is not None for v in hd.values()) and len(hd) == len(B4_SEEDS):
                dmed = float(np.median(list(d1.values())))
                right = sum(hi[s] == (hd[s] > dmed) for s in hd)
                r4 = float(stats.spearmanr([hx[s] for s in hd], [hd[s] for s in hd]).correlation) * (1 if rho > 0 else -1)
                say(f"Β4 HOLDOUT {k}: ρ (με πρόσημο ανακάλυψης) {r4:+.3f} · σωστά {right}/{len(hd)} → "
                    f"{'ΣΤΕΚΕΙ' if r4 >= 0.6 and right >= 6 else 'ΔΕΝ ΣΤΕΚΕΙ'}")
    return L


def cand_m7(a):
    """Ε1α ΣΤΕΚΕΙ στο 7M → υποψήφιοι Υ1–Υ6 στα 9 checkpoints, κανόνες του Β4 (ανακάλυψη, χωρίς holdout)."""
    import torch
    from scipy import stats
    from .train import read_gold
    R, L = a.root, []
    say = L.append
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gold = read_gold(os.path.join(a.corpus, "gold_elen.tsv"))
    G = {s: [d_of(f"{R}/m7/s{s}", f"{R}/m7/s{s}", o + s) for o in (0, 100, 200)] for s in M7_SEEDS}
    target = np.array([np.mean(G[s]) for s in M7_SEEDS])
    C = {}
    for s in M7_SEEDS:
        b = f"{R}/m7/s{s}"
        f = os.path.join(b, "cand07.json")
        if not os.path.exists(f):
            json.dump(candidates(f"{b}/A/epoch1.pt", f"{b}/B/epoch1.pt", f"{b}/A/epoch1.json", f"{b}/B/epoch1.json",
                                 a.corpus, a.manifest, gold, dev), open(f, "w"), indent=1)
        C[s] = json.load(open(f))
    for k, sign in PRED.items():
        x = np.array([C[s][k] for s in M7_SEEDS])
        rho = float(stats.spearmanr(x, target).correlation)
        ok = abs(rho) >= 0.7 and (sign == 0 or np.sign(rho) == sign)
        line = f"m7 {k}: " + " ".join(f"{v:+.3f}" for v in x) + f" · ρ {rho:+.3f}"
        if k in TOPO:
            pr = [abs(stats.spearmanr([C[s][f"{k}_perm"][i] for s in M7_SEEDS], target).correlation) for i in range(N_PERM)]
            line += f" · ανακάτεμα μέσο |ρ| {np.nanmean(pr):.3f}"
            ok = ok and np.nanmean(pr) < 0.3
        say(line + (" → ΠΕΡΝΑ (ανακάλυψη)" if ok else ""))
    return L


def report_m7(a):
    """Σχέδιο v1 στο 7M. Κανόνες: METRICS.md «#07 v1 στο 7M»."""
    from scipy import stats
    R, L = a.root, []
    say = L.append
    G = {s: [d_of(f"{R}/m7/s{s}", f"{R}/m7/s{s}", o + s) for o in (0, 100, 200)] for s in M7_SEEDS}
    miss = [s for s, g in G.items() if any(v is None for v in g)]
    for s, g in G.items():
        say(f"m7 s{s}: " + " / ".join("—" if v is None else f"{v:+.4f}" for v in g) + f" · L4 {M7_L4[s]:+.3f}")
    if miss:
        say(f"m7: λείπουν runs στα seeds {miss} → ΧΩΡΙΣ ΕΤΥΜΗΓΟΡΙΑ")
        return L
    r, F, pF = icc(list(G.values()))
    v = "ΣΤΕΚΕΙ" if r >= 0.5 and pF < 0.05 else ("ΔΕΝ ΣΤΕΚΕΙ" if r < 0.2 else "ΧΩΡΙΣ ΣΥΜΠΕΡΑΣΜΑ")
    say(f"Ε1α ΧΑΡΑΚΤΗΡΑΣ: ICC {r:.3f} · F {F:.2f} · p {pF:.4f} → {v}")
    ranks = [sorted(M7_SEEDS, key=lambda s: -G[s][i]).index(0) + 1 for i in (1, 2)]
    m0 = float(np.mean(G[0][1:]))
    say(f"Ε1β SEED 0: θέση {ranks[0]} / {ranks[1]} στις νέες σειρές · μέσος {m0:+.4f} → "
        f"{'ΣΤΕΚΕΙ' if max(ranks) <= 3 and m0 >= 0.03 else 'ΔΕΝ ΣΤΕΚΕΙ (τύχη)'}")
    means = [float(np.mean(g)) for g in G.values()]
    t, p = t_one(means)
    say(f"Ε1γ ΦΑΙΝΟΜΕΝΟ: μέσος {np.mean(means):+.4f} · t {t:.2f} · p {p:.4f} → {'ΣΤΕΚΕΙ' if p < 0.05 else 'ΔΕΝ ΣΤΕΚΕΙ'}")
    say(f"Αναφορά: SD από τη σειρά finetune {np.mean([np.std(g, ddof=1) for g in G.values()]):.4f} · "
        f"διαφορά υλικού (3060 σειρά s − L4) μέσος {np.mean([G[s][0] - M7_L4[s] for s in M7_SEEDS]):+.4f}")
    return L


def _ftj(base, o, arm):
    return _ft(os.path.join(base, f"ft{o}", arm, "finetune.json"))


def t_at(f, target):
    """tokens νέας πηγής ώσπου το Μ να φτάσει target (γραμμική παρεμβολή στα σημεία μέτρησης)· None αν δεν φτάνει."""
    h = f["history"]
    m = [h[0]["val_new"] - p["val_new"] for p in h]
    for i in range(1, len(h)):
        if m[i] >= target:
            t0, t1, m0, m1 = h[i - 1]["tokens"], h[i]["tokens"], m[i - 1], m[i]
            return t0 + (t1 - t0) * (target - m0) / max(m1 - m0, 1e-12)
    return None


def report_m7igct(a):
    """#08 Μέρος 1. Κανόνες: METRICS.md «#08 Μέρος 1» (γράφτηκαν πριν τρέξει)."""
    from scipy import stats
    R, L = a.root, []
    say = L.append
    F = {s: {n: _ftj(f"{R}/m7/s{s}", s, n) for n in ("A-all", "B-all", *IG_ARMS)} for s in M7_SEEDS}
    miss = sorted({(s, n) for s in M7_SEEDS for n, v in F[s].items() if v is None})
    if miss:
        say(f"#08 Μ1: λείπουν {len(miss)} runs ({miss[:6]}…) → ΧΩΡΙΣ ΕΤΥΜΗΓΟΡΙΑ")
        return L
    for s in M7_SEEDS:
        say(f"s{s}: " + " · ".join(f"{n} Μ {curve(F[s][n])[0][-1]:.3f} Ξ {curve(F[s][n])[1][-1]:.3f}" for n in F[s]))
    d = lambda x, y: [delta_eq(F[s][x], F[s][y]) for s in M7_SEEDS]
    D = {"plain": d("A-all", "B-all"), "rep": d("A-rep", "B-rep"), "igct": d("A-igct", "B-igct"), "igctnp": d("A-igct", "B-igctnp")}
    for k, v in D.items():
        say(f"Δ(B ξεχνά λιγότερο) {k}: " + " ".join(f"{x:+.3f}" for x in v) + f" · μέσος {np.mean(v):+.4f} · SD {np.std(v, ddof=1):.4f}")
    for r, (pl, ig) in {"A": ("A-all", "A-igct"), "B": ("B-all", "B-igct")}.items():
        v = d(pl, ig)
        t, p = t_one(v)
        say(f"Ε1 ΔΟΜΗ ΜΕΙΩΝΕΙ ΛΗΘΗ ({r}): {np.mean(v):+.4f} · p {p:.4f} → {'ΣΤΕΚΕΙ' if np.mean(v) >= 0.02 and p < 0.05 else 'ΔΕΝ ΣΤΕΚΕΙ'}")
        say(f"   από το replay μόνο ({r}): {np.mean(d(pl, r + '-rep')):+.4f}")
    t, p = t_one(D["igct"])
    say(f"Ε2 B ΞΕΧΝΑ ΛΙΓΟΤΕΡΟ ΜΕΣΑ ΣΤΗ ΔΟΜΗ: μέσος {np.mean(D['igct']):+.4f} · t {t:.2f} · p {p:.4f} → "
        f"{'ΣΤΕΚΕΙ' if np.mean(D['igct']) >= IG_MIN and p < 0.05 else 'ΔΕΝ ΣΤΕΚΕΙ'}")
    diff = np.array(D["igct"]) - np.array(D["plain"])
    pg = stats.ttest_1samp(diff, 0, alternative="greater").pvalue
    pl_ = stats.ttest_1samp(diff, 0, alternative="less").pvalue
    v = "ΜΕΓΑΛΩΝΕΙ" if diff.mean() >= IG_MIN and pg < 0.05 else ("ΜΙΚΡΑΙΝΕΙ" if diff.mean() <= -IG_MIN and pl_ < 0.05 else "ΙΔΙΟ")
    say(f"Ε2β ΚΕΡΔΟΣ B ΜΕ ΔΟΜΗ − ΧΩΡΙΣ: {diff.mean():+.4f} · p> {pg:.4f} · p< {pl_:.4f} → {v}")
    sp, si = np.std(D["plain"], ddof=1), np.std(D["igct"], ddof=1)
    x, y = np.array(D["plain"]), np.array(D["igct"])
    pm = stats.pearsonr(x + y, x - y)
    ratio = si / max(sp, 1e-12)
    say(f"Ε3 ΔΙΑΣΠΟΡΑ SEEDS: SD με δομή {si:.4f} / χωρίς {sp:.4f} = {ratio:.2f} (Pitman–Morgan p {pm.pvalue:.3f}) → "
        f"{'ΜΙΚΡΑΙΝΕΙ' if ratio <= 0.7 else ('ΜΕΓΑΛΩΝΕΙ' if ratio >= 1 / 0.7 else 'ΙΔΙΑ')}")
    xa = lambda n: np.mean([curve(F[s][n])[1][-1] for s in M7_SEEDS])
    say(f"   αναφορά κλίμακας: μέσο Ξ_A χωρίς δομή {xa('A-all'):.4f} · με δομή {xa('A-igct'):.4f} "
        f"(αν η λήθη μικραίνει, μικρότερη SD του Δ είναι εν μέρει θέμα κλίμακας)")
    for r, (pl, ig) in {"A": ("A-all", "A-igct"), "B": ("B-all", "B-igct")}.items():
        rs, rc = [], []
        for s in M7_SEEDS:
            tgt = 0.5 * curve(F[s]["A-all"])[0][-1]
            tp, ti = t_at(F[s][pl], tgt), t_at(F[s][ig], tgt)
            rs.append(float("inf") if ti is None or not tp else ti / tp)
            fi = F[s][ig]
            rc.append(rs[-1] * fi["history"][-1]["tokens_total"] / fi["history"][-1]["tokens"])
        n_fast = sum(x < 1 for x in rs)
        say(f"Ε4 ΤΑΧΥΤΗΤΑ ({r}): T_δομή/T_χωρίς (tokens νέας πηγής ως 50% του Μ του A-all) " + " ".join(f"{x:.2f}" for x in rs)
            + f" · διάμεσος {np.median(rs):.2f} · <1 σε {n_fast}/9 → {'ΤΑΧΥΤΕΡΟ' if np.median(rs) <= 0.9 and n_fast >= 7 else 'ΟΧΙ ΤΑΧΥΤΕΡΟ'}"
            + f" · ανά συνολικό υπολογισμό διάμεσος {np.median(rc):.2f}")
    v = d("B-igctnp", "B-igct")
    p2s = stats.ttest_1samp(v, 0).pvalue
    say(f"Ε5 ΠΑΛΜΟΣ σ (το μόνο τοπογραφικό κομμάτι): {np.mean(v):+.4f} · p {p2s:.4f} → "
        f"{'ΜΕΤΡΑΕΙ' if abs(np.mean(v)) >= IG_MIN and p2s < 0.05 else 'δεν μετράει'}")
    return L


def report_m7b3(a):
    """Β3 στο 7M. Κανόνες: METRICS.md «#07 Β3 στο 7M»."""
    R, L = a.root, []
    say = L.append

    def cell(w, d, k):
        return d_of(f"{R}/m7b3/w{w}d{d}", f"{R}/m7b3/w{w}d{d}k{k}", M3_FT)

    def arms(w, d, k):
        out = []
        for arm, base in (("A", f"{R}/m7b3/w{w}d{d}"), ("B", f"{R}/m7b3/w{w}d{d}k{k}")):
            f = _ft(os.path.join(base, f"ft{M3_FT}", f"{arm}-all", "finetune.json"))
            if f is None:
                return "—"
            m, x = curve(f)
            out.append(f"{arm} Μ {m[-1]:.3f} Ξ {x[-1]:.3f}")
        return " · ".join(out)
    ref = d_of(f"{R}/m7/s0", f"{R}/m7/s0", 0)
    rerun = cell(0, 0, 0)
    if ref is not None and rerun is not None:
        say(f"ΑΝΑΠΑΡΑΓΩΓΗ s0: Φάση 1 στο 3060 Δ {rerun:+.4f} · checkpoint L4 Δ {ref:+.4f} → "
            f"{'ΑΝΑΠΑΡΑΓΕΤΑΙ' if abs(rerun - ref) <= 0.01 else 'ΔΕΝ ΑΝΑΠΑΡΑΓΕΤΑΙ (η Φάση 1 εξαρτάται από την κάρτα)'}")
    verdict = {}
    for g, b in M3_PAIRS:
        D = {}
        for w in (g, b):
            for d in (g, b):
                for k in (g, b):
                    D[(w, d, k)] = cell(w, d, k)
                    say(f"ζεύγος {g}/{b} w{w} d{d} k{k}: Δ " + ("—" if D[(w, d, k)] is None else f"{D[(w, d, k)]:+.4f}") + f" · {arms(w, d, k)}")
        if any(v is None for v in D.values()):
            say(f"ζεύγος {g}/{b}: λείπουν runs → ΧΩΡΙΣ ΕΤΥΜΗΓΟΡΙΑ")
            continue
        say(f"ζεύγος {g}/{b}: όλα καλά − όλα κακά {D[(g, g, g)] - D[(b, b, b)]:+.4f}")
        for i, fam in enumerate(("βάρη", "δεδομένα", "κλειδιά")):
            e = float(np.mean([v for c, v in D.items() if c[i] == g]) - np.mean([v for c, v in D.items() if c[i] == b]))
            verdict.setdefault(fam, []).append(e)
            say(f"ζεύγος {g}/{b} κύρια επίδραση {fam}: {e:+.4f}")
        for i, j in ((0, 1), (0, 2), (1, 2)):
            e = float(np.mean([v * (1 if (c[i] == g) == (c[j] == g) else -1) for c, v in D.items()]))
            say(f"ζεύγος {g}/{b} αλληλεπίδραση {i}{j} (αναφορά): {e:+.4f}")
    if len(next(iter(verdict.values()), [])) == len(M3_PAIRS):
        for fam, es in verdict.items():
            big = [abs(e) >= M3_MIN for e in es]
            same = all(np.sign(e) == np.sign(es[0]) for e in es)
            v = "ΜΕΤΡΑΕΙ" if all(big) and same else ("ΜΙΣΟ" if any(big) else "δεν μετράει")
            say(f"Β3 7M {fam}: " + " / ".join(f"{e:+.4f}" for e in es) + f" → {v}")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("jobs", "report"))
    ap.add_argument("--root", default="runs_07")
    ap.add_argument("--stage", choices=("b0", "b1", "b2", "b3", "b4", "m7", "m7b3", "m7igct"))
    ap.add_argument("--set", choices=("tiny", "m7", "m7cand", "m7b3", "m7igct"), default="tiny", help="report: tiny (Β1–Β4), m7 (σχέδιο v1 στο 7M), m7cand (υποψήφιοι στο 7M)")
    ap.add_argument("--phase", choices=("1", "2", "all"), default="all", help="μόνο Φάση 1, μόνο Φάση 2 ή όλα (για την ουρά: 1 και μετά 2)")
    ap.add_argument("--corpus", default="corpus_r3")
    ap.add_argument("--manifest", default="r3_data_manifest.json")
    ap.add_argument("--train-frac", type=float, default=0, help="0 = όλα τα tokens των παλιών πηγών (όπως G2δ)")
    ap.add_argument("--gb", type=float, default=1.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "jobs":
        return jobs(a)
    txt = "\n".join({"m7": report_m7, "m7cand": cand_m7, "m7b3": report_m7b3, "m7igct": report_m7igct}.get(a.set, report)(a))
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
