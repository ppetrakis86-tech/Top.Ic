> **Top.Ic / Lightstorm (τοπογραφικό MoE):** το αρχικό πείραμα ολοκληρώθηκε 12/11/2026, με προσάρτημα συνέχειας στις 06/12/2026 (§9 — απάντηση στα ερωτήματα της §6, Stage-Elastic `σ_floor` & υβριδική ενσωμάτωση `HyDreaT` / `ClassesTrainer`). Πορεία, αποτελέσματα και πόρισμα: [`REPORT.md`](REPORT.md) · προεγγραφές: [`METRICS.md`](METRICS.md).

# mini-bpe-tokenizer

Ένας μικρός tokenizer **Byte Pair Encoding (BPE)** σε καθαρή Python, χωρίς εξαρτήσεις. Φτιαγμένος για να καταλάβω πώς δουλεύουν οι tokenizers των γλωσσικών μοντέλων.

## Πώς δουλεύει

1. **Pre-tokenization**: κάθε κενό γίνεται `▁` και κολλάει μπροστά στη λέξη που ακολουθεί. Το κείμενο χωρίζεται σε λέξεις, αριθμούς και σύμβολα. Αλλαγές γραμμής και tabs μένουν ως έχουν.
   `"bananas, 42!\n"` → `["bananas", ",", "▁42", "!", "\n"]`
2. **Training**: κάθε κομμάτι σπάει σε χαρακτήρες. Σε κάθε βήμα, το πιο συχνό ζευγάρι γειτονικών symbols ενώνεται σε ένα νέο token (π.χ. `a` + `n` → `an`).
3. **Encode**: ένα καινούργιο κείμενο σπάει σε χαρακτήρες και τα merges εφαρμόζονται με τη σειρά που εκπαιδεύτηκαν. Το `decode` ενώνει τα tokens και γυρνάει το `▁` σε κενό, οπότε `decode(encode(x)) == x` **ακριβώς**, χωρίς να χάνεται τίποτα. Όσοι χαρακτήρες δεν εμφανίστηκαν ποτέ στο training (π.χ. emoji) σπάνε σε UTF-8 bytes (`<f0>`, `<9f>` …), οπότε ποτέ δεν υπάρχει "άγνωστο" σύμβολο.

Το training είναι **incremental**. Κάθε τρέξιμο φορτώνει τα προηγούμενα merges και προσθέτει καινούργια, χωρίς να ξεκινάει από το μηδέν.

Η εκπαίδευση δεν ξαναμετράει όλα τα ζευγάρια σε κάθε βήμα. Κρατάει πόσες φορές εμφανίζεται κάθε ζευγάρι και σε ποιες λέξεις, και ενημερώνει μόνο τις λέξεις που αλλάζουν. Έτσι 14.000 merges πάνω σε 2 εκατομμύρια χαρακτήρες παίρνουν λίγα δευτερόλεπτα.

Κάθε token έχει ένα σταθερό **id**: 0–255 για τα bytes, και μετά οι χαρακτήρες και τα merges με τη σειρά που προστέθηκαν. Τα ids δεν αλλάζουν όταν συνεχίζεις το training.

## Χρήση

Χρειάζεται Python 3.8+, χωρίς εξαρτήσεις.

```bash
python3 tokenizer.py --text corpus.txt                 # εκπαιδεύει 14000 νέα merges
python3 tokenizer.py --text corpus.txt --merges 500    # λιγότερα merges
python3 tokenizer.py --merges 0 --test "καλημέρα"      # μόνο encode, χωρίς training
```

| Παράμετρος | Default | |
|---|---|---|
| `--text` | `text.txt` | Κείμενο εκπαίδευσης (αν δεν υπάρχει, δημιουργείται με ένα κείμενο παράδειγμα) |
| `--model` | `merges.json` | Αρχείο μοντέλου που φορτώνεται και ξανααποθηκεύεται |
| `--merges` | `14000` | Πόσα νέα merges να εκπαιδεύσει |
| `--test` | `"I like green bananas and apples"` | Πρόταση για encode/decode στο τέλος |
| `--verbose` | | Τύπωσε κάθε merge (αλλιώς τα 10 πρώτα και ένα κάθε 1000) |

Παράδειγμα εξόδου:

```
🎯 Final Tokens:
['kalispera', ',', '▁ti', '▁kaneis', '?', '▁θέλω', '▁να', '▁κάνω', '▁allagi', '▁', '😀']
🔢 IDs: [8410, 270, 994, 2355, 289, 1397, 694, 1486, 6017, 478, 615]
🔁 Decode: 'kalispera, ti kaneis? θέλω να κάνω allagi 😀'
```

Από κώδικα:

```python
from tokenizer import Tokenizer

tok = Tokenizer.load("merges.json")
ids = tok.encode("I like green bananas")
print(tok.tokenize("I like green bananas"))   # tokens ως strings
print(tok.decode(ids))
```

## Περιορισμοί

- Ένα πραγματικό `▁` (U+2581) μέσα στο κείμενο γυρνάει στο decode ως κενό.
- Τα μοντέλα του παλιού σχήματος με `</w>` δεν φορτώνονται. Σβήσε το `merges.json` και εκπαίδευσε από την αρχή.

## Τεστ

```bash
python3 -m unittest -v
```

Ελέγχουν, μεταξύ άλλων, ότι η γρήγορη εκπαίδευση διαλέγει σε κάθε βήμα το ίδιο ζευγάρι με μια απλή, αργή υλοποίηση, και ότι `decode(encode(x)) == x` ακριβώς, μαζί με κενά, αλλαγές γραμμής και emoji.

## Αρχεία

| Αρχείο | Περιεχόμενο |
|---|---|
| `tokenizer.py` | Όλος ο κώδικας: I/O, `Tokenizer` (encode/decode), training |
| `test_tokenizer.py` | Τεστ |
| `merges.json` | Το εκπαιδευμένο μοντέλο: `alphabet` (γνωστοί χαρακτήρες), `merges` (με σειρά) και `vocab` (index = token id) |

## Επόμενα βήματα

- [ ] Ειδικά tokens (`<pad>`, `<eos>` …)
- [ ] Αποθήκευση στο format του Hugging Face `tokenizers`

---

# Lightstorm (Top.Ic, Γύρος 1)

Το μοντέλο του Top.Ic: μικρό transformer (~7,4M) με ένα τοπογραφικό MoE στο layer 3. Μετρικές: [METRICS.md](METRICS.md).

Το `corpus/` (CLEAN.txt, gold pairs, train/val) **δεν ανεβαίνει ποτέ** στο GitHub. Υπάρχει μόνο τοπικά.

```bash
python3 -m lightstorm.data                     # 1. encode, split, σφράγισμα (κανένα training του tokenizer)
python3 -m unittest -v tests.test_lightstorm   # 2. δοκιμές πριν το training
python3 -m lightstorm.train --arm A            # 3. ένα-ένα: A, B, C1, C2
```

Χρειάζεται `numpy` και `torch`. Σκέλη: A softmax top-5 + load balancing · B SOM router · C1 B + τοπικός κόρος · C2 B + DeSieno.
