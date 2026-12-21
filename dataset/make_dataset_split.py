"""Divide le 20 quinte prove del soggetto 01 in validation e test (10 + 10).

Vincoli: stesso numero di mani destre e sinistre in val e test (differenza
al massimo 1 se il totale e' dispari) e gruppi di forma bilanciati (differenza
al massimo 1 per gruppo). Tra tutte le divisioni valide ne sceglie una con seed fisso.

Uso: python dataset/make_val_test_split.py data/raw/dex-ycb [seed]
"""
import itertools, json, os, random, re, sys
import yaml

YCB = {1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
       4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
       7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
       10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
       13: "024_bowl", 14: "025_mug", 15: "035_power_drill", 16: "036_wood_block",
       17: "037_scissors", 18: "040_large_marker", 19: "051_large_clamp",
       20: "052_extra_large_clamp", 21: "061_foam_brick"}

# Associa a ogni oggetto a uno dei 5 gruppi di forma: scatole, cilindri, contenitori, sottili, attrezzi
GROUP = {**{i: "scatole" for i in (2, 3, 7, 8, 16, 21)},
         **{i: "cilindri" for i in (1, 4, 6, 9)},
         **{i: "contenitori" for i in (5, 11, 12, 13, 14)},
         **{i: "sottili" for i in (10, 17, 18)},
         **{i: "attrezzi" for i in (15, 19, 20)}}

root = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
seqs = sorted(d for d in os.listdir(root) if re.fullmatch(r"\d{8}_\d{6}", d))
assert len(seqs) == 100, f"attese 100 sequenze, trovate {len(seqs)}"

fifth = []
for i, s in enumerate(seqs):
    if i % 5 != 4:
        continue
    meta_path = os.path.join(root, s, "meta.yml")
    if not os.path.exists(meta_path):
        sys.exit(f"manca {meta_path}: mandami `ls {os.path.join(root, s)}`")
    m = yaml.safe_load(open(meta_path))
    obj = m["ycb_ids"][m["ycb_grasp_ind"]]
    fifth.append({"seq": s, "obj": obj, "name": YCB[obj],
                  "group": GROUP[obj], "side": m["mano_sides"][0]})

print(f"{'sequenza':<17}{'oggetto':<24}{'gruppo':<13}mano")
for f in fifth:
    print(f"{f['seq']:<17}{f['name']:<24}{f['group']:<13}{f['side']}")
assert len({f["obj"] for f in fifth}) == 20, "le quinte prove non coprono 20 oggetti diversi"

def ok(val):
    test = [f for f in fifth if f not in val]
    for key in ("side", "group"):
        for v in {f[key] for f in fifth}:
            if abs(sum(f[key] == v for f in val) - sum(f[key] == v for f in test)) > 1:
                return False
    return True

valid = [c for c in itertools.combinations(fifth, 10) if ok(c)]
print(f"\ndivisioni valide: {len(valid)}")
val = list(random.Random(seed).choice(valid))
test = [f for f in fifth if f not in val]
for name, part in (("VALIDATION", val), ("TEST", test)):
    sides = {s: sum(f["side"] == s for f in part) for s in ("right", "left")}
    print(f"\n{name}  destre={sides['right']} sinistre={sides['left']}")
    for f in part:
        print(f"  {f['seq']}  {f['name']:<24}{f['group']:<13}{f['side']}")

split = {"seed": seed,
         "train": [s for i, s in enumerate(seqs) if i % 5 != 4],
         "val": [f["seq"] for f in val], "test": [f["seq"] for f in test]}
json.dump(split, open(f"dataset/splits/split_s01_seed{seed}.json", "w"), indent=2)
print(f"\nsalvato split_s01_seed{seed}.json")
