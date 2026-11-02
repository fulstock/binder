"""
Data for the partial-supervision simulation on NEREL (see conf/partial/README.md).

The real use: texts mined from news where the model missed an entity that a near-duplicate text has.
Such a text is labelled only for that entity ("partial": true); its other entities are unknown.
Simulation: split NEREL train by document into A and B. R0 is trained on A only, so B is held out from it.
B-partial keeps only the gold entities R0 missed on B (mode "missed"), or a random share of them (mode "random").

    # 1. split
    python data_preproc/make_partial_nerel.py split --train <NEREL-binder>/train.json --out <dir> [--seed 33 --share 0.5]
    #    → <dir>/A.json, <dir>/B.json
    # 2. train R0 on A, predict on B (conf/partial/R0*.json), then
    python data_preproc/make_partial_nerel.py build --out <dir> --mode missed --predictions <R0 on B>/predict_predictions.json
    python data_preproc/make_partial_nerel.py build --out <dir> --mode random --keep 0.2 [--seed 33]
    #    → <dir>/<mode>/B_partial.json, train_A.json, train_A_Bpartial.json, train_A_Bfull.json

Every record gets a "partial" field (false for full annotation), so the column exists in every file.
Records of B-partial with no entity left are dropped: a mined text always has its one entity.
"""

import argparse
import json
import os
import random
from collections import Counter

FIELDS = ("entity_types", "entity_start_chars", "entity_end_chars")


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(records)} records, {sum(len(r['entity_types']) for r in records)} entities")


def entities(r):
    return list(zip(r["entity_start_chars"], r["entity_end_chars"], r["entity_types"]))


def with_entities(r, ents, partial):
    r = dict(r)
    ents = sorted(ents)
    r["entity_start_chars"] = [s for s, _, _ in ents]
    r["entity_end_chars"] = [e for _, e, _ in ents]
    r["entity_types"] = [t for _, _, t in ents]
    r["partial"] = partial
    return r


def split(args):
    docs = read(args.train)
    rng = random.Random(args.seed)
    ids = sorted(r["id"] for r in docs)
    rng.shuffle(ids)
    in_a = set(ids[: round(len(ids) * args.share)])
    os.makedirs(args.out, exist_ok=True)
    write(os.path.join(args.out, "A.json"), [with_entities(r, entities(r), False) for r in docs if r["id"] in in_a])
    write(os.path.join(args.out, "B.json"), [with_entities(r, entities(r), False) for r in docs if r["id"] not in in_a])


def build(args):
    a = read(os.path.join(args.out, "A.json"))
    b = read(os.path.join(args.out, "B.json"))
    if args.mode == "missed":
        pred = {}
        for p in read(args.predictions):
            pred[p["id"]] = {(s, e, t) for s, e, t, *_ in p["pred_ner"]}
        missing = [r["id"] for r in b if r["id"] not in pred]
        if missing:
            raise SystemExit(f"{len(missing)} B documents have no predictions, e.g. {missing[:3]}")
        keep = {r["id"]: [x for x in entities(r) if x not in pred[r["id"]]] for r in b}
    else:
        rng = random.Random(args.seed)
        keep = {r["id"]: [x for x in entities(r) if rng.random() < args.keep] for r in b}
    b_partial = [with_entities(r, keep[r["id"]], True) for r in b if keep[r["id"]]]

    out = os.path.join(args.out, args.mode)
    os.makedirs(out, exist_ok=True)
    write(os.path.join(out, "B_partial.json"), b_partial)
    write(os.path.join(out, "train_A.json"), a)
    write(os.path.join(out, "train_A_Bpartial.json"), a + b_partial)
    write(os.path.join(out, "train_A_Bfull.json"), a + b)
    kept = Counter(t for r in b_partial for t in r["entity_types"])
    total = sum(len(r["entity_types"]) for r in b)
    print(f"B-partial keeps {sum(kept.values())} of {total} B entities ({100 * sum(kept.values()) / total:.1f}%); "
          f"by type: {dict(kept.most_common())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--train", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=33)
    s.add_argument("--share", type=float, default=0.5, help="share of documents in A")
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--mode", choices=("missed", "random"), required=True)
    b.add_argument("--predictions", help="R0's predict_predictions.json on B (mode missed)")
    b.add_argument("--keep", type=float, default=0.2, help="share of B entities kept (mode random)")
    b.add_argument("--seed", type=int, default=33)
    args = ap.parse_args()
    if args.cmd == "build" and args.mode == "missed" and not args.predictions:
        ap.error("--predictions is required for --mode missed")
    split(args) if args.cmd == "split" else build(args)


if __name__ == "__main__":
    main()
