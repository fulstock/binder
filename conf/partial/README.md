# Partial supervision (branch `partial-supervision`)

**Goal.** Further train Binder on texts where only *some* entities are labelled. The real case is texts mined
from news: a near-duplicate text has an entity the model missed here (the SCU-pairs task, Oct 2026). Such a text
says nothing about its other entities, so they must not be learned as non-entities.

**What changed**
- `run_ner.py`, `partial_loss` (data argument): in a training record with `"partial": true`, no span is a
  negative. The negative masks are empty, and the collator still sets [CLS] (index 0, the threshold). So the
  threshold loss is 0 for that record, and each labelled entity is only pushed above the threshold.
  Records without the field, or with `false`, train as before.
- `src/model.py`: the threshold loss is averaged over the rows that have negatives. Before, zero rows from
  partial records diluted it. With full annotation this is the same as before.
- `run_ner.py`, `binder_model_name_or_path` (model argument): it was declared but never used; it now loads a
  trained Binder to train further. The checkpoint is loaded with this run's config, as `src/inference.py` does,
  and the run stops if `linear_size`, `max_span_width` (= max_seq_length + 1) or `use_span_width_embedding`
  differ from the checkpoint's `config.json`.
- `data_preproc/make_partial_nerel.py`: the data for the simulation below.

**Simulation** (`bash conf/partial/run_sim.sh smoke`, then `... all`; about 2 h of GPU)
1. Split NEREL train by document into A and B (50/50, seed 33).
2. `R0`: ruRoberta-large trained on A only (10 epochs). `R0_predict_B`: its predictions on B.
3. B-missed: B with only the gold entities R0 missed, marked `partial`. This mimics the mined candidates.
4. Four arms, each further trained from R0 for 600 steps (lr 1e-5, best dev checkpoint):

| arm | train data | loss |
|---|---|---|
| F0_A | A | normal (a control for the extra steps) |
| Fa_A_Bmissed_fullloss | A + B-missed | normal: unlabelled spans count as negatives (the naive way) |
| Fb_A_Bmissed_partialloss | A + B-missed | **partial** |
| Fc_A_Bfull | A + B with all labels | normal (upper bound) |

5. All arms are scored on NEREL test, which none of them saw (`test_*` in `all_results.json`).

**Reading the result.** Partial supervision works if Fb beats F0 and Fa, with the gap to Fc showing what's
left. Fa should lose recall, because it learns to miss B's other entities. A second mode,
`build --mode random --keep 0.2`, keeps a random share of the gold entities instead of R0's misses and needs
no R0 predictions.

**Notes**
- "Missed" is exact: a gold entity that R0 predicted with other boundaries or another type counts as missed.
- Data paths are the server's (`/home/student1/data/...`).
