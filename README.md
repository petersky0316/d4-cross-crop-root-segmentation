# D4 — cross-species transfer of hierarchical root labels under a low-annotation budget

Repository: <https://github.com/petersky0316/d4-cross-crop-root-segmentation>

Authors: Qi Peng (<https://orcid.org/0000-0002-5693-0480>) and Lifen Tu, corresponding
author (<https://orcid.org/0000-0002-5774-8138>, <iteachtu@hbeu.edu.cn>) — School of
Physics and Electronic Information Engineering, Hubei Engineering University, Xiaogan
432000, China.

Funding: Hubei Provincial Natural Science Foundation Innovation Development Joint Fund
(Xiaogan Innovation Development Joint Fund Key Project) 2026AFC0666, and Hubei Provincial
Natural Science Foundation Project 2026AFB666.

Training, evaluation and table-generation code for the segmentation study reported in the
companion manuscript. Nothing here re-distributes data: the inputs are public deposits (see
*Data*) and the outputs (`runs/`, `logs/`, weights) are a separate result-record deposit.

## Licence and citation

The scripts and the derived tables in this repository are released under the MIT licence
(`LICENSE`). `CITATION.cff` records the recommended software citation and, as references, the
two public input data records — 10.5524/100651 and 10.5524/102804 — whose deposit-level rights
are Creative Commons Zero v1.0 Universal (see *Data* for what that does and does not cover).
The MIT licence applies to this repository's contents only; it grants no rights over the input
images, which are not stored here.

## Repository layout

| Path | Contents |
| --- | --- |
| `analysis/` | the manuscript-side builders: `build_figures.py` (Figures 2–5, the headline table and the supplementary tables), `protocol_figure.py` (Figure 1), `build_references.py` (the reference list), `audit_numbers.py` (the numeric claims audit), `export_auxiliary.py` (the ablation and fold exports) |
| `analysis/evidence/` | the audited evidence in machine-readable form: `absolute.csv` (702 rows), `contrasts.csv` (1212 rows), `coverage.csv`, `skipped.csv` (95 reason rows), `ablations.csv` (204 rows), `folds.csv` (72 rows), plus the corpus, licence-check and ground-truth-area censuses |
| `analysis/reference_sources.json` | per-reference registry verification (DOI, title, complete author list, year, retrieval record) for all 24 cited works |
| `analysis/numeric_audit.json`, `analysis/original_manuscript_hashes.json` | the printed result of the numeric claims audit, and the SHA256 digests of the four working manuscript files the rewrite was checked against |
| `analysis/Supplementary_S1_original_protocol.txt` | the pre-registered decision wording, reproduced verbatim |

`analysis/build_figures.py --from-csv` renders Figures 2–5 and both generated tables from
`analysis/evidence/` alone, with `numpy` and `matplotlib` and no dataset, no weights and no GPU.
Without `--from-csv` it re-derives the same cells through the reporters in this repository, which
requires the result-record deposit.


## Files

| File | Role |
| --- | --- |
| `train.py` | unified-backbone trainer for all six arms, the hierarchical-consistency loss, and the `eval` / `eval_src` passes that write every scored artefact |
| `prep_wheat.py`, `prep_rapeseed.py`, `prep_tomato.py` | leak-free group-level splits and hierarchy-mask rasterisation per target species |
| `audit_tomato.py`, `audit_rapeseed.py` | per-image label/geometry audits that gate a target into the study |
| `m1.sh`, `m2.sh`, `m3.sh` | lane/queue launchers (`m2.sh` seeds the wheat grid and spawns one worker per GPU; `m3.sh` is per-target — `NAME=…` selects its queue and log, and its `$CKPT` decides which convention that wave's own `ev_run` writes) |
| `pop_active.py` | the queue pop both launchers call: it takes the first *active* row and leaves a `# PARKED(...)` marker in place |
| `gate.py` | the single quotability rule (receipt **and** artefact, under the one `$CKPT` convention being read), the run-name resolver every reader shares, the pre-registered criterion / branch verdicts, and the boundary-vs-mid checkpoint census — every published cell passes through it |
| `paper_table.py` | absolute-mean and paired-contrast tables, per target (`TARGET=`, `$PFX`) |
| `cellcount.py` | all "x of y" tallies, denominators, convention sign-flip list, resolver audit |
| `budget_tally.py` | the per-budget subdivision of a contrast, so a sentence such as "g40: 3 WIN / 3 ns / 0 LOSE" is generated rather than hand-counted |
| `struct_census.py` | the artefact-coverage counts of §4.6: which directories own a source-side evaluation, and which headers carry the `ckpt` field |
| `ckptcensus.py` | the best/endpoint bit-identity census: a boundary-selected run is *one* measurement under both conventions, a mid-selected run is two |
| `cost.py` | measured per-arm prices and the remaining-GPU-hour estimate |
| `countaudit.py` | re-derives every "a WIN / b ns / c LOSE" triple and every coverage count quoted in the prose from `cellcount.py`, and rejects a quoted tally that is not one of the canonical triples |
| `numaudit.py` | rejects any quoted metric that no generated artefact prints, per-wave (`WAVE=`), including arm-mean *series* checked position by position |
| `knife_edge.py` | re-runs a published contrast over several bootstrap streams and prints how close each tag sits to flipping, so "knife-edge" is a generated label with its own threshold |
| `lobo_report.py` | the rapeseed leave-one-batch-out reporter: point estimate, per-image dispersion and per-image sign count, with no CI, no star and no significance word (a fold owns one batch, so a cluster bootstrap is not estimable there) |
| `ablation_report.py` | the ablation-family reporter: each variant minus the method arm at the same budget and the same *recorded* initialisation seed, paired through `gate.gvals` with `gate.contrast`'s bootstrap, plus a self-check that recomputes every name-resolvable pair side by side with `gate.contrast` and fails if a digit differs. It prints each column tally twice — pooled over every paired run, and again with the run excluded by the rule registered before that run was booked, so the cap is a printed figure rather than a claim. Descriptive only — no cell of it belongs to the pre-registered criterion |
| `figures.py` | renders the Results figures through `gate`'s own admission predicates and prints its per-panel coverage; a panel drawn from zero cells is an error |
| `quali.py`, `dump_masks.py` | the qualitative panel: `--select` fixes the runs, example stems and crop windows by a model-free rule *before* any mask exists, `dump_masks.py` renders exactly that spec and refuses to run on a lane without ≥7 GiB idle |
| `parity.py` | one subject arm against the reference set under both checkpoint conventions, for the coarse-label parity claim |

## Requirements

Python 3.11 with `numpy`, `Pillow`, `torch`, `torchvision`, and one CUDA device per worker
lane. The scripts are CPU-only except `train.py`. Set `PYTHON` to the interpreter you use; the
launchers default to `python` and resolve all paths relative to their own directory, so no
install step is required.

## Environment variables

| Variable | Used by | Meaning (default) |
| --- | --- | --- |
| `D4_ROOT` | every reader of `runs/` and `logs/`: `train.py`, `prep_*`, `audit_*`, `gate.py`, `cost.py`, `cellcount.py`, `struct_census.py`, `ckptcensus.py` | working root holding `wheat/`, `tomato/`, `rapeseed/`, `runs/`, `logs/` (defaults to the directory holding these scripts, so unpacking the result-record deposit beside them is enough) |
| `ROOTNAV2_ROOT` | `prep_wheat.py`, `prep_rapeseed.py`, `audit_rapeseed.py` | unpacked RootNav 2.0 download (`../rootnav2`) |
| `NNUNET_RAW` | `train.py`, `prep_tomato.py`, `audit_tomato.py` | `nnUNet_raw` root holding `Dataset790_ArabidopsisCR2Split` and `Dataset792_Tomato_RecCV` |
| `D4_PAPER_SPLIT` | `train.py` | split file consumed by the loader (`paper_split.json`) |
| `PYTHON`, `WORKERS`, `GPUS` | `m*.sh` | interpreter, and which lanes to start |
| `SEEDS`, `NG_LIST`/`NG`, `ARMS`, `EP`, `ST`, `VE`, `NV`, `ABL`, `PFX`, `MIX` | `m2.sh`, `gate.py`, `paper_table.py`, `cellcount.py` | grid extent and run configuration |
| `CKPT`, `VS`, `LABEL`, `MINCL`, `NG` | `gate.py` | checkpoint convention, comparator arms, table caption, the minimum cluster count a starred tag requires, the budget tiers of this wave |
| `TARGET`, `TARGETS`, `CKPTS`, `FIGDIR` | `paper_table.py`, `figures.py`, `quali.py` | which wave a reader renders, and where its figures go |
| `WAVE` | `countaudit.py`, `numaudit.py` | which manuscript/table pair an audit reads — passed as **environment**, never as argv: an argv scope was silently ignored and the wheat set was audited at exit code 0 while labelled rapeseed |
| `D4_TABLES` | `paper_table.py`, `cellcount.py`, `budget_tally.py` | where `d4_paper_tables.md` is written / read |
| `D4_LOGS`, `D4_CONV` | `cellcount.py` | which ledgers supply receipts for the prefix being counted, and which convention that count belongs to |
| `LIKE`, `QUEUE`, `EP`, `GRID_EP` | `cost.py` | price an arm with no finished twin; point the pricer at another wave's ledger/queue |
| `PFX` | `countaudit.py`, `gate.py`, `m2.sh`, `m3.sh` | run-name prefix — the one name every resolver shares, so a wave is selected by prefix and not by a copy of a run list |
| `SUBJ`, `COL`, `NGS` | `parity.py` | subject arm, reference column, budgets |
| `DRAWS`, `PART`, `METRIC`, `ALL`, `EDGE` | `knife_edge.py` | bootstrap streams to sweep, which contrast, and the closeness threshold that earns "knife-edge" |
| `FOLDS`, `PAIRS`, `LOBO_ARMS` | `lobo_report.py` | fold set and arm pairs for the leave-one-batch-out reading |
| `ABL_ARMS`, `REF`, `CAP_RUNS` | `ablation_report.py` | which variant families the ablation appendix reads, the arm each is differenced against (`hiermix`), and the `<family>_<suffix>` runs whose cells are reported out of the tally as well as in it (`hiermixD_s1t1`, excluded because a rule fixed before that run was booked caps it) |
| `FIGDIR`, `QSEED`, `WIN`, `FORCE` | `figures.py`, `quali.py`, `dump_masks.py` | figure output, the model-free example-selection seed, the crop window, and the override of the free-lane guard |
| `DRY`, `NAME` | `m2.sh` (dry), `m3.sh` (per-target queue) | `DRY=1` prints the queue instead of launching; `NAME` selects `m3.sh`'s per-target queue/log |

The table is the measured census, not a remembered one: 40 distinct variables are read through
`os.environ` across the 23 shipped Python files (listed per reader above), plus the shell knobs in
`m*.sh`. Anything absent from this table is not a knob — an unset variable has a default, and a
default that belongs to one wave is labelled as such in the code.

## Data

Nothing is downloaded from this repository: it holds no images, no masks and no weights. The four
corpora are obtained as follows, and every path below is then consumed through the environment
variables in the table above, so no author-specific location is required.

* Source: *Arabidopsis thaliana* — ChronoRoot 2.0 (`Dataset790_ArabidopsisCR2Split`), GigaDB 102804
  (<https://doi.org/10.5524/102804>). Point `NNUNET_RAW` at the unpacked `nnUNet_raw` root.
* Target (main): wheat, RootNav 2.0, GigaDB 100651 (<https://doi.org/10.5524/100651>), file
  `wheat-dataset.zip` — split by time point so that no plant appears in train and test, and scored at
  four leak-free group budgets (15/40/80/125 of 1,244 groups = 1.2/3.2/6.4/10.0 %). Test pool: 191
  group units = 317 images, 1-18 images per unit. Point `ROOTNAV2_ROOT` at the unpacked download.
* Near-domain target: tomato (`Dataset792_Tomato_RecCV`), 8 plant units = 61 images (labelled pool
  22 plants = 387 images), scored at three budget tiers.
* External target: rapeseed, from the same RootNav 2.0 record (`rapeseed-dataset.zip`), 9 batch units
  = 15 images (labelled pool 3 batches = 79 images), at one budget tier, plus four
  leave-one-batch-out folds. It is quantitative here, not qualitative-only; the qualitative panels
  are a separate figure.
* Every independent-unit pool except wheat's is below the pre-registered 25-cluster threshold, so a
  starred reading on those rows is a **direction**, not a significance claim, and `gate.py` prints a
  thin-pool caveat naming the affected cells. `lobo_report.py` therefore refuses to attach a CI to a
  fold at all: a fold's test split is one batch, which is below the threshold by construction.

Three availability facts belong with the data. The wheat and rapeseed material comes from the
**same** registry record (RootNav 2.0, GigaDB 100651: `arabidopsis-dataset.zip`, `wheat-dataset.zip`,
`rapeseed-dataset.zip`), so the external-validation target is external in *species* and not in
*release*. Both registry records state *Creative Commons Zero v1.0 Universal* in their rights list as
of an independent DataCite query on 21 December 2026 (`analysis/evidence/dataset_registry_check.json`
keeps the raw 100651 response), **but the unpacked archives themselves carry no licence file and no
README**, so what is confirmed here is the deposit-level statement rather than an association between
those archives and that statement; the manuscript says so instead of assuming it. The tomato corpus is
the one item not obtained from a registry at all — it arrived as a ready-made nnUNet dataset whose
`dataset.json` records a label map and a file count and nothing else, so its provenance and
redistribution permission are unconfirmed and it is not re-published anywhere in this repository.

Splits are regenerated by the `prep_*` scripts; they are not shipped, because a shipped split
would be a re-publication of the upstream deposits.

## Reproducing the numbers

```bash
DRY=1 bash m2.sh master                    # seed the queue, print it, launch nothing
bash m2.sh master                          # real launch: one worker per GPU
NAME=rapeseed DRY=1 bash m3.sh master      # a second target uses its own queue and log
SEEDS="0 1 2" NG=15,40,80,125 python paper_table.py
TARGET=tomato python paper_table.py        # PFX, budgets and the table path bind to TARGET
TARGET=rapeseed python paper_table.py      # single-convention: its `best` columns are structurally empty
python cellcount.py                        # tallies straight from the generated table
SEEDS="0 1 2" python gate.py               # pre-registered criterion, "best" convention
SEEDS="0 1 2" CKPT=final python gate.py    # the selection-neutral convention
python cost.py m2.log 4                    # remaining GPU-hours from measured prices
LIKE=scratch python cost.py m3_rapeseed.log 4   # price an arm with no finished twin
python budget_tally.py 'hiermix − scratch' # per-budget WIN/ns/LOSE of one contrast
python struct_census.py                    # artefact-coverage counts (§4.6)
python ckptcensus.py                       # best/endpoint bit-identity census (§3.7)
WAVE=wheat python countaudit.py            # every prose tally, against cellcount.py
WAVE=wheat python numaudit.py              # every prose metric, against the artefacts
python knife_edge.py                       # bootstrap-stream stability of each tag
NAME=rapeseed python lobo_report.py        # LOBO folds, as the reading unit allows
CKPT=best PFX=m2_ python ablation_report.py # ablation deltas, paired on the recorded config.seed
```

`paper_table.py` calls `gate.py` for every cell, so a cell without a receipt never reaches a
table, and `cellcount.py` re-derives the denominators from the table rather than from the run
directories — the counts quoted in the text are its output, not a hand count. The three target
waves are separate invocations: a renderer takes its table path from `$D4_TABLES` and its run-name
prefix from `$PFX`/`TARGET`, and refuses (non-zero, no file written) rather than emitting another
target's rows into this one's table. Note that `m2.sh master` truncates `/tmp/d4_m2_queue` before
seeding it, even with `DRY=1`; do not run it while a grid is live. The auditors import `numpy`
through the same interpreter as the tables — a parent without it makes a child's canonical set
collapse to empty while the coverage line still prints, which is a silent-pass, not a clean audit.

## Two checkpoint conventions, deliberately

`best` is the pre-registered rule: the checkpoint maximising lateral Dice on the 32 validation
images (`val_coarse` for the coarse-only arms), with `train.py`'s strict `sc > best` test, so
the first epoch attaining the maximum wins. `final` is the last epoch, which is
selection-neutral. The text reports both because they can disagree in sign; where a run is
selected at the boundary epoch the two are *one* measurement, not two, and `cellcount.py`'s
per-cell read is what distinguishes them.

The two conventions are not equally available in every wave, and the difference is an artefact-naming
fact rather than a missing run. Wheat writes `eval_test.json` from the training pass and takes the
endpoint side from separately booked sidecars (`runs/m2_*`: 95 directories, 95 with `best`, 77 with
`final`); the
near-domain wave re-scored all of its 54 directories under both (`54`/`54`); the external-validation
wave launched its workers with `CKPT=final`, so its launcher wrote `eval_test.final.json` and never
`eval_test.json` (`runs/m3r_*`: 21 endpoint artefacts, **0** `best` artefacts). Consequently the
single-tier wave is a *single-convention* table: `gate.py` run there with `CKPT=best` prints an empty
passing set because no quotable `best` artefact exists, not because the criterion failed, and no
cross-convention agreement claim can be made for it. Read the census before comparing tables.

## What a `DONE` line means — and three logging defects, all repaired here

`m2.log` is the receipt stream: `DONE <run>` for a training plus its evaluation passes, and
`DONE ckptfinal_<run>` / `DONE srcfinal_<run>` for the endpoint-checkpoint sidecars. The other two
waves log differently, because they were launched with a different `$CKPT`: `m3.sh` tags the
convention inside the line (`DONE <run> ckpt=final`), and the sidecar-less rows are the ones whose
own `ev_run` already produced the endpoint artefacts. So a receipt predicate keyed on one wave's
spelling rejects another wave's identical evidence; `gate.py` therefore collects its receipt stream
from `logs/m2.log` plus every `logs/m3_*.log` that actually contains receipt lines (`_is_ledger`
tests content, because the same glob also matches per-run console output and worker spawns), and
`cellcount.py` takes the same routing explicitly as `$D4_LOGS`/`$D4_CONV` — with a warning printed
when a prefix has no ledger map, so a tally is never silently built from another wave's receipts.
The launcher
that wrote this ledger had three defects; they are listed because the **deposited log is the
pre-fix one**, so a reader must not repair its gaps by inference.

1. `TRAIN_END` interpolated `rc=$?` after `$(date ...)` on the same line, so the logged return
   code is `date`'s, not the training's. Training success is therefore checked as `final.pt`
   plus the last epoch of `log.jsonl`, never as that field.
2. `ev_run` emitted `DONE <run>` after its loop unconditionally, so the line alone does not prove
   a scored artefact exists. This is why `gate.py` requires **both** the receipt and the artefact,
   and reports an artefact present without a receipt as a separate category ("pending", never
   published).
3. The worker pop was `head -n1` plus an unconditional `tail -n +2`, so whatever line sat at the
   head was deleted even if it was a `# PARKED(...)` marker: the shell evaluated the comment as an
   empty job and the park decision — with its reason — vanished from the queue. The row it cost was
   a parked ablation (a missing `--seed`, which made it a duplicate of the seed-0 run): it never
   started a run, the intended seed-2 row was executed separately, and the marker was re-parked
   verbatim — then consumed a second time at 19:23 by the pre-fix pop that was still running the
   grid, which is precisely why the pop is no longer inline.

The launcher shipped here repairs all three prospectively: every evaluation pass logs its own
`EVAL_END … rc=`, `DONE` appears only when that run's own artefacts exist (`DONE_FAIL … missing:`
otherwise), and both `m2.sh` and `m3.sh` pop through `pop_active.py`. Nothing else in the launchers
changed — no training, selection, scoring or bootstrap code — so re-running this pipeline over the
deposited `runs/` and `logs/` reproduces the published cells.

The repair was checked by execution, not by `bash -n`: `train_run` and `ev_run` were copied verbatim
out of this file into a scratch tree whose `$PY` is a stub that fails every training launch and
withholds one evaluation artefact per case. The pre-fix bodies under the same harness log
`TRAIN_END … rc=0` and `DONE` for all three cases; the shipped bodies log `rc=42`, one `DONE` for the
complete run and `DONE_FAIL … missing: runs/<run>/eval_source.json` / `… eval_val.json` for the two
incomplete ones, and `pop_active.py` returns only active rows while both `# PARKED(...)` markers
survive to the end of the queue.

## Not included

Datasets and derived masks, `runs/` (checkpoints, `eval_*.json`, `log.jsonl`, curves), `logs/`,
queue files, host paths, and the manuscript itself. Run-level result records accompany the paper as
their own deposit. The `analysis/` directory is what the manuscript points to for the derived
evaluation tables, the figure and table builders and the numeric claims audit; the LaTeX source is
supplied to the journal separately, and `analysis/build_references.py` regenerates the reference list
from `analysis/reference_sources.json`.

Four working scripts are deliberately left out, each for a stated reason: `refaudit.py` reads a
reference-verification file that is not part of this deposit, so it cannot run for a reader; two
early report generators (`dual_report.py` and the selection-gain reader it feeds) are superseded by
`paper_table.py` plus `cellcount.py` and would print tables that no longer match the published ones;
and the two deposit packers themselves hardcode the host paths they exist to strip, so shipping them
would ship the thing the scrubber removes. The shipped files name those two reporters in comments
only — as the historical origin of a predicate, never as an import — and the live predicate is the one
in `gate.py`.

## Every difference from the files that produced the reported numbers

The published files are byte-identical to the working ones after one mechanical step: the path
scrub below is applied by the packer, and the packer fails rather than publishing if any residual
host path, identity or credential-looking string survives. What changed, and what did not:

* **Paths.** Absolute paths became the environment roots above; every default is a placeholder, not
  a location on the author's machine.
* **Table routing.** The three table readers take `$D4_TABLES`, and `paper_table.py`'s output path is
  now derived from `$TARGET`/`$PFX` and guarded: it exits non-zero without writing if a resolved run
  name belongs to another target. Before that guard, a batch that rendered three waves in a row wrote
  rapeseed rows into the wheat table.
* **Reader robustness.** `cellcount.py` prints which artefacts are missing instead of raising;
  the auditors print their own coverage, because a scan that matches nothing passes vacuously —
  including the sign class, which needs U+2212 as well as ASCII `-`, and the canonical set, which
  must be asserted non-empty before its "0 unmatched" line means anything.
* **Receipt routing.** `gate.py` admits a log by content rather than by filename, so an evaluation-only
  ledger counts as a receipt stream; its boundary census deduplicates by run name, so three reads of
  one directory no longer print as three unreadable runs.
* **One criterion line.** `gate.py` required `min(2, len(GROUPS))` passing budget tiers where §2.10
  says two, so a wave that schedules a single tier could reach "GATE MET" on that one tier. The
  threshold is now the literal two, with a printed line saying so and naming the extent. This changed
  no verdict that was published: of the six invocations behind this paper, only the single-tier
  external-validation wave is affected by the expression, and its passing set was empty under both
  readings — the edit added the explanation, not the conclusion.
* **One pricing option.** `cost.py` accepts `LIKE=<arm>` to price an arm that has no finished twin by
  the pace of the class it belongs to (a target-only arm runs at the from-scratch pace, not the
  replay-arm pace, so the old fallback over-priced it by ~2.7×). Unset — the default, and every
  figure in the text — the printed price of each ledger is byte-identical to the booking figure.
* **The launcher repairs** listed in the previous section, checked by execution against a stub
  interpreter rather than by `bash -n`.

None of this touches what is computed: the loss, the training loop, the checkpoint-selection rule,
the group-paired bootstrap (same seed, same NB) and the metric definitions are the code that produced
the reported numbers. Each item above is a *reader*, a *predicate*, a *guard*, or a price label — and
each was verified the same way, by re-running the tables and the six gate invocations over the
deposited `runs/` and `logs/` and diffing: the cells come out identical, and the only printed changes
are the added lines named above.
