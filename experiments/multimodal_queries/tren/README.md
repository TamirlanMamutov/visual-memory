# Regular multimodal tests — update 2026-12-01

**Start with the [download checklist and exact locations](DOWNLOADS.md).** It separates saved-result replay from fresh-inference assets, including the team checkpoint, public model files, and preprocessed20-query cache.

This is the **command-line experiment**, with no GUI/server dependency. It
extends the older fixed-image-pool CLIP pilot in the parent folder. The separate
interface is on branch `QT/query-comparison-gui`; it is not included here.

Here “multimodal” means image, text, or image + text (plus optional fallible
context). It does not mean several queries in one video, multiple reference
photos, or recorded audio. The legacy parent-folder speech pilot used synthetic
speech/transcripts; no natural-user speech gain is established.

## What we achieved

All rows below use the same **20 exposed official-training source videos, one
query per source**, and official Ego4D VQ2D **all/all** scoring. Descriptions are
assistant-written from reference crops. These sources may be in the EAGLE
checkpoint's training set, and were reused in development. These are neither
independent validation nor full-benchmark/paper-reproduction numbers.

| Method | stAP25 | tAP25 | Recovery | Success |
| --- | ---: | ---: | ---: | ---: |
| Matched image-only region retrieval + SAM2/EAGLE | 0.3113 | 0.5462 | 30.88% | 65% |
| Detailed description only + SAM2/EAGLE | 0.3083 | 0.5242 | 38.24% | 60% |
| Image + detailed description + SAM2/EAGLE | **0.4987** | **0.6215** | **53.68%** | **70%** |
| Image + short description + SAM2/EAGLE | 0.4115 | 0.4554 | 44.85% | 60% |
| Native EAGLE image control | 0.4734 | 0.5461 | 59.93% | 60% |
| Image + detailed description, two-candidate semantic-margin variant | 0.5361 | 0.6319 | 55.51% | 65% |

Adding detailed text to matched image retrieval: ΔstAP25 **+0.1874**,
post-hoc 400-source-bootstrap 95% interval **[+0.0142, +0.3810]**.
Versus native EAGLE image input: **+0.0253**, interval **[-0.1818, +0.2268]**.
The two-candidate gain over one is **+0.0374**, interval
**[-0.0482, +0.1539]**, while Success falls from 70% to 65%.
Intervals are unadjusted exploratory comparisons on repeatedly used sources.
We do not claim superiority over native EAGLE or the published full benchmark.

The matched image baseline retrieves a region from the history before tracking.
The native control initializes EAGLE directly from the provided visual query.
They are different pipelines; keep both controls and their names.

## Method and input separation

Released **T-REN**, rather than original REN, provides DINOv3 ViT-L/16 + dino.txt
region embeddings. The frozen temporal aggregator uses merge threshold 0.1;
track selection uses the author's 0.18 threshold/top-track fallback and the last
continuous selected window. Within that window, the highest region similarity
provides a seed: image cosine, text cosine, or their product for combined input.
SAM 2.1-large supplies a quality-selected box-prompt mask. A frozen trained EAGLE
checkpoint initializes query memories once and scans the allowed history at
5 fps; window 5 / peak 0.8 extracts the response track. There are no online
memory updates, backbone fine-tuning or new global training in these studies.
Per-query memory initialization still performs the checkpoint's memory fitting.

The text-only branch does **not** use the supplied query image to select its
seed or initialize its tracker. It initializes from a text-retrieved video
region. The image-only branch ignores typed text. Response GT is read only by
the separate scoring command. SAM/EAGLE refinement is our hybrid addition;
its spatial scores are not the released T-REN paper's spatial reproduction.

## Completed experiments and negative findings

The JSON files in [results](results/) retain every reported arm in each
completed study; [SOURCE_MANIFEST.json](results/SOURCE_MANIFEST.json) records
original artifact hashes. These are aggregate exports, not raw licensed data.

| Study | Main observation | Status |
| --- | --- | --- |
| Released T-REN temporal/region-mask box adapter | Combined detailed-query stAP25 0.1135, Recovery 9.56%; limited spatial boxes | Complete, 20 sources |
| Fixed-window spatial refinement | SAM2-box 0.2093; SAM2-box → EAGLE 0.2555; temporal support/confidence held fixed | Complete, 20 |
| Full-history tracking | Combined box variant 0.4987 versus fixed-window/original-confidence 0.2555 | Complete, 20; both window and confidence change in this contrast |
| Short/detailed text and second seeds | Main table above; small/uncertain second-seed improvement | Complete, 20 |
| Per-frame semantic filtering | Example weight0.5 lowers combined-box stAP25 0.4987 → 0.1108 | Complete, harmful; not adopted |
| Cached frame-budget feasibility | 50% cached budget gives 0.4493 versus full 0.4987 | Complete; no measured runtime/latency claim |
| Earlier CLIP image/text/anchor/time fusion | Detailed fusion 0.3803; anchor/time variants also 0.3803; short fusion + time 0.3133 → 0.3352 | Complete, 20; different candidate pipeline |
| Fallible anchor/time controls and hand proxies | Wrong clues sometimes hurt or did nothing; observed-hand fusion 0.3803, assumed-hand 0.3102 versus no-hand 0.3803 | Complete, exploratory; no verified-contact or human-memory claim |
| Older-photo/degraded-query robustness | Metadata bug corrected, but session ended before completed query-level runs | Paused; no accuracy claim |

The full-history/original-confidence combined arm reached 0.4449, and the
fixed-window/model-confidence arm 0.3350. Thus the 0.2555 → 0.4987 change should
not be attributed only to spatial refinement or text. See `full_history20.json`.

The completed historical two-candidate study searched for a diverse second seed
over the full history and compared confidence/semantic-margin selectors. The
portable `run.py --candidates 2` option currently searches within the first
author-selected window, so it is an **exploratory variant**, not exact fresh
reproduction of that historical two-seed result. The cached scientific replay
below exactly rescores the historical result. One candidate is the frozen
primary recipe.

## Running and planned work

See [RUN_STATUS.json](RUN_STATUS.json), a timestamped snapshot rather than a
live monitor. The current **T-REN/SAM2/EAGLE 50-query / 25-source confirmation**
uses frozen image-only, detailed-description-only and combined arms, one seed,
five predeclared clip batches, official all/all scoring, and no context hints.
The initial Recovery cross-check discrepancy was traced to an omitted
intersection subtraction in the independent diagnostic IoU helper. The
original source was archived, the diagnostic was corrected, and all three
first-batch Recovery checks now agree with the unchanged official evaluator.
The local queue has resumed; model settings and saved predictions are unchanged.
No final50-query result is reported here.

Videos/features are shared across queries where legal, with each cutoff kept.
Development is not adapted to interim scores. Earlier REN/CLIP results already
exist on these sources; this is a new-method confirmation, not globally
untouched data. It is separate from the older REN-verifier validation50 and
the completed CLIP-description confirmation50.

A separate **development** context extension is waiting behind that run. It reuses
11 available assistant-observer clues among the old 20 sources. Missing cases
retain the baseline. The fixed soft time/anchor bonuses rerank seeds without
hard truncating the tracking window. They are not genuine user memories or
GT-derived last-sighting times; new context outcomes are pending. Natural
remembered descriptions, recorded speech, actual old photos, absent-object
rejection, and broad latency claims remain unconfirmed.

Priorities: finish the fixed confirmation; then test reliable context and
description specificity on more disjoint sources. Do not promote the best
development setting into a claimed held-out win.

## Reproduce the saved regular test first — no model loading

Use a fresh checkout of branch `QT/ren-reproducible-experiments-20261124`.
The historical parent-folder CLIP and REN-verifier commands remain unchanged.

Obtain `multimodal_completed20_v1` through the private team handoff. It is a
small **scientific** bundle (`bundle.json`, `truth.json`, `SHA256.json`) with
the seven main matched predictions and targets; it contains no videos or
large weights. It is different from the GUI's video replay ZIP. Each recipient
needs authorized dataset access. To export it on the original workspace:

```bash
python -m experiments.multimodal_queries.tren.export_completed \
  --workspace /path/to/CS230 --out /new/private/multimodal_completed20_v1
```

Install the cached-scoring requirements and pin the evaluator as described in
[reproduction](../../reproduction/README.md), then run:

```bash
python -m experiments.multimodal_queries.tren.evaluate \
  --bundle ../multimodal_completed20_v1/bundle.json \
  --truth ../multimodal_completed20_v1/truth.json \
  --evaluator-root ../VQLoC-official \
  --out output/multimodal20/replay.json --bootstrap 400
```

This preserves original query ordering and scores each arm with its own AP
confidence. It checks all seven saved metric rows against their expected
values and resamples **source videos**, retaining all queries from each sampled
source. It does not choose a winner using GT. `--bootstrap 0` skips uncertainty.

## Run new text/image/combined tests from cached T-REN regions

Use the extra dependencies in `requirements-live.txt` in a separate ML
environment. This portable CPU runner currently supports preprocessed cases;
it does not automatically preprocess arbitrary new videos. For more queries,
provide an authorized data catalog and matching T-REN frame/reference caches.
Existing CLIP/DINOv2 caches cannot be substituted.

Copy `config.example.json` to `config.local.json` and set the paths. The catalog
schema is the same `catalog.json` supplied with the private video replay bundle:
`examples`, each with `key`, `metadata` (source, clip UID, image/video relative
paths, cutoff, source offset, original size, reference frame/box, texts) and
saved tracks. Live inference reads metadata/media, not the saved target tracks.
Required weights/sources are pinned in `model_manifest.json`:

- `tren_root/source`: savya08/T-REN commit `0817b0d015a4462756248825eee0c3da5aada37a`.
- `tren_root/dinov3_source`: facebookresearch/dinov3 commit `6876159a11b4df116f30f667f8c9888617df0751`.
- `tren_root/assets`: DINOv3 backbone, dino.txt head, T-REN region encoder and BPE tokenizer named in the manifest.
- `region_cache`: `pilot_cases/<key>/reference.npz` and `frames/<frame>.npz` through cutoff − 1.
- `eagle_source`: a separate visual-memory checkout at `be70872c05353f000cda15726bf5e9fb3788f225`.
- Team checkpoint `eagle-20261111-221053/last.pt`, complete local DINOv2-base snapshot, SAM2.1-large source and checkpoint.
- `output_root`: a new writable directory, outside the repository.

Relative config paths resolve against the config file. No signed model URLs,
tokens, licensed data or checkpoint tensors are committed. Obtain them via
approved author access or the private team handoff. Current inference is CPU,
batch1/four threads; Windows/faster-device numerical parity remains untested.

```bash
python -m pip install -r experiments/multimodal_queries/tren/requirements-live.txt
```

Set `MULTI_QUERY_CONFIG` to your config path before the standalone preflight
(`export MULTI_QUERY_CONFIG=/path/config.local.json` on Mac/Linux,
`$env:MULTI_QUERY_CONFIG='C:/path/config.local.json'` in PowerShell):

```bash
python -m experiments.multimodal_queries.tren.preflight --live
python -m experiments.multimodal_queries.tren.run plan --config /path/config.local.json \
  --keys YOUR_QUERY_KEY --modes image_only description_only combined
python -m experiments.multimodal_queries.tren.run infer --config /path/config.local.json \
  --keys YOUR_QUERY_KEY --modes image_only description_only combined
```

Use `--all` instead of `--keys` for the catalog's fixed cohort. Default text is
the saved detailed description; `--text-level category` or `one_attribute`
changes only that input. To use new independently supplied descriptions, pass
`--descriptions descriptions.json` with an exact mapping of selected keys to
text. Optional `--cues cues.json` maps selected keys to, for example:

```json
{"YOUR_QUERY_KEY":{"time_seconds":12,"uncertainty_seconds":5,
 "anchor_description":"a metal sink","relation":"left_of","confidence":0.5,
 "provenance":"user_supplied_uncertain_memory"}}
```

Do not label assistant-generated or label-derived clues as actual user memory.
Unknown hints should be omitted. Context adds separate description/combined
context arms; original appearance-only arms remain unchanged. Each job retains
request/source hashes, seeds, masks, traces, logs and predictions. The runner
refuses configured active background jobs, uses an execution lock, and runs
one model subprocess at a time with resource checks and a per-query time cap.
Create `PAUSE` in output_root to stop at the next check. If an OS crash leaves
`execution.lock`, check that its PID is gone before manually removing it.

For a fresh run on the same scientific cohort, add
`--predictions /path/to/RUNID_results.json` to the evaluation command. Partial
or mismatched query coverage is rejected. To score another cohort, prepare its
matching query metadata and independently held targets; keep tuning and
confirmation sources separate.

## Verification and boundaries

Published evidence is reconciled with the original completed result files.
The scientific replay checks all four metrics on all seven main arms; source
bootstrap is independently runnable. The portable core changes paths/imports,
not the tested one-seed selection/tracking equations. New portable full live
inference has not been rerun during the ongoing confirmation. Historical
exploratory sweeps beyond the seven scientific-replay arms are provided as
aggregate results/provenance, not claimed as fully portable fresh reruns.

This branch update contains no GUI files, model weights, private descriptions,
query-level targets, video, image, or feature tensors. It changes no teammate
training/evaluation/GUI source. The separate interface branch is for inspection;
this branch is for regular experimental testing and results.
