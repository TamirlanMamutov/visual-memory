# Image / description / context comparison GUI

**Start with the [download checklist and exact locations](DOWNLOADS.md).** It separates saved-result replay from fresh-inference assets, including the team checkpoint, public model files, and preprocessed20-query cache.

Separate experimental application. The repository's existing EAGLE GUI, start
files and default model remain unchanged. Run this on port **8781**; the original
GUI uses its own port. This version is for a browser on the same computer,
without phone/QR or arbitrary-video upload support yet.

## Start by viewing saved results

1. Check out branch `QT/query-comparison-gui` in a separate clone or worktree.
2. Get the **private query-GUI replay bundle** from the experiment owner.
   Code alone has no videos, query crops, annotations, features or weights.
   Only teammates with the required dataset/model access should receive them.
3. Copy `config.example.json` to `config.local.json`. Set `data_root` to the
   extracted bundle and `output_root` to a new writable folder. Relative paths
   are resolved against the config file. Windows accepts forward slashes.
4. Use Python **3.10+**. Saved replay needs only Python's standard library:

   ```bash
   python experiments/query_compare_gui/preflight.py
   python experiments/query_compare_gui/launch.py
   ```

   From the experiment folder you can instead double-click
   `Start-Description-Compare.command` (Mac; first time right-click → Open),
   or `Start-Description-Compare.cmd` (Windows). A browser opens at
   `http://127.0.0.1:8781/`. Keep its terminal open; Ctrl+C stops only this server.
   If 8781 is occupied, run `launch.py --port 8782`.

**Saved replay does not apply edited text or hints.** It shows the original
frozen description and stored tracks. Live buttons explain what is missing.
No account/API key or cloud service is required by the GUI.

## Run new descriptions and optional hints

Live inference uses released **T-REN / DINOv3 + dino.txt** region features,
SAM 2.1-large seed masks, and one frozen trained EAGLE checkpoint. It is not
the original REN/DINOv2 baseline, nor the teammate's ensemble/SAM-extension GUI.

Use a separate ML environment or the existing team environment with the extra
packages in `requirements-live.txt`. Python 3.10–3.12 and PyTorch 2.5+ are the
intended setup; the original laptop uses Python 3.12.14 / Torch 2.5.1 CPU. The
portable code is tested for replay, path handling and matched calculations;
the full live pipeline has not yet been rerun on Windows or another laptop.

Set these paths in `config.local.json`:

| Setting | Required artifact |
| --- | --- |
| `data_root` | Private replay catalog and selected videos/crops |
| `region_cache` | Existing T-REN `pilot_cases/<key>/reference.npz` and `frames/0.npz` … up to cutoff − 1 |
| `tren_root` | T-REN checkout in `source/`, DINOv3 checkout in `dinov3_source/`, released weights/tokenizer in `assets/` |
| `eagle_source` | Separate checkout of this repository at `be70872c05353f000cda15726bf5e9fb3788f225` |
| `eagle_checkpoint` | Team checkpoint `eagle-20261111-221053/last.pt`, not an arbitrary newer model |
| `dinov2_backbone` | Complete local Hugging Face `facebook/dinov2-base` snapshot, including config and weights |
| `sam_source` | SAM 2.1 package checkout containing `sam2/build_sam.py` |
| `sam_checkpoint` | `sam2.1_hiera_large.pt` |
| `output_root` | New directory for jobs, logs and temporal-aggregation caches |

Pin the two external source checkouts (do not change the original GUI checkout):

```bash
git clone https://github.com/savya08/T-REN.git /your/models/tren/source
git -C /your/models/tren/source checkout 0817b0d015a4462756248825eee0c3da5aada37a
git clone https://github.com/facebookresearch/dinov3.git /your/models/tren/dinov3_source
git -C /your/models/tren/dinov3_source checkout 6876159a11b4df116f30f667f8c9888617df0751
git clone https://github.com/TamirlanMamutov/visual-memory.git /your/eagle-gui-runtime
git -C /your/eagle-gui-runtime checkout be70872c05353f000cda15726bf5e9fb3788f225
```

`tren_root/assets/` must contain:

- `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`
- `dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth`
- `tren_region_encoder.pth`
- `bpe_simple_vocab_16e6.txt.gz`

Obtain weights through the authors' approved access routes / private team
handoff. No signed URLs, secrets or licensed assets belong in Git.
`model_manifest.json` records the tested commits and available checksums.
Do not substitute DINOv2/CLIP caches for these DINOv3 region features.
`dependency_dirs` is optional for an existing local package layout; a normal
environment can leave it empty.

```bash
python -m pip install -r experiments/query_compare_gui/requirements-live.txt
python experiments/query_compare_gui/preflight.py --live
# Optional full checkpoint read/checksum check; no model is loaded:
python experiments/query_compare_gui/preflight.py --live --hash-weights
python experiments/query_compare_gui/launch.py --live
```

These `python` commands must use the ML environment. For a double-click live
launcher, set `QUERY_GUI_PYTHON` to that environment's Python executable and
pass `--live` from a terminal. Replay remains the default to avoid unintended
model work. Live inference currently preserves the **CPU** implementation,
batch 1 / four threads; it does not automatically switch to CUDA or MPS.

Workflow: select an example → run image only → enter appearance text → run
description only → compare all three. Expand **Optional context hints** to add
approximate sighting time (seconds within the clip), time uncertainty, a nearby
recognizable object, and near/left/right/above/below relation. Context adds
separate rows; the three appearance-only controls stay unchanged. It softly
ranks seeds within the existing candidate pool. It cannot recover a target
that is missing from that pool. Hints may be wrong; this extension is exploratory.
It does not parse recorded speech or infer genuine human memories.

One search at a time, stage subprocesses sequential, no global training or
online memory updates. Model workers do not read response GT. Each job saves
its exact request, source hashes, seeds, masks, traces, logs and result beneath
`output_root/jobs/`. Default timeout is 900 seconds. Disk minimum 20 GiB,
process peak RSS 10 GiB where supported, Mac battery minimum 20%. A `PAUSE`
file in `output_root` stops workers at their next resource check.

`background_locks` can name same-machine evaluation lock files, for example
`[{"path":"/absolute/run/queue.lock","label":"50-query confirmation"}]`.
Live buttons then stay disabled while the owning process exists. Availability
checks run every 15 seconds without model work; saved results remain usable.

## What the scores mean

- **Mask confidence:** tracker score, not a calibrated correctness probability.
- **Track IoU (GT):** spatial-temporal tube overlap with the selected benchmark
  target. **Recovery (GT):** fraction of its annotated frames with box IoU ≥ 0.5.
  These are post-prediction diagnostics, not per-query AP. They are N/A if GT is
  missing; arbitrary descriptions of another object do not share that target.
- The dashed white target box / annotated-last-seen button are debugging aids.
  Never use these displays to author blinded confirmation hints.
- The aggregate table is **20 exposed development sources**, assistant-written
  descriptions, possible EAGLE training overlap, and repeated experimentation.
  It is not a held-out/full-benchmark or real-user performance claim.

On those 20 sources, matched image / detailed description / combined stAP25
were **0.3113 / 0.3083 / 0.4987**. The native EAGLE image control was **0.4734**;
the combined-vs-native gain was not established by the source bootstrap.
Two candidates were exploratory (0.5361), with uncertain gain. The separate
50-query confirmation is still running as of this handoff; no result is assumed.

## Export / share the private replay bundle

On the experiment owner's existing workspace:

```bash
python experiments/query_compare_gui/export_replay.py \
  --workspace /path/to/CS230 --output /new/private/query-gui-data --copy-media
```

This includes the existing 20 development examples, saved three-mode tracks,
reference crops, required videos and evaluation-only GT. It never exports
checkpoints, region features, private absolute paths or signed URLs.
Metadata-only is the default if `--copy-media` is omitted; it is **not** a
complete replay bundle until the listed media are supplied. `--hardlink-media`
avoids another physical video copy on the same disk; archive its output before
transfer, and do not modify the linked media. Optional `--keys <key> ...`
creates a smaller demonstration bundle. The manifest lists sizes and crop
hashes; large video hashes are not claimed to have been computed.

Keep the bundle / checkpoints / caches in a **new private handoff folder**,
outside the public repository. Dataset/model licenses still apply. Teammates
who want only saved comparison need the replay bundle, not model weights.
Those wanting live edited inputs also need the listed sources, checkpoints
and corresponding T-REN region cache. No full Ego4D download is needed.

## Discuss integration later

Keep this experiment separate while reviewing correctness and usability.
Potential integration points: the description/context form, a shared result
schema, scored alternative tracks, and GT diagnostics. Preserve the original
GUI's upload, phone authentication and model selection. A future integration
should add an explicit backend choice, compare identical inputs/checkpoints,
and avoid labelling the two different image baselines as the same method.
