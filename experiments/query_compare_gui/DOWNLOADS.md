# Download checklist for experiments and GUI

The same assets serve both `QT/ren-reproducible-experiments-20261124` and
`QT/query-comparison-gui`. Use separate code checkouts and share the asset
directories through your local config. No new combined-query checkpoint was
trained: inference combines released T-REN weights, SAM2 and the existing
trained EAGLE checkpoint.

## 1. Pick what you want to reproduce

All three ZIPs below are in the restricted team folder:
**[Qiaomiao_Query_GUI_Replay_20261201](https://drive.google.com/drive/folders/1cDinEOna7aThKE3NA17-LEA7hFiGqP_R)**.
Download the matching `.sha256` file too.

**Upload status snapshot (2026-12-01, late evening Pacific):** the scientific
and video replay ZIPs are available. The new region-cache ZIP is still
uploading; wait until it appears as a completed file in Drive before using it.
The Drive listing is authoritative after this snapshot.

| Goal | Download | After extraction / config |
| --- | --- | --- |
| Rescore the seven completed experiment arms | `multimodal_completed20_v1.zip` (~77 KB) | Contains `bundle.json`, `truth.json`, `SHA256.json`; use the regular experiment's `evaluate` command. No weights/video needed. |
| Inspect saved comparisons in the GUI | `query_gui_replay_20261201_v1.zip` (~1.95 GB) | Set `data_root` to the extracted **`query-gui-replay-v1` directory containing `catalog.json`**. No model loading needed. |
| Run new descriptions or optional context on the same20 examples | Both the video replay ZIP and `tren_region_cache20_20261201_v1.zip` (~1.54 GB), plus the weights/sources below | Set `region_cache` to extracted **`tren_region_cache20/pilot_cases`**. The cache contains2,716 frame files plus20 reference files; it is not a model checkpoint. |

The cache applies only to those20 exposed development queries. It does not
include the ongoing50-query confirmation, arbitrary-video preprocessing, or
additional model weights. Dataset/model access requirements still apply to
the private files. Exact byte counts and checksums are in
[download_manifest.json](download_manifest.json).

## 2. Get the exact EAGLE checkpoint already shared by the team

Open **[the existing eagle-20261111-221053 folder](https://drive.google.com/drive/folders/1zXgnZPfwAblpvqmP0eO_4hkC8edhF9VJ)**
and download **`last.pt`**. Its full location is:

```text
CS230 Project / cs230-cache / eagle / checkpoints /
  eagle-20261111-221053 / last.pt
```

Set `eagle_checkpoint` to that local file. Expected size: **13,716,729 bytes**;
SHA-256: `45c4b9bdb8aa28127e392e298eda343dda67362413914dae6f83b8f448f24bef`.
The `iter_*.pt` files and other trained runs are different assets. This guide
does not move or replace any existing Drive file.

## 3. Download the released model components

| Component | Verified source | Save at / config |
| --- | --- | --- |
| T-REN region encoder | [Author's Hugging Face files](https://huggingface.co/savyak2/T-REN/tree/main), file `tren_region_encoder.pth` | `<tren_root>/assets/tren_region_encoder.pth` |
| DINOv3 ViT-L/16 backbone | [Meta's DINOv3 access request](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) and [official release instructions](https://github.com/facebookresearch/dinov3#pretrained-models) | `<tren_root>/assets/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` |
| dino.txt vision head + text encoder | Same Meta-approved DINOv3 release; choose the text-alignment adapter, not another backbone | `<tren_root>/assets/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth` |
| BPE tokenizer | [Official tokenizer download](https://dl.fbaipublicfiles.com/dinov3/thirdparty/bpe_simple_vocab_16e6.txt.gz) | `<tren_root>/assets/bpe_simple_vocab_16e6.txt.gz` |
| SAM2.1 Hiera **large** | [Official `.pt` download](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt), also linked in the [SAM2 instructions](https://github.com/facebookresearch/sam2#download-checkpoints) | Set `sam_checkpoint` to `sam2.1_hiera_large.pt` |
| DINOv2 **base** backbone used by EAGLE | [Pinned Hugging Face snapshot](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415) | Download `config.json` and `model.safetensors` into one directory; set `dinov2_backbone` to that directory |

Recipients obtain DINOv3 access through Meta's own process. Download the two
exact `.pth` files named above using their approved links. Private signed URLs
and tokens are not shared in this repository or the ZIPs. The T-REN HF page
contains the region encoder, not the two Meta files. The runtime expects
these PyTorch checkpoints; a differently formatted Transformers DINOv3
snapshot is not a drop-in replacement.

For the public HF assets, these commands use the
[official download library](https://huggingface.co/docs/huggingface_hub/guides/download):

```bash
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='savyak2/T-REN', filename='tren_region_encoder.pth', local_dir='/YOUR/MODELS/tren/assets')"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='facebook/dinov2-base', revision='f9e44c814b77203eaa57a6bdbbd535f21ede1415', allow_patterns=['config.json','model.safetensors'], local_dir='/YOUR/MODELS/dinov2-base')"
```

Replace placeholder destinations with your paths. Full hashes for the tested
weights/tokenizer are in `download_manifest.json`; verify them after downloading.

## 4. Get the source code and set config paths

These are separate dependencies; cloning the experiment branch alone does
not install them:

```bash
git clone https://github.com/savya08/T-REN.git /YOUR/MODELS/tren/source
git -C /YOUR/MODELS/tren/source checkout 0817b0d015a4462756248825eee0c3da5aada37a
git clone https://github.com/facebookresearch/dinov3.git /YOUR/MODELS/tren/dinov3_source
git -C /YOUR/MODELS/tren/dinov3_source checkout 6876159a11b4df116f30f667f8c9888617df0751
git clone https://github.com/TamirlanMamutov/visual-memory.git /YOUR/eagle-gui-runtime
git -C /YOUR/eagle-gui-runtime checkout be70872c05353f000cda15726bf5e9fb3788f225
git clone https://github.com/facebookresearch/sam2.git /YOUR/MODELS/sam2
```

Set `tren_root=/YOUR/MODELS/tren`, `eagle_source=/YOUR/eagle-gui-runtime`,
and `sam_source=/YOUR/MODELS/sam2`. Use the branch's `requirements-live.txt`
in a separate ML environment. `config.local.json` is your private configuration;
relative paths resolve against its directory. Set `output_root` to a new
writable local directory. See the branch README for CPU support, current
platform limitations, launch commands and resource guards.

## 5. Check the files before model loading

The stdlib-only helper checks presence and sizes; add `--sha256` to stream
full checksums. It does not download files or deserialize any checkpoint:

```bash
# Regular experiment branch:
python experiments/multimodal_queries/tren/verify_downloads.py --config /path/config.local.json --sha256
# GUI branch:
python experiments/query_compare_gui/verify_downloads.py --config /path/config.local.json --sha256
```

Only fresh inference needs that model check. For saved metrics or saved GUI
replay, use the ZIP in step1 and skip the large downloads. The branch-specific
preflight additionally checks source versions, Python dependencies, media and
region-cache coverage. A file check is not a claim of cross-device numerical
parity; fresh inference still needs a small smoke test on the recipient laptop.
