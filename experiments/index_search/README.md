# Index search prototype (training-free)

Question: instead of running EAGLE over the whole video for every query, can we index each video once
and answer "where did I last see this?" by searching the index?

`index_search.py` builds a query-independent index per video: DINOv2-base patch features (long side
518 px, 14 px patches, fp16) of every 5-fps frame. A query is the object's patches in the query image
(SAM mask from the box). Each indexed patch is scored by similarity to those patches, a frame's score is
its best patch, the box is the connected region around it, and the response track is picked with EAGLE's
own rule (last peak at least 0.8 × the best). Only Meta's public weights already in the project are used.

`compare.py` runs it on VQ2D val: settings chosen on 40 development clips, reported on the 100 queries
used for the component-box check (one per clip, query frame ≤ 600, seed 0), next to EAGLE
(`eagle-20261114-002928`, the manual test's default model) on the same queries. `ssd_test.py` runs the
manual test's SSD video (IMG_7017, 2026-11-28; the SSD was last seen on frames 53–57).

```powershell
..\cs230-venv\env\Scripts\python.exe experiments\index_search\compare.py      # about 15 min
..\cs230-venv\env\Scripts\python.exe experiments\index_search\ssd_test.py
```

## Results (2026-11-29)

100 VQ2D val queries:

| Method | Query | Succ (%) | stIoU | tIoU |
|---|---|---|---|---|
| EAGLE (paper boxes) | box on a frame | 60.0 | 0.327 | 0.455 |
| EAGLE (component boxes) | box on a frame | **64.0** | **0.344** | **0.455** |
| Index search | box on a frame | 38.0 | 0.086 | 0.211 |
| EAGLE (component boxes) | close-up "photo" | **41.0** | **0.194** | 0.269 |
| Index search | close-up "photo" | 38.0 | 0.091 | **0.273** |

Chosen setting: cosine to the mean prototype, rescaled scores below 0.3 dropped, no crop rule (chosen on
the development clips; the crop rule scored 2 points higher on the report set but tied on development).
Per query, the index found 6 queries EAGLE missed and missed 32 that EAGLE found.

Speed: the index costs 12.5 ms per frame (decoding included) and 1.4 MB per frame; a search takes 0.14 s
for a mean of 271 frames. EAGLE takes about 3 s for 132 frames and grows with the video.

SSD video: with the photo query, the index's answer ends on frame 55 (right) for both the boxed and the
whole photo, where EAGLE answered frames 85–86 and 116–126 (wrong). With a box on frame 14 it answers
frames 13–18 (15–18 with the crop rule), the moment of the query itself, although its boxes are on the SSD
in 4 of the 5 true frames.

## Reading

- Much faster per query, but on video-frame queries clearly less accurate than EAGLE (38% vs 64%), and
  its boxes are coarse (stIoU 0.09 vs 0.34; patches are about 30 px in the original frame).
- On photo queries the gap is small (38% vs 41%), and on the SSD video the index was right where EAGLE
  was wrong: plain appearance matching suffers less from the photo-vs-video gap.
- A frame query matches the frames right next to it best; suppressing only frames up to the query frame
  (run 6's rule) is not enough.
- The development set (65%) was much easier than the report set (38%); 40 clips is a small sample.

Not tried: SAM boxes on the answer frames, a larger backbone (DINOv2-L, not downloaded), object
proposals as in REN / RELOCATE, or using the index to re-rank EAGLE's candidate sightings.
