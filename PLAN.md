# PLAN: Football Object Detection & Tracking

Detect players, referees and the ball in match video, track them, split players into two teams, and show the results in a Streamlit dashboard. Portfolio project: clean, reproducible, honest metrics.

## 0. Working rules for Claude Code

1. Do **one stage per session**, then stop and wait for approval.
2. Start by reading this file and listing the repo. Never overwrite existing work without asking.
3. Give a plan of 5 lines or fewer, then implement and test.
4. Never invent data or metrics. Synthetic fixtures are allowed in `tests/` only. A result that has not been measured is written "not measured yet".
5. Stay on the stack in section 1. Do not swap YOLO11n or ByteTrack.
6. No absolute local paths. All settings live in `src/utils/config.py`.
7. Git commits: no AI co-author or attribution lines. Do not add a LICENSE file unless asked.
8. End each stage by updating section 5 (Status), then report in 15 lines or fewer: files, tests run, results, issues, what the user must do.

**Save tokens**
- Read only the files the current stage needs. Never print images, label files, datasets, `.ipynb` outputs or full training logs; use counts, `head` or `tail -20`.
- Do not train locally, use subagents, or browse the web unless blocked.
- Run `pytest -q` on the relevant test file, and the full suite once at the end of the stage.
- Edit files in place instead of rewriting them. No extra docs beyond the README.

## 1. Stack

Python 3.10+, PyTorch, Ultralytics (YOLO11n), OpenCV, NumPy, Pillow, scikit-learn (K-Means), Supervision (drawing), Pandas, Plotly, Matplotlib, Streamlit, imageio-ffmpeg (H.264 export), pytest. Training runs on a Kaggle GPU.

Pin the versions that were actually tested in `requirements.txt`. Kaggle keeps its preinstalled PyTorch: use a separate `requirements-kaggle.txt` without torch.

## 2. Structure

```text
football-object-tracking/
├── data/{raw,processed}/          # gitignored
├── notebooks/{kaggle_train_people,kaggle_train_ball}.ipynb  # thin: only call repo code
├── training/{train.py,evaluate.py}
├── models/                        # best_people_YOLO.pt, best_ball_YOLO.pt
├── src/
│   ├── data/{dataset_inspection,preprocessing}.py
│   ├── detection/detector.py
│   ├── tracking/{tracker,team_classifier,ball_tracker}.py
│   ├── visualization/{annotator,analytics}.py
│   ├── pipeline.py                # process_video(), used by CLI and dashboard
│   └── utils/{config,helpers}.py
├── app/streamlit_app.py
├── outputs/{videos,analytics,reports}/  # gitignored, except small README examples
├── tests/
├── requirements.txt, requirements-kaggle.txt, .gitignore, README.md
```

## 3. Dataset

| Folder in `data/raw/` | Source | Listed size | Listed license |
|---|---|---|---|
| `roboflow-football` | https://universe.roboflow.com/footballai-xndiy/football-players-ball/dataset/6 (v6, "1920px_no augmentation" export) | 1,487 images (verified in Stage 1) | CC BY 4.0 (verified in Stage 1) |

Sizes, classes and licenses are **unverified claims** until Stage 1 reports on the real files. Use this dataset only; do not add others.

Final classes: `0 player`, `1 referee`, `2 ball`.

From the cleaned dataset, write two YOLO datasets with **identical images and splits**:
- `people`: `0 player`, `1 referee`
- `ball`: `0 ball`. Images without a ball stay as background with an empty label file. Report how many there are and save a sample sheet, because visible but unlabelled balls would hurt training.

- **Map by class name, never by source ID.** The export may order IDs differently. Goalkeeper, if present, becomes player. Stop with an error on any unknown name.
- If the export has no class names, do not guess: save a contact sheet of sample boxes per ID and ask the user.
- Convert polygon labels to boxes. Clip boxes slightly outside the image; drop zero-area or malformed ones and count them.
- Drop exact duplicates (file hash) and link near-duplicates (perceptual hash) across the whole dataset, including its original splits.

**Splits (70/15/15), without leakage**
- Ignore the splits that ship with the dataset and rebuild them.
- Group images by match or video when the filename shows it, by Roboflow original name (the part before `.rf.`), and by near-duplicate cluster. A whole group goes to one split.
- If the export contains augmented copies, keep them out of val and test.
- Fixed seed. Check that every split contains all three classes. Report what provenance could not be identified.

## 4. Stages

### Stage 1: Setup and data pipeline
Build the structure, config, and `src/data/`: inspect, clean, map, group, split, write one `data.yaml` each for `people` and `ball`.
- Dataset discovery takes a root folder and finds the dataset by content (images, labels, yaml), not by folder name. The same code runs locally and under `/kaggle/input/`, including nested folders.
- Report to `outputs/reports/`: JSON plus a short Markdown file with image counts, dimensions, class distribution, box sizes (ball size in pixels especially), invalid or missing labels, duplicates, and licenses with attribution.
- **Done when:** tests pass on small synthetic fixtures (mapping, invalid labels, duplicates, no group across splits), and the report is produced from the real dataset if it is in `data/raw/`. If it is missing, say so and ask for it.

### Stage 2: Kaggle training
`training/train.py`, `training/evaluate.py` (both take `--target people|ball`) and two notebooks that can run on Kaggle at the same time.
- Each notebook clones the repo from `REPO_URL` (default `https://github.com/i710M3D/football-object-tracking`) at a fixed `REPO_REF`. If cloning fails, it looks for an attached copy of the source. The notebooks differ only in their target and contain no duplicated logic.
- Run All does: install, GPU check, discover data, Stage 1 pipeline, train, evaluate, export, list files. Missing GPU, internet or dataset gives a clear error telling the user which setting to fix.
- A `SMOKE_TEST` flag (off by default) runs 1 epoch on a small subset to validate everything cheaply before the real run.
- **Two specialised YOLO11n models, both at `imgsz=1280`:** `people` (player, referee) and `ball`. Each starts from the pretrained weights. Splits must be deterministic so both notebooks build the same ones; save a split manifest with its hash. Use validation for model selection and the test set once at the end.
- Defaults: pretrained `yolo11n.pt`, 100 epochs, patience 20, automatic batch on one GPU, default optimizer, horizontal flip, mosaic, small `hsv_h`, moderate `hsv_s`/`hsv_v`, no vertical flip. Images stay RGB.
- Save checkpoints and support resume, since Kaggle sessions are time-limited.
- Outputs in `/kaggle/working/`: `best_people_YOLO.pt` or `best_ball_YOLO.pt`, per-class precision, recall, mAP@50 and mAP@50-95, confusion matrix, PR curves, training plots, `data.yaml`, dataset reports, and one `results_<target>.zip`.
- **Done when:** the scripts pass a tiny local CPU check and both notebooks are valid. Then **stop**: the user runs them on Kaggle and puts both weights in `models/` and the metrics in `outputs/reports/`.

### Stage 3: Detection and tracking
- **Detector:** runs the people and ball models once each per frame, remaps their IDs to the final classes (the ball model's 0 becomes 2), and merges the results, returning boxes, class IDs and confidences; empty frames return empty arrays. Both models run at 1280.
- **Thresholds:** run both models at a low confidence (about 0.1), then filter per class. ByteTrack needs the low-score boxes to survive occlusions, and the ball needs a lower threshold than players.
- **ByteTrack** on players and referees only. Use the implementation in the pinned Ultralytics version, fed from the detector's output so the people model does not run twice. Set the track buffer from the video FPS. Smooth each track's class by majority vote so a player does not flicker to referee.
- **Scene cuts:** detect hard cuts by histogram difference, then reset the tracker and the ball filter. IDs are not continuous across cuts; document it.
- **Teams:**
  - Crop the torso (central upper part of the box) and mask out pitch-coloured pixels.
  - Features in HSV, with hue encoded as sin/cos weighted by saturation, because hue is circular and unreliable on white, black or grey shirts.
  - Fit K-Means (k=2) once on crops sampled from the start of the video, then freeze it so team labels never swap.
  - Majority vote per track ID. Crops far from both centres become `unknown` (often goalkeepers). Referees are excluded.
- **Ball:** pick the best candidate by confidence and distance to the prediction; constant-velocity Kalman filter (`cv2.KalmanFilter`); reject impossible jumps; estimate for at most about 0.5 s, then mark it lost. Every position carries `source = detected | estimated`.
- **Done when:** unit tests pass (empty frames, stable IDs on synthetic motion, team separation, ball gap and reset), and a short real clip has been checked by looking at a few saved frames.

### Stage 4: Video output and analytics
- `process_video(input, output_dir, config, progress_callback)` in `src/pipeline.py`, plus a small CLI. Stream frames; never load the whole video in memory.
- Drawing: one fixed colour each for team A, team B, unknown, referee and ball. Small labels. Ball trail solid when detected, dashed or hollow when estimated.
- **Export H.264 MP4** through imageio-ffmpeg. OpenCV's default `mp4v` often does not play in browsers, so the dashboard would show a blank video.
- Files: `tracks.csv` (frame, time, id, class, team, box, confidence), `ball.csv` (with `source`), `summary.json`.
- Analytics: players and referees per frame, ball detection rate (detected, estimated, lost), unique track IDs, team distribution, track durations, ball trajectory, confidence statistics.
- Label unique IDs as "track IDs", not "number of players": ID switches inflate them. Ball trajectory is in image pixels and includes camera motion. No possession, speed or distance.
- **Done when:** an end-to-end run on a short real clip works and the CSV, JSON and video frame counts agree.

### Stage 5: Streamlit dashboard
- Upload or pick a sample video, choose settings, run with a progress bar, watch and download the result.
- Analytics tab with Plotly: counts over time, team distribution, track durations, ball status and trajectory.
- Model tab: real metrics loaded from `outputs/reports/`; hidden if the file is missing.
- No processing logic in the app. Cache the model, keep results in session state, use temporary files, and show clear errors for missing weights or unreadable videos.
- **Done when:** the app starts and a full upload-to-download run works.

### Stage 6: Final checks and README
- Full test suite, a fresh-environment install, and FPS measured on the actual machine (state the hardware).
- README: overview, demo GIF, architecture diagram (Mermaid), stack, dataset with attribution, training method, real results table (people model and ball model, per class), methods for tracking, teams and ball, install, run, dashboard, limitations, improvements.
- State that tracking quality was checked visually: MOTA, IDF1 and HOTA need labelled video, which this project does not have.
- Note that Ultralytics is AGPL-3.0, which matters if the project is ever reused commercially.
- Weights: commit if small enough, otherwise use a GitHub Release.

## 5. Status (update at the end of every stage)

| Stage | State | Key results, decisions and open issues |
|---|---|---|
| 1 Data pipeline | done, approved | Real export is Roboflow `footballai-xndiy/football-players-ball` v6 (user confirmed; section 3 updated), CC BY 4.0, 1,487 images, all 1280x720 despite the "1920px" title. No label issues, no duplicates, 2 empty images. Rebuilt splits 1041/223/223 (seed 42), every class in every split. No match ID in filenames; frame numbers grouped in 1,400-frame blocks (104 groups) against temporal leakage. Ball median 15x16 px; 313 images (21%) have no ball; user checked the sample sheet: none show a visible ball, kept as background. Generated `data.yaml` holds an absolute path (per machine, gitignored). |
| 2 Kaggle training | done | Trained on Kaggle (same split manifest `3f1382d6` for both runs). Test set, measured once: people mAP@50 / mAP@50-95: player 0.975 / 0.827, referee 0.947 / 0.759 (early stop at 88 epochs); ball 0.876 / 0.558, recall 0.790 (early stop at 51 epochs). Weights in `models/`, metrics in `outputs/reports/results_*`. |
| 3 Detection and tracking | done, approved | Detector (both models at 1280, conf 0.1, class map by name, cross-class NMS for people), ByteTrack (pinned Ultralytics, buffer from FPS, class majority vote, ID-safe reset on scene cuts), frozen K-Means teams, Kalman ball. 33 tests pass. Checked on two SoccerNet tracking clips with ground truth (internal use only; their public-display terms are unclear): tracker and ball settings tuned on SNMOT-132, held-out SNMOT-192: people recall 0.91, precision 0.93, IDF1 0.70, 51 ID switches in 30 s; teams 0.98 consistent and the two GT teams separate fully; ball detected in 88% of frames (median error 2.4 px). Known limitation: the referee class does not generalise to other kits (black-kit referee detected as a player), and the referee test mAP is optimistic because train and test come from the same broadcast. GPU: RTX 2060, 16.2 fps for the full pipeline at 1080p (CPU 4.3 fps). |
| 4 Video and analytics | done, approved | `process_video()` + CLI (`python -m src.pipeline VIDEO --device 0`) streams frames in two passes (analyse, then render with each track's final class and team so colours never flicker) and writes H.264 `annotated.mp4` (imageio-ffmpeg), `tracks.csv` (final per-track team), `ball.csv` (detected/estimated/lost), `summary.json` (per-frame counts, ball rates, track IDs, teams, durations, confidence). Annotator: fixed colours per team/referee/ball, ellipses + ID labels, ball trail solid when detected, dotted when estimated. 38 tests pass. Internal check on SoccerNet SNMOT-192 (30 s, RTX 2060): video, CSVs and JSON all 750 frames; ball detected 661 / estimated 74 / lost 15; 67 track IDs (ID switches inflate this); 8.3 fps for both passes. Limitations: the black-kit referee is detected as a player and drawn in a team colour (referee class learned only from one yellow kit; its shirt colour is not far enough from the teams to mark it unknown); team colours are labels, so team A's colour can differ from its real kit colour. |
| 5 Dashboard | done, approved | `streamlit run app/streamlit_app.py`. Sidebar: upload or sample from `data/raw/clips/`, device (GPU/CPU), max seconds, ball confidence; progress bar over analysis and rendering. Tabs: Video (headline metrics, H.264 player, downloads of MP4/CSVs/JSON/zip), Analytics (Plotly: people per frame, team split, track durations, ball status, ball trajectory in pixels, data tables), Model (real test/val metrics, hidden if missing). No processing logic in the app (charts in `src/visualization/charts.py`); cached detector, session-state results, temp files removed on the next run, clear errors for missing weights or unreadable videos. Chart colours validated for lightness, chroma and colour-blind separation. 41 tests pass incl. an app start-up test; full upload-to-download run checked via Streamlit AppTest (100 frames, 5 downloads, 5 charts, no errors). |
| 6 README and checks | done, awaiting approval | README with demo image (pipeline on held-out CC BY 4.0 test images), Mermaid architecture, stack, dataset attribution, training, real per-class test results, speed on the actual machine (i7-10750H, 16 GB, RTX 2060: 11.2 fps analysis, 8.4 fps with video, CPU 2.7 fps), tracking-quality note (checked visually; internal SoccerNet ground-truth check, not official metrics), install, run, dashboard, limitations, improvements, AGPL-3.0 note. Fresh-environment install from requirements.txt (+ cu132 torch) passed all 41 tests. Weights stay local by user choice (README explains how to train them). |

## 6. What the user provides

1. **Before Stage 1:** the Roboflow dataset, exported in YOLO11 format (needs a free account) and unzipped in `data/raw/roboflow-football/`. Choose a version without added augmentation and without downsizing, if there is one.
2. **Before the Kaggle run:** a public GitHub repo with Stages 1 and 2 pushed; the dataset uploaded to Kaggle as a private dataset and attached to both notebooks; in the notebook settings, GPU and Internet both on (Kaggle may ask for phone verification).
3. **Before Stage 3:** both trained weights in `models/`, the metrics in `outputs/reports/`, and a 10 to 30 second broadcast-style clip that may be shown publicly.
