# Football Object Detection & Tracking

Detect players, referees and the ball in broadcast football video, track them across frames, split players into two teams by shirt colour, and explore the results in a Streamlit dashboard.

![Pipeline output on two held-out test images](docs/demo.jpg)

*Pipeline output on two held-out test images (Roboflow dataset, CC BY 4.0). Ellipse colours: blue = team A, red = team B, yellow = referee; green dot = ball. Team colours are labels, not the shirt colours. On still images there is no tracking, so the numbers are per-image indices, not track IDs.*

## What it does

- **Detection:** two YOLO11n models at 1280 px: one for players and referees, one for the ball (about 15 px wide, so it gets its own model).
- **Tracking:** ByteTrack keeps an ID per person. A track keeps one class (majority vote), and the tracker resets at hard scene cuts while IDs stay unique.
- **Teams:** torso crop, pitch pixels masked out, HSV colour features, K-Means (k = 2) fitted on the first 3 s and then frozen. A crop far from both teams votes `unknown`. Each track's team is the majority of its votes.
- **Ball:** a Kalman filter rejects impossible jumps and estimates the position for up to 0.5 s when the ball is not detected, then marks it lost. Every position is tagged `detected`, `estimated` or `lost`.
- **Outputs:** an annotated H.264 video plus `tracks.csv`, `ball.csv` and `summary.json`, from the CLI or the dashboard.

## Architecture

```mermaid
flowchart LR
    V[Video] --> F[Frame]
    F --> SC{Scene cut?}
    SC -- yes --> R[Reset tracker and ball filter]
    SC --> D1[People model<br/>YOLO11n]
    SC --> D2[Ball model<br/>YOLO11n]
    D1 --> BT[ByteTrack<br/>IDs and class vote]
    BT --> TC[Team classifier<br/>shirt colour K-Means]
    D2 --> KF[Kalman ball filter]
    TC --> T[(tracks.csv)]
    KF --> B[(ball.csv)]
    T --> S[(summary.json)]
    B --> S
    T --> AN[Annotator<br/>second pass]
    B --> AN
    AN --> MP4[annotated.mp4]
    S --> UI[Streamlit dashboard]
    MP4 --> UI
```

The video is processed in two passes: the first analyses every frame and writes the tables, the second draws each track with its **final** class and team, so colours never flicker.

## Stack

Python 3.11 · Ultralytics YOLO11n · ByteTrack (Ultralytics) · OpenCV · scikit-learn · Supervision · imageio-ffmpeg · pandas · Plotly · Streamlit · pytest. Exact versions are pinned in `requirements.txt`.

## Dataset

[Football Players & Ball, version 6](https://universe.roboflow.com/footballai-xndiy/football-players-ball/dataset/6) by the Roboflow Universe user `footballai-xndiy`, used under **CC BY 4.0**.

- 1,487 images at 1280×720 from one match broadcast: 17,307 players, 1,529 referees and 1,204 balls (median ball box 15×16 px).
- The original splits were replaced by new **70/15/15 splits (1,041 / 223 / 223, seed 42)**. Frames come from one video sampled every 70 frames, so neighbouring frames are kept in the same split (blocks of 1,400 frames) to stop near-identical images leaking from train into test.
- Two derived datasets: `people` (player, referee) and `ball`.

## Training

YOLO11n (COCO-pretrained) fine-tuned on a Kaggle GPU with the two notebooks in `notebooks/`. Settings: imgsz 1280, up to 100 epochs with early stopping (patience 20), AutoBatch, Ultralytics default optimiser and augmentation, no vertical flip. The people model stopped at epoch 88 and the ball model at epoch 51. The test split was evaluated once, after training.

## Results

Held-out test split (223 images):

| Model | Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| people | player | 0.974 | 0.960 | 0.975 | 0.827 |
| people | referee | 0.966 | 0.927 | 0.947 | 0.759 |
| ball | ball | 0.917 | 0.790 | 0.876 | 0.558 |

The test images come from the same broadcast as the training images, so these scores are optimistic for other matches (see Limitations).

**Speed** on a laptop with an Intel i7-10750H, 16 GB RAM and an NVIDIA RTX 2060 (6 GB), full pipeline on 1920×1080 video:

| Device | Analysis only | With annotated video |
|---|---|---|
| RTX 2060 (CUDA) | 11.2 fps | 8.4 fps |
| CPU | 2.7 fps | not measured |

## Tracking quality

No official MOTA, IDF1 or HOTA is reported: those need labelled video, and the training dataset is still images. Tracking was checked visually on match clips.

As an extra internal check, the pipeline was compared with the ground truth of two clips from the [SoccerNet tracking](https://www.soccer-net.org/) test set (not redistributed here), using this project's own matching code rather than the official evaluation tools. On the clip not used for tuning (30 s), against SoccerNet's ground-truth boxes and IDs:
- people recall 0.91 and precision 0.93
- IDF1 about 0.70, with 51 ID switches
- ball detected in 88% of frames, median position error 2.4 px

## Install

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# NVIDIA GPU (tested with CUDA 13.2 builds):
pip install torch==2.15.0+cu132 torchvision==0.29.1+cu132 --index-url https://download.pytorch.org/whl/cu132
```

**Weights** are not in the repository. Train them with the Kaggle notebooks (below), then put `best_people_YOLO.pt` and `best_ball_YOLO.pt` in `models/`.

## Run

```bash
# 1. Data: unzip the Roboflow export (YOLO format) into data/raw/roboflow-football/, then
python -m src.data.preprocessing          # report in outputs/reports/, splits in data/processed/

# 2. Training: run notebooks/kaggle_train_people.ipynb and kaggle_train_ball.ipynb on Kaggle
#    (GPU and Internet on, dataset attached), then copy the two weights into models/

# 3. Process a video
python -m src.pipeline path/to/clip.mp4 --device 0      # --device cpu without a GPU
#    -> outputs/videos/<clip>/annotated.mp4, tracks.csv, ball.csv, summary.json

# Tests
pytest
```

## Dashboard

```bash
streamlit run app/streamlit_app.py
```

- **Sidebar:** upload a video or pick a sample from `data/raw/clips/`, then choose the device, a maximum length and the ball confidence threshold. A progress bar covers analysis and rendering.
- **Video tab:** headline numbers, the annotated video, and downloads for every output.
- **Analytics tab:** people per frame, team split, track durations, ball status over time, and the ball's path in the image.
- **Model tab:** the test and validation metrics above, read from `outputs/reports/`.

## Limitations

- **One broadcast:** all training images come from a single match, so the model has seen one pitch, one camera style and one referee kit (yellow). A referee in another colour, for example black, is detected as a player and gets a team colour.
- **ID switches:** occlusions and missed detections create new IDs, so the dashboard reports "track IDs", not players.
- **Teams are fitted on the first 3 s:** goalkeepers are often `unknown`, people on the touchline can be counted as players, and teams with similar shirt colours are hard to separate.
- **Image pixels only:** ball positions include camera motion. There is no pitch calibration, so no possession, speed or distance.
- **Small ball:** the ball model's recall is 0.79 on the test split; gaps are bridged for at most 0.5 s.

## Possible improvements

- Train on several matches with varied kits, referees and cameras.
- Pitch keypoint detection and homography for a top-down view, speeds and distances.
- Re-identification features (appearance embeddings) to cut ID switches.
- A larger model (YOLO11s/m) or tiled inference for the ball.
- Official tracking metrics on a labelled benchmark.

## License notes

No license file is included yet. Ultralytics YOLO is licensed under **AGPL-3.0**: reusing this project, especially in a commercial or network service, has to meet AGPL terms or use an Ultralytics Enterprise license. The dataset is CC BY 4.0 and requires attribution (given above). SoccerNet data is not included.
