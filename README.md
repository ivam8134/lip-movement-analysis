# Lip Movement Analysis

Intelligent lip detection and movement analysis in video sequences.

The system finds the face in each video frame, locates the mouth, extracts
the upper and lower lip contours, and tracks them across frames. Later stages
will turn the tracked lip shapes into spatiotemporal features (mouth opening,
width, aspect ratio, area, speed) to describe lip dynamics during speech.

## Project plan

| Step | What | Status |
|------|------|--------|
| 1 | Face + lip detection and temporal tracking | done (this code) |
| 2 | Per-frame lip features plotted over time | to do |
| 3 | Small classifier on the features (optional) | to do |
| 4 | Report | to do |

## How step 1 works

1. **Face detection and landmarks.** MediaPipe Face Landmarker (a small CNN
   that runs in real time on a CPU) detects the face and predicts 478 3D
   facial landmarks per frame. It runs in video mode, so it tracks the face
   from frame to frame instead of detecting from scratch each time.
2. **Lip extraction.** 40 of those landmarks describe the lips: 20 on the
   outer contour and 20 on the inner contour (the edge of the mouth
   opening). Together they separate the upper lip from the lower lip. The
   indices are in [`lipmotion/landmarks.py`](lipmotion/landmarks.py).
3. **Temporal smoothing.** Raw landmarks jitter by a pixel or two between
   frames. A One Euro filter ([Casiez et al., 2012](https://gery.casiez.net/1euro/))
   smooths them: strongly when the lips are still, lightly when they move
   fast, so speech movements are not blurred. If the face is lost for a few
   frames the last position is held, and a scene cut resets the filter.
4. **Outputs.** An annotated video (face box, mouth box, outer lip in red,
   inner lip in yellow), a CSV of the 40 lip points per frame (smoothed and
   raw), and optionally a 96x96 video cropped on the mouth, which is a
   ready-made input for a deep learning model later.

## Folder structure

```
lip-movement-analysis/
├── lipmotion/            # the Python package
│   ├── landmarks.py      # lip landmark indices
│   ├── smoothing.py      # One Euro filter
│   ├── tracker.py        # LipTracker: face -> lip points, smoothed over time
│   ├── draw.py           # drawing the annotations
│   └── track.py          # command-line script
├── notebooks/
│   └── colab_quickstart.ipynb
├── tests/                # unit tests (pytest)
├── data/                 # put your input videos here (not committed)
├── models/               # face_landmarker.task, downloaded automatically
├── outputs/              # results are written here (not committed)
└── requirements.txt
```

## Setup (your own computer, CPU only)

Needs Python 3.9 or newer.

```bash
git clone https://github.com/ivam8134/lip-movement-analysis.git
cd lip-movement-analysis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The face landmarker model (about 3.7 MB) is downloaded into `models/` the
first time you run the tracker.

## Usage

Put a video of a talking face in `data/`, then:

```bash
python -m lipmotion.track --input data/my_video.mp4
```

Results land in `outputs/`:

- `my_video_lips.mp4`: the annotated video
- `my_video_lips.csv`: one row per frame with `frame`, `time_s`, `detected`,
  then `smooth_x0, smooth_y0, ... smooth_x39, smooth_y39` and the same for
  `raw_`. Points 0 to 19 are the outer lip, 20 to 39 the inner lip, in pixels.

Useful options:

| Option | Effect |
|--------|--------|
| `--crops` | also write `my_video_mouth.mp4`, a 96x96 video of the mouth region |
| `--show-raw` | draw the unsmoothed points too (blue dots), to see the effect of smoothing |
| `--no-smoothing` | turn smoothing off |
| `--min-cutoff 0.5` | smoother (more lag); default 1.0 |
| `--beta 0.1` | less lag on fast movement; default 0.05 |
| `--resize-width 640` | downscale large videos first, faster on a CPU |
| `--max-frames 300` | only process the first 300 frames |
| `--input 0 --show` | use the webcam with a live window (press `q` to quit) |

Speed: about 90 frames per second on a 720x528 video using a few CPU cores,
so a GPU is not needed.

### From Python

```python
import cv2
from lipmotion import LipTracker

cap = cv2.VideoCapture("data/my_video.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 30
with LipTracker() as tracker:
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lip = tracker.process(frame, i, i / fps)
        if lip.smoothed is not None:
            outer, inner = lip.smoothed[:20], lip.smoothed[20:]   # (20, 2) each
        i += 1
```

## Google Colab

Open [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb)
in Colab (File > Open notebook > GitHub, paste the repo URL). It installs the
requirements, lets you upload a video, runs the tracker and plays the result
in the notebook. The default CPU runtime is enough.

## Tests

```bash
python -m pytest tests
```

## Troubleshooting

- `OSError: libEGL.so.1` on a headless Linux machine: install the EGL
  library with `sudo apt-get install libegl1`. Colab, Windows and macOS
  already have it.
- The output video does not play in a browser: OpenCV writes MPEG-4 Part 2
  (`mp4v`). Convert it with
  `ffmpeg -i outputs/x_lips.mp4 -vcodec libx264 outputs/x_lips_h264.mp4`
  (the Colab notebook does this for you).
- Face not found: the face should be fairly frontal and at least about 100
  pixels wide. Try a lower threshold by passing `min_confidence=0.3` to
  `LipTracker`.
