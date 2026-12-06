# Multi Camera Calibration: Finding Where Cameras Are, Without a Checkerboard

EECE 7150, AFR Group 1, Project 3: Calibration on the fly (extrinsics), Camera to Camera, then many cameras.
Presentation: **12/02/2026**

> **In short:** this project finds where 12 cameras are and which way they point by matching spots in their normal video, with no checkerboard, and the answer gets more accurate as more video comes in.

## What this project is about

**Topic:** camera calibration on the fly, for the extrinsics of many cameras.

* **Camera calibration** means finding out the facts about a camera that a
  computer needs before it can measure anything from its pictures.
* There are two kinds of facts. **Intrinsics** are about the lens (zoom, bend
  of the glass). **Extrinsics** are about where the camera sits and which way
  it points. This project is about the **extrinsics**.
* **On the fly** means the calibration happens while the cameras are running
  normally, with no special setup. It keeps getting better as more video
  comes in.
* **Camera to Camera, then many cameras** means we first solve it for two
  cameras, then grow it to a whole group of cameras.

**Why it matters:** robots, self driving cars, motion capture rooms and sports
cameras all use several cameras together. To combine their views (for example
to rebuild a scene in 3D or follow a person from every side), the computer must
know where every camera is. If a camera gets bumped or moved, the old
calibration is wrong. Doing it on the fly fixes this without stopping
everything to wave a checkerboard around.

**What our code does:**

| | |
|---|---|
| **Input** | normal videos from 12 cameras, filmed at the same time, plus each camera's lens settings |
| **Output** | where each camera is and which way it points, all in one shared 3D map |
| **Check** | we compare our answer to the true camera positions from the dataset |

## The problem

We have many cameras looking at the same room. We want to know **where each
camera is** and **which way it is pointing**.

The usual way is to hold a checkerboard in front of the cameras. We do **not**
use a checkerboard. We only use what the cameras normally see: the walls, the
floor, and a person moving around. The answer should also get better the
longer the cameras watch. That is what "on the fly" means.

## The result

We tested on 12 cameras in a dome at Carnegie Mellon (the CMU Panoptic
dataset). The dataset also gives the true camera positions, so we can check
how close we are.

| What we measured | Result |
|---|---|
| Cameras found | **12 out of 12** |
| How far off the pointing direction is | **0.05 degrees** on average |
| How far off the camera position is | **less than 1 cm**, for cameras 1.2 to 5.4 m apart |
| How much video it needs | **13 seconds** to find all 12 cameras |
| Real measurement we give it | only **one** distance between two cameras |

### More tests (December 5)

We also ran the method on more cameras, more recordings, and with parts turned off.
Every number is in `results/experiments/summary.md`.

| Test | Result |
|---|---|
| Run time, 12 cameras | **42 seconds** (first run on new video adds about 4 minutes to find and match spots) |
| Two more recordings (171204_pose1, 161029_sports1) | all cameras found, **under 0.15 degrees and 1.7 cm** |
| 12 other cameras, and all 31 cameras | all found; one camera (00_14) is wrong on 171026_pose1 because it only sees the repeated wall; the rest are **0.02 degrees and 0.3 cm** |
| No pooling over time | **fails**: one frame never gives enough matches |
| Ratio test 0.6 / 0.7 / 0.8 | 0.6 breaks the method; 0.7 and 0.8 work |
| No pair check | still works here, but keeps 25 wrong pairs |

`results/experiments/live_3d.gif` shows the cameras moving into place as video arrives.
Run it all again with `python3 scripts/run_experiments.py` (about 1 hour the first time),
then `python3 scripts/make_experiment_figures.py` for the pictures.

## Pipeline structure

![Pipeline structure](results/pipeline_structure.png)

Make this picture again with `python3 scripts/make_pipeline_figure.py`.

## Flowchart: what happens after recording

```mermaid
flowchart TD
    A["🎥 Videos from camera A and camera B<br/>recorded at the same time"] --> B["Take 1 picture per second<br/>from each video"]
    B --> C["Fix lens bend<br/>using the known lens settings"]

    subgraph S1 ["Step 1: Find the same spots"]
        C --> D["Find spots that stand out<br/>in each picture (SIFT)"]
        D --> E["Pair up the same spot<br/>in camera A and camera B"]
    end

    subgraph S2 ["Step 2: Place camera B from camera A"]
        E --> F["Try many small random groups of spots,<br/>keep the answer most spots agree with<br/>(5 point method + RANSAC)"]
        F --> G["Polish the answer"]
        G --> H["Result: which way B is turned<br/>and the direction to B<br/>(no distance yet)"]
    end

    subgraph S3 ["Step 3: Get better on the fly"]
        H --> I{"New frame<br/>arrives?"}
        I -- "yes" --> J["Add its new spots<br/>to all the old ones"]
        J --> K["Solve again, keep the<br/>old answer if it fits better"]
        K --> I
    end

    I -- "do this for every<br/>pair of cameras" --> L

    subgraph S4 ["Step 4: Throw away wrong pairs"]
        L["All camera pairs"] --> M["Drop pairs with<br/>too few matching spots"]
        M --> N["Three camera rule:<br/>A to B to C must equal A to C"]
        N --> O["Keep only pairs that<br/>agree with the rest"]
    end

    subgraph S5 ["Step 5: Put all cameras together"]
        O --> P["Start with the best pair,<br/>give it one real distance (125 cm)"]
        P --> Q["Find the 3D position<br/>of the matching spots"]
        Q --> R["Add the next camera from<br/>the 3D spots it can see (PnP)"]
        R --> S{"All cameras<br/>placed?"}
        S -- "no" --> Q
    end

    subgraph S6 ["Step 6: Fine tune"]
        S -- "yes" --> T["Nudge all cameras and all spots together<br/>until everything lines up<br/>(bundle adjustment)"]
    end

    T --> U["✅ Output: where every camera is<br/>and which way it points"]
    U --> V["Compare with the true positions<br/>from the dataset"]
```

## How it works, in 6 steps

### Step 1: Find the same spots in two cameras

The computer looks for small spots that stand out in each picture, like the
corner of a wall panel or a logo on a shirt. Then it pairs them up: "this spot
in camera A is the same spot in camera B."

![Matched spots between two cameras](results/matches_00_00_00_29.jpg)

### Step 2: Work out where camera B is compared to camera A

If you know where the same spots appear in both pictures, there is only one way
the two cameras can be placed to explain it. The computer finds that placement.

Some pairs of spots are wrong. So the computer tries many small random groups of
spots and keeps the answer that most spots agree with. Wrong spots get ignored.

One picture cannot tell size. A big room far away looks the same as a small
room close up. So at this point we know the direction to the other camera, but
not the distance.

### Step 3: Get better with every new frame ("on the fly")

From only one picture, cameras that are far apart find very few matching spots.
The dome walls are plain and look the same everywhere.

But the person in the room keeps moving. Every new frame gives new spots. We
keep adding them and recompute the answer each time. We also keep the old
answer if it still fits better, so the result stays steady and does not jump
around.

![Error goes down as more frames come in](results/online_pairs.png)

The green line is a hard pair of cameras. It starts very wrong, and after 16
seconds it becomes correct.

### Step 4: Throw away wrong camera pairs

12 cameras make 66 pairs. More than half of them give wrong answers, mostly
cameras on opposite sides of the dome that see different walls.

To catch them, we use a simple rule with three cameras A, B and C:

> Turning from A to B, then from B to C, must be the same as turning from A to C directly.

If a pair breaks this rule, it is wrong and we drop it. We never look at the
true answer to do this.

![Kept pairs in blue, dropped pairs in red](results/camera_graph.png)

Later we checked against the true answer: every pair we dropped really was
wrong, and we did not drop any good pair.

### Step 5: Put all cameras together

1. Start with the best pair of cameras. Give it **one real distance** (125 cm) so everything has the right size.
2. Use those two cameras to find where the matching spots are in 3D.
3. Add the next camera by asking: "where must this camera be to see these 3D spots the way it does?"
4. Repeat until all 12 cameras are placed.

### Step 6: Fine tune everything together

Small errors add up as cameras are added. So at the end, the computer nudges
all cameras and all 3D spots at the same time, until every spot lines up with
where it was really seen in each picture (to about one third of a pixel).

![Our cameras (blue) sit inside the true positions (orange)](results/cameras_3d.png)

The grey dots are the 3D spots we rebuilt: the round dome wall and the person in the middle.

## How much video does it need?

| Seconds of video | Cameras found |
|---|---|
| 1 to 3 | 0 (not enough matching spots yet) |
| 5 | 3 |
| 8 | 5 |
| 13 or more | **all 12** |

Each camera is already accurate as soon as it is found. More video lets more cameras join.

![Cameras found and error vs seconds of video](results/online_ncam.png)

## Things we learned

1. **One frame is not enough** when cameras are far apart. Watching for a few seconds fixes it.
2. **Recomputing from scratch each frame makes the answer jump.** Polishing the answer and keeping the better one makes it steady.
3. **Some wrong pairs look very confident**, because the walls repeat the same pattern. Counting matches does not catch them. The three camera rule does.
4. **The final fine tuning had a bug at first** and barely moved anything. After fixing it, the pointing error dropped from 0.18 to 0.05 degrees.

## Limits

* We tested on one recording only.
* We assume each camera's lens settings are already known (the project allows this).
* The scene must have something moving. A completely still room gives the same spots every frame.
* It is not live yet. Each update recomputes everything.
* Cameras that face each other across the room cannot be paired directly. They are connected through the cameras between them.

## How to run it

Open a terminal in the `multi_camera_calibration` folder (the top of this repo).

```bash
# Install the libraries
pip install -r requirements.txt

# Download the data (12 cameras, about 2 GB, about 2 minutes)
python3 scripts/download_panoptic.py

# Run the full 12 camera calibration
# (first time about 5 minutes, after that about 1 minute)
python3 scripts/run_pipeline.py

# Use only the first 10 seconds of video
python3 scripts/run_pipeline.py --frames 10

# Small demo: two cameras, one frame
python3 scripts/run_two_view.py

# "On the fly" experiments and their charts
python3 scripts/run_online.py --part A     # pairs of cameras, about 30 seconds
python3 scripts/run_online.py --part B     # all cameras, about 8 minutes

# Make the pictures for the slides
python3 scripts/make_figures.py
```

All pictures and numbers are saved in `results/`.

## Which folder does what

The code in `pipeline/` has one folder per box in the pipeline picture, in order.

| Pipeline box | Folder | Files | Step in "How it works" |
|---|---|---|---|
| The data | `pipeline/step0_data/` | `loader.py` load pictures and lens settings | before step 1 |
| Cameras → Features | `pipeline/step1_features/` | `features.py` find and match spots, `cache.py` save them so it only runs once | step 1 |
| Correspondences | `pipeline/step2_correspondences/` | `online.py` add new matches every frame | step 3 |
| Check camera pairs | `pipeline/step3_pair_check/` | `two_view.py` place camera B from camera A, `pose_graph.py` three camera rule | steps 2 and 4 |
| PnP → Poses | `pipeline/step4_pnp_poses/` | `tracks.py` join matches into tracks, `triangulation.py` find 3D spots, `pnp.py` add cameras one by one | step 5 |
| Bundle adjustment | `pipeline/step5_bundle_adjustment/` | `bundle_adjustment.py` fine tune everything | step 6 |
| Check the answer | `pipeline/evaluation/` | `metrics.py` compare with the true positions, `plots.py` chart style | |

## Folder layout

```
multi_camera_calibration/
│
├── README.md            📖 for people: this explanation
├── CLAUDE.md            🤖 for Claude Code: teammates' Claude gets the project instantly
├── requirements.txt     libraries to install
├── .gitignore           keeps data, PDFs and temporary files off GitHub
│
├── pipeline/            🧠 HOW it works (one folder per pipeline box)
│   ├── step0_data/
│   │   └── loader.py                 load pictures and lens settings
│   ├── step1_features/
│   │   ├── features.py               find and match spots (SIFT)
│   │   └── cache.py                  save results, reuse them
│   ├── step2_correspondences/
│   │   └── online.py                 add matches from every new frame
│   ├── step3_pair_check/
│   │   ├── two_view.py               place camera B from camera A (5 point + RANSAC)
│   │   └── pose_graph.py             drop wrong pairs (three camera rule)
│   ├── step4_pnp_poses/
│   │   ├── tracks.py                 join matches into tracks
│   │   ├── triangulation.py          find spots in 3D
│   │   └── pnp.py                    add cameras one by one
│   ├── step5_bundle_adjustment/
│   │   └── bundle_adjustment.py      fine tune everything together
│   └── evaluation/
│       ├── metrics.py                compare with the true positions
│       └── plots.py                  chart style
│
├── scripts/             ▶️ WHAT you run
│   ├── download_panoptic.py          get the data
│   ├── run_two_view.py               small demo: two cameras, one frame
│   ├── run_pipeline.py               full 12 camera calibration
│   ├── run_online.py                 "on the fly" experiments
│   ├── make_figures.py               pictures for the slides
│   └── make_pipeline_figure.py       pipeline structure picture
│
├── results/             📊 WHAT you show
│   ├── pipeline_structure.png        pipeline picture for the slides
│   ├── online_pairs.png              on the fly, two cameras
│   ├── online_ncam.png               on the fly, all 12 cameras
│   ├── camera_graph.png              kept pairs and dropped pairs
│   ├── cameras_3d.png                our cameras vs the true positions
│   ├── per_camera_error.png          error for each camera
│   ├── matches_00_00_00_29.jpg       example of matched spots
│   ├── *.csv, pipeline_result.json   the numbers
│   └── two_view/                     small demo pictures
│
├── data/                💾 dataset (stays on your computer only, 2.5 GB)
│   ├── README.md
│   └── 171026_pose1/                 true camera positions + videos + pictures + saved results
│
└── papers/              📄 reading (PDFs stay on your computer only)
    ├── Nister2003_five_point_relative_pose.pdf       main method
    ├── Carrera2011_SLAM_multicamera_calibration.pdf  similar past work
    └── README.md
```

## Words you may hear in the presentation

| Word | Plain meaning |
|---|---|
| Extrinsics | where a camera is and which way it points |
| SIFT | the method that finds spots that stand out in a picture |
| RANSAC | try many small random groups, keep the answer most agree with |
| Essential matrix | the math that links matching spots in two cameras |
| Triangulation | two cameras see a spot, so we can find where it is in 3D |
| PnP | place a new camera from 3D spots it can see |
| Bundle adjustment | the final fine tuning of everything together |

## Papers

* D. Nistér, "An Efficient Solution to the Five-Point Relative Pose Problem", CVPR 2003. This is how we do step 2.
* G. Carrera, A. Angeli, A. J. Davison, "SLAM-Based Automatic Extrinsic Calibration of a Multi-Camera Rig", ICRA 2011. Similar past work to compare with.
* D. Lowe, SIFT, 2004. Finding spots (step 1).
* M. Fischler and R. Bolles, RANSAC, 1981. Ignoring wrong matches (step 2).
* B. Triggs and others, "Bundle Adjustment: A Modern Synthesis", 2000. Fine tuning (step 6).
* H. Joo and others, "Panoptic Studio", ICCV 2015. The dataset.
