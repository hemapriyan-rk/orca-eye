# ORCA EYE — Architecture & Technical Reference

> **RESEARCH PROTOTYPE — NOT FOR REAL-WORLD MOBILITY USE**

---

## System Data-Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                         ORCA EYE                            │
│           Baseline Monocular Navigation System              │
└─────────────────────────────────────────────────────────────┘

          ┌─────────────┐
          │ Camera /    │  BGR frame (np.ndarray H×W×3)
          │ Video File  │  + timestamp (float)
          └──────┬──────┘
                 │ Stage 1 — CameraSource
                 ▼
          ┌─────────────────────────────────────┐
          │        YOLO Object Detection         │
          │        YOLOv8n (ultralytics)         │
          │  → List[ObjectState]                 │
          │  → DetectionResult (metadata)        │
          └────────────────┬────────────────────┘
                           │ Stage 2
                 ┌─────────┴──────────┐
                 │                    │
                 ▼                    ▼
    ┌────────────────────┐   ┌────────────────────┐
    │  Centroid Tracker  │   │  MiDaS Depth Est.  │
    │  IoU + distance    │   │  (relative only)   │
    │  → List[Tracked    │   │  → DepthResult     │
    │    Object]         │   │    depth_map[H,W]  │
    └────────┬───────────┘   └────────┬───────────┘
    Stage 3  │                        │ Stage 4a
             │               ┌────────┘
             │               ▼
             │   ┌───────────────────────────┐
             │   │  Free-Space Estimator     │
             │   │  Hybrid Option C:         │
             │   │    geometry + depth +     │
             │   │    YOLO obstacle boxes    │
             │   │  → FreeSpaceResult        │
             │   │    label_map: FREE/OBS/UNK│
             │   └────────────┬──────────────┘
             │                │ Stage 4b
             └────────────────┤
                              │
                              ▼
                ┌─────────────────────────┐
                │       Spatial Map        │
                │  Grid (12×20 default)   │
                │  Per cell:              │
                │   occupancy, free_prob  │
                │   depth_mean, semantic  │
                │   uncertainty           │
                └────────────┬────────────┘
                             │ Stage 5
                             ▼
                ┌─────────────────────────┐
                │   Candidate Path Gen    │
                │  Arc trajectories per  │
                │  angle: L/SL/S/SR/R    │
                │  + STOP                │
                │  → List[PathCandidate] │
                └────────────┬────────────┘
                             │ Stage 6
                             ▼
                ┌─────────────────────────┐
                │      Path Scorer        │
                │  Score = w_c·C + w_f·F │
                │        + w_p·P          │
                │        - w_r·R - w_u·U  │
                │  → sorted candidates   │
                └────────────┬────────────┘
                             │ Stage 7
                             ▼
                ┌─────────────────────────┐
                │    Decision Maker       │
                │  Safety checks:        │
                │   score < min → STOP   │
                │   clearance < min→STOP │
                │   uncertainty↑→CAUTION │
                │   hysteresis filter    │
                │  → NavigationDecision  │
                └────────────┬────────────┘
                             │ Stage 8
                    ┌────────┴──────────┐
                    │                   │
                    ▼                   ▼
          ┌──────────────────┐  ┌──────────────────┐
          │   Renderer       │  │  System Logger   │
          │  4-panel OpenCV  │  │  JSONL + CSV     │
          │  display         │  │  per frame       │
          └──────────────────┘  └──────────────────┘
          Stage 9                Stage 10
                    │
                    ▼
          ┌──────────────────┐
          │ Failure Detector │
          │ 12 conditions    │
          │ JPEG + JSON save │
          └──────────────────┘
          Stage 11
```

---

## Module Reference

### `perception/camera.py` — `CameraSource`

| Item | Detail |
|------|--------|
| Input | `source` (int or str), config dict |
| Output | `(success, frame, timestamp)` per `read()` |
| Key feature | Webcam reconnect loop, file EOF detection |
| Config section | `camera` |

### `perception/detector.py` — `YOLODetector`

| Item | Detail |
|------|--------|
| Input | BGR frame |
| Output | `DetectionResult` containing `List[ObjectState]` |
| Model | YOLOv8n (configurable) |
| Key feature | `ObjectState` is the canonical cross-module data contract. No other module imports `ultralytics` |
| Config section | `detection` |

**ObjectState fields:**
```python
class_id      : int
class_name    : str
confidence    : float
bbox          : [x1, y1, x2, y2]
center        : [cx, cy]
area          : float
track_id      : Optional[int]   # filled by tracker
```

### `perception/tracker.py` — `CentroidTracker`

| Item | Detail |
|------|--------|
| Input | `List[ObjectState]`, `frame_id` |
| Output | `List[TrackedObject]` |
| Algorithm | Centroid + IoU matching, greedy assignment |
| Velocity | Exponential moving average (configurable alpha) |
| Config section | `tracking` |

**TrackedObject fields:**
```python
track_id      : int
class_name    : str
confidence    : float
bbox          : [x1, y1, x2, y2]
center        : [float, float]
velocity      : [vx, vy]       # EMA-smoothed, pixels/frame
age           : int
last_seen     : int            # frame_id
is_stable     : bool           # age >= min_track_age
disappeared   : int            # consecutive unseen frames
center_history: List[...]      # last 50 positions
```

### `perception/depth.py` — `DepthEstimator`

| Item | Detail |
|------|--------|
| Input | BGR frame |
| Output | `DepthResult(depth_map, statistics, is_valid)` |
| Model | MiDaS v2.1 small (default) via `torch.hub` |
| Output convention | 0.0 = nearest, 1.0 = farthest (normalized) |
| **Critical** | Depth is **RELATIVE ONLY** — not metric. `is_relative=True` is set in statistics |
| Config section | `depth` |

### `perception/freespace.py` — `FreeSpaceEstimator`

| Item | Detail |
|------|--------|
| Input | frame, `DepthResult`, `List[ObjectState]` |
| Output | `FreeSpaceResult(label_map, free_prob_map, uncertainty, statistics)` |
| Method | Hybrid Option C: geometric prior + depth + YOLO boxes |
| Labels | FREE=0, OBSTACLE=1, UNKNOWN=2 |
| Config section | `freespace` |

**Steps:**
1. Geometric prior (bottom region = likely walkable)
2. Depth evidence (far = free, near = obstacle, high gradient = obstacle)
3. YOLO bbox masking (inflated boxes → OBSTACLE)
4. Threshold free-prob → label assignment

---

### `navigation/spatial_map.py` — `SpatialMap`

| Item | Detail |
|------|--------|
| Input | `FreeSpaceResult`, `DepthResult`, `List[TrackedObject]` |
| Output | Grid `(rows × cols)` of `GridCell` |
| Grid | Row 0 = far (top of image), Row N-1 = near (user's feet) |
| Temporal | Occupancy decays by factor per frame (configurable) |
| Config section | `spatial_map` |

**GridCell fields:**
```python
occupancy      : float [0,1]  — blocked probability
free_prob      : float [0,1]  — traversability probability
depth_mean     : float        — mean normalized depth
semantic_label : int          — dominant COCO class in cell
uncertainty    : float [0,1]  — epistemic uncertainty
```

### `navigation/path_generator.py` — `PathGenerator`

| Item | Detail |
|------|--------|
| Input | `SpatialMap` |
| Output | `List[PathCandidate]` |
| Candidates | Arc trajectories at configurable angle offsets |
| STOP | Always included as safe fallback |
| Config section | `path_generation` |

**PathCandidate fields:**
```python
direction    : str     — "LEFT", "SLIGHT_LEFT", "STRAIGHT", etc.
angle_deg    : float
points       : [(row, col), ...]  — grid cells along arc
clearance    : float   — min free_prob along path
width        : float   — lateral walkable width in grid cells
progress     : float   — fraction of planned depth reached
curvature    : float   — |angle| / 45.0
uncertainty  : float   — mean uncertainty along path
risk         : float   — mean occupancy along path
score        : float   — filled by PathScorer
```

### `navigation/path_scorer.py` — `PathScorer`

| Item | Detail |
|------|--------|
| Input | `List[PathCandidate]` |
| Output | Same list with `.score` populated, sorted descending |
| Formula | `w_c·C + w_f·F + w_p·P - w_r·R - w_u·U` |
| STOP | Fixed `stop_base_score` (config) |
| Config section | `scoring` |

### `navigation/decision.py` — `DecisionMaker`

| Item | Detail |
|------|--------|
| Input | Scored `List[PathCandidate]` |
| Output | `NavigationDecision` |
| Safety 1 | If `score < min_go_score` → STOP |
| Safety 2 | If `clearance < min_clearance` → STOP |
| Safety 3 | If `uncertainty > max_uncertainty` → CAUTION |
| Hysteresis | Requires `direction_hysteresis` margin to switch |
| Metrics | `N_switch`, `T_stable` tracked per session |
| Config section | `safety` |

---

### `visualization/renderer.py` — `Renderer`

4-panel composite OpenCV window:

| Panel | Content |
|-------|---------|
| Top-left | Camera feed + YOLO bboxes + track IDs + velocity arrows |
| Top-right | Free-space overlay (green=FREE, red=OBS, yellow=UNK) |
| Bottom-left | Navigation grid + candidate arc paths + selected path |
| Bottom-right | Command (large text) + score bar + all metrics |

Disclaimer banner: **"RESEARCH PROTOTYPE — NOT FOR REAL-WORLD MOBILITY USE"**

---

### `logging/logger.py` — `SystemLogger`

| Item | Detail |
|------|--------|
| Format | JSONL per frame + CSV time-series |
| Threading | Background writer thread with queue (non-blocking) |
| Contents | Full pipeline state — every number that was computed |
| Purpose | Enables post-hoc "why did it choose that path?" analysis |
| Config section | `logging` |

---

### `failure_analysis/detector.py` — `FailureDetector`

12 failure conditions checked every frame:

| # | Code | Trigger |
|---|------|---------|
| 1 | `NO_VALID_PATH` | STOP issued due to no safe path |
| 2 | `RAPID_PATH_CHANGE` | Direction changed in < `rapid_change_window` frames |
| 3 | `LOW_CLEARANCE` | Clearance < threshold while moving |
| 4 | `LOW_DETECTION_CONFIDENCE` | Mean conf below threshold |
| 5 | `FREESPACE_UNSTABLE` | Uncertainty > `high_uncertainty_threshold` |
| 6 | `DEPTH_INCONSISTENCY` | Frame-to-frame depth mean jump > threshold |
| 7 | `SUDDEN_APPEARANCE` | New track with age=1 |
| 8 | `SUDDEN_DISAPPEARANCE` | Previously tracked ID dropped |
| 9 | `DIRECTION_OSCILLATION` | Stability window changes >= max_changes |
| 10 | `LR_OSCILLATION` | Left/right alternation in last 6 frames |
| 11 | `UNKNOWN_DOMINANCE` | Unknown fraction > threshold |
| 12 | `PERCEPTION_PLANNER_DISAGREEMENT` | STOP despite high free fraction |

Saves: `failure_cases/frame_NNNNNN_SEVERITY.jpg` + `.json`

---

## Baseline Metrics

### Perception
- **FPS** (mean, min, max)
- **Latency** (mean, P95)
- **Detection count** (mean, max)
- **Mean confidence**

### Free-Space
- **Uncertainty** (mean, P95)
- **Free fraction** (mean)

### Navigation
- **Command distribution** (% of frames each command was issued)
- **STOP rate** — proportion of frames where no safe path exists
- **CAUTION rate**
- **Mean/min score**
- **Mean/min clearance**

### Stability
- **N_switch** — total direction changes per session
- **N_switch_window** — changes per `stability_window` frames
- **T_stable** — mean duration of a stable direction (seconds)
- **Oscillation events** — frames where `is_oscillating=True`

---

## BASELINE FAILURE REPORT

> This section will be populated after experimental runs.
> The following are **hypothesized** failure modes based on architectural analysis.
> Each must be verified by running the system and inspecting `failure_cases/`.

---

### Failure 1: Monocular Depth Scale Ambiguity

**Failure**
Incorrect obstacle distance estimation for objects at unusual scales.

**Reproduction condition**
Large object (e.g. truck) far away; small object (e.g. child) nearby.
MiDaS assigns similar relative depth values.

**Observed behavior**
Free-space estimator marks far truck as near-obstacle OR near child as walkable.

**Why current architecture fails**
MiDaS produces only ordinal depth — it cannot distinguish a 2m near object
from a 10m far object of similar apparent size.

**Responsible component**
`perception/depth.py` → `perception/freespace.py`

**Missing information**
Metric depth (stereo, ToF, or scale-calibrated monocular)

**Potential research question**
Can a monocular system recover metric-useful depth without hardware changes
using object-size priors from YOLO class detections?

---

### Failure 2: Free-Space/Obstacle Label Conflict at Object Boundaries

**Failure**
YOLO bbox includes walkable ground below the object.

**Reproduction condition**
Tall object (person, pole) with significant ground visible beneath bbox.

**Observed behavior**
Ground below object marked OBSTACLE. System avoids walkable region.
Unnecessary STOP or detour.

**Why current architecture fails**
Obstacle inflation + full-bbox masking does not distinguish the object
from the ground beneath it.

**Responsible component**
`perception/freespace.py` — obstacle masking step

**Missing information**
Instance-level segmentation mask (instead of bbox)

**Potential research question**
Can YOLO bounding box geometry + depth gradients provide sufficient
ground/object separation without full segmentation?

---

### Failure 3: Temporal Depth Inconsistency Under Camera Motion

**Failure**
Depth map changes dramatically between frames during camera pan or shake.

**Reproduction condition**
Fast head movement (wearable scenario) or hand-held camera shake.

**Observed behavior**
`DEPTH_INCONSISTENCY` failure flagged repeatedly.
Free-space map flickers between FREE and OBSTACLE.
Navigation oscillates.

**Why current architecture fails**
MiDaS is per-frame — no temporal coherence.
No optical flow or ego-motion compensation.

**Responsible component**
`perception/depth.py`

**Missing information**
Ego-motion estimate (IMU, optical flow) for depth stabilization

**Potential research question**
Does temporal smoothing of depth maps (EMA, Kalman on depth) reduce
navigation oscillation without introducing dangerous lag?

---

### Failure 4: Decision Oscillation in Symmetric Scenes

**Failure**
System alternates LEFT/RIGHT in scenes with symmetric obstacles.

**Reproduction condition**
Narrow corridor with equal obstacles on both sides.
Left and right path scores nearly identical.

**Observed behavior**
`LR_OSCILLATION` flagged. Navigation command alternates every 2–3 frames.

**Why current architecture fails**
Hysteresis margin is insufficient when left/right scores differ by < `direction_hysteresis`.
No memory of preferred direction from previous frames.

**Responsible component**
`navigation/decision.py` — hysteresis filter

**Missing information**
Goal-directed bias (preferred direction) or longer temporal memory

**Potential research question**
How much temporal memory (frame window) is needed to produce stable navigation
decisions in symmetric scenes?

---

### Failure 5: Unknown Region Dominates in Glare or Low-Light

**Failure**
Large fraction of frame classified UNKNOWN — system issues CAUTION or STOP
even when environment is physically safe.

**Reproduction condition**
Strong backlight, bright window, low-light indoor scene.

**Observed behavior**
`UNKNOWN_DOMINANCE` flagged. System conservatively stops.
False-positive STOP rate increases significantly.

**Why current architecture fails**
Free-space geometric prior cannot compensate for image-level degradation.
Depth estimation quality degrades drastically in low-light/glare.

**Responsible component**
`perception/depth.py` + `perception/freespace.py`

**Missing information**
Image quality assessment + adaptive confidence weighting

**Potential research question**
Can a lightweight image quality metric (sharpness, exposure) be used
to adaptively weight perception confidence and reduce false-positive STOPs?

---

### Failure 6: Sudden Object Appearance (Out-of-FOV Entry)

**Failure**
Object enters the frame abruptly from the side — tracker assigns age=1.
System may not react fast enough to prevent close approach.

**Reproduction condition**
Crossing pedestrian entering from outside FOV (Scenario I).

**Observed behavior**
`SUDDEN_APPEARANCE` flagged. First frame of appearance has only one data point.
Velocity estimate is [0, 0] — direction of crossing unknown.

**Why current architecture fails**
Centroid tracker provides no prediction before first observation.
No anticipatory planning.

**Responsible component**
`perception/tracker.py` — no future-state prediction

**Missing information**
Predictive motion model (Kalman prediction step beyond observed frames)

**Potential research question**
Does adding a Kalman prediction step (projecting object position one frame ahead)
reduce collision risk for suddenly-appearing dynamic obstacles?

---

### Failure 7: Crowded Scene Causes Navigation Paralysis

**Failure**
Multiple people fill all candidate path corridors → STOP issued.
System is "frozen" even though a slow, careful path might be feasible.

**Reproduction condition**
Scenario M — crowded environment.

**Observed behavior**
Repeated STOP. High STOP rate in crowded environments.
System cannot distinguish "momentarily blocked" from "permanently blocked".

**Why current architecture fails**
Path planning is purely reactive — no concept of "wait" vs "stop permanently".
No temporal prediction of whether obstacles will clear.

**Responsible component**
`navigation/decision.py` — no "WAIT" command

**Missing information**
Short-horizon prediction of whether the scene will open up

**Potential research question**
Should a "WAIT" command be added, and how should the system determine
when to wait vs. when to issue STOP?

---

### Failure 8: 2D Grid Cannot Represent Vertical Obstacles

**Failure**
Overhead obstacle (low beam, shelf) or ground-level obstacle (step, curb)
not distinguished from mid-height obstacles.

**Reproduction condition**
Low hanging sign. Floor-level step. Raised platform edge.

**Observed behavior**
Grid treats all obstacles as equivalent — cannot differentiate
something the user must duck under from something they must avoid laterally.

**Why current architecture fails**
Spatial map is a 2D top-down projection — vertical information is lost.

**Responsible component**
`navigation/spatial_map.py`

**Missing information**
3D spatial representation (voxel grid or height-map)

**Potential research question**
Is a 2.5D representation (height-map per cell) sufficient to catch the
most dangerous vertical hazards (low beams, curbs)?

---

### Failure 9: Path Scoring Ignores Dynamic Obstacle Trajectories

**Failure**
A path that is currently clear will be blocked by a moving obstacle
within 1–2 seconds — but the system chooses it as the best path.

**Reproduction condition**
Scenario H — moving pedestrian on a collision course.

**Observed behavior**
System selects STRAIGHT because current frame shows clear path.
Next frame: pedestrian has moved to block path.
Rapid command change flagged.

**Why current architecture fails**
Scoring uses instantaneous frame state — no prediction of obstacle movement.
Velocity is tracked but not used in path scoring.

**Responsible component**
`navigation/path_scorer.py` — velocity not incorporated into risk term

**Missing information**
Predicted future position of tracked objects (velocity × time horizon)

**Potential research question**
Can incorporating tracked-object velocity into the risk term R_i
reduce the rate of "wrong at the next frame" path selections?

---

### Failure 10: Perception/Planner Disagreement in Partial Occlusion

**Failure**
Free-space map shows clear path. YOLO detects no obstacle.
But an obstacle is partially hidden behind another object.

**Reproduction condition**
Scenario J — partial occlusion. Obstacle B hidden behind obstacle A.

**Observed behavior**
`PERCEPTION_PLANNER_DISAGREEMENT` NOT flagged (both agree: path is clear).
System recommends STRAIGHT into the hidden obstacle.

**Why current architecture fails**
Neither YOLO nor MiDaS has any model of occlusion.
Free-space estimation cannot infer what is behind a visible object.

**Responsible component**
Both `perception/detector.py` and `perception/freespace.py`

**Missing information**
Occlusion reasoning — marking the region immediately behind known obstacles
as UNKNOWN rather than FREE

**Potential research question**
Can projecting a simple "shadow" region behind each detected obstacle
(based on bbox depth and position) reduce dangerous path selections
in partial-occlusion scenarios?

---

## Research Agenda (Post-Baseline)

After running all 15 scenarios and collecting failure data:

1. Rank failures by frequency and severity in `failure_cases/`
2. Identify which failure mode causes the highest navigation risk
3. Target that specific failure for a focused research contribution
4. Design a minimal intervention (single module change) that measurably
   reduces that failure mode
5. Compare baseline vs. modified system using the same scenarios and metrics

**Do not claim novelty before step 4.**

---

## Structured Navigation & Scene State Contract (Infrastructure for Scene Memory)

### Overview
To prepare the system for downstream **Persistent Scene Memory** and **Goal-Conditioned Navigation** without adding compute overhead or changing mathematical baselines, the pipeline packages internal representations into a typed, serializable `FrameState` per frame (`navigation/frame_state.py`).

### Hierarchy & Data Contracts

```
FrameState
├── frame_id: int
├── timestamp: float
├── pipeline_stage: str ("STAGE_A" | "STAGE_B")
├── primary_camera_id: str
├── objects: List[ObjectStateRecord]
│   ├── object_id: int
│   ├── class_name: str, class_id: int, confidence: float
│   ├── bbox: [x1, y1, x2, y2], center: [cx, cy], bottom_center: [cx, y2]
│   ├── relative_depth: float, relative_distance: float [0, 1] (continuous, 0=nearest)
│   ├── relative_bearing_deg: float (continuous, -left, +right)
│   ├── horizontal_sector: str ("LEFT" | "CENTER" | "RIGHT") [qualitative]
│   ├── depth_category: str ("NEAR" | "MEDIUM" | "FAR") [qualitative]
│   ├── velocity: [vx, vy], acceleration: [ax, ay]
│   ├── motion_state: str ("stationary" | "approaching" | "receding" | "crossing" | "parallel" | "uncertain")
│   ├── frames_tracked: int (age), is_stable: bool, disappeared_count: int
│   ├── camera_id: str, navigation_relevance: float [0, 1]
│   └── spatial_position_ground: [gx, gy] (meters) [approximate egocentric ground coordinate]
├── free_space: FreeSpaceState
│   ├── free_fraction, obstacle_fraction, unknown_fraction, uncertainty: float
│   ├── left_clearance, center_clearance, right_clearance: float
│   ├── is_frontal_blocked: bool, lateral_warning: Optional[str]
│   └── traversability: str ("CLEAR" | "CAUTION" | "BLOCKED") [qualitative]
├── geometry: Optional[GeometryState]
│   ├── floor_height_m: float (~1.25m), pitch_deg: float
│   ├── frontal_clearance_m: float, is_frontal_collision: bool
│   ├── best_direction: str
│   └── corridors: Dict[str, {clearance_m, min_lateral_margin_m, is_blocked, obstacle_count}]
├── paths: PathState
│   ├── selected_direction: str, selected_score: float, selected_clearance: float, selected_uncertainty: float
│   └── candidates: List[CandidatePathState] (direction, angle_deg, total_score, clearance, risk, uncertainty, dynamic_conflict_score, corridor_3d_clearance_m, is_admissible, is_selected)
├── safety: SafetyState
│   ├── nearest_obstacle_distance: float, time_to_collision: Optional[float] (TTC, seconds)
│   ├── dynamic_conflict: bool, wall_warning: Optional[str]
│   ├── critical_entities: List[int] (E_k)
│   └── risk_level: str ("LOW" | "MEDIUM" | "HIGH" | "CRITICAL") [qualitative]
├── perceptual_support: PerceptualSupportState
│   ├── camera_support: float (S_cam [0, 1]), responsible_camera: str, responsibility_state: str
│   ├── admissibility_status: str ("ADMISSIBLE" | "INADMISSIBLE")
│   ├── rho_fov: Dict[int, float] (entity_id -> continuous survival probability)
│   └── corridor_support: Dict[str, {support_score, is_admissible, reason}]
├── decision: DecisionStateRecord
│   ├── command: str, decision: str ("GO" | "CAUTION" | "STOP" | "SLOW" | "TURN")
│   ├── reason: str, confidence: float, recommended_direction: str
│   └── stability_metrics: Dict[str, Any] (N_switch, T_stable)
└── cameras: Dict[str, CameraState] (Stage B dual-camera array)
    ├── camera_id: str ("CAM0" | "CAM1"), is_active: bool
    ├── observed_entity_count: int, associated_entity_count: int
    ├── mean_rho_fov: float, is_responsible: bool, responsibility_state: str
    ├── handover_mode: str ("B2_PREDICTIVE"), reason: str
```

### Where Generated
- **Stage A**: Constructed via `build_stage_a_frame_state` in `main.py` (`run_pipeline`) after decision evaluation.
- **Stage B**: Constructed via `build_stage_b_frame_state` in `main.py` (`run_dual_pipeline`) after multi-camera association and decision evaluation.
- **Downstream Callbacks**: Passed to `frame_callback(frame_id, composite, frame_state)` (with backwards-compatible 2-arg/1-arg fallback) and accessible via `renderer.last_frame_state`.
- **System Logging**: Serialized via `frame_state.to_dict()` into `frames.jsonl` under key `"frame_state"`.

### Distinction Between Continuous Values and Qualitative Descriptors
- **Relative Distance & Depth**: MiDaS depth is non-metric and normalized relative depth ($[0, 1]$, where $0$ is closest to feet, $1$ is horizon). Metric distance is NOT fabricated for monocular camera feeds; metric 3D clearance is only exposed when calibrated ground-plane geometry is solved in `Geometry3D`.
- **Coarse Sectors**: Horizontal sectors (`LEFT`, `CENTER`, `RIGHT`) and depth bands (`NEAR`, `MEDIUM`, `FAR`) are qualitative descriptors provided alongside the raw continuous coordinates, allowing semantic rules or symbolic reasoning to operate without losing continuous precision.

### Consumption by Persistent Scene Memory
The per-frame `FrameState` acts as the atomic input to the Scene Memory Manager (`navigation/scene_memory.py`):
1. `objects`: Ingested by `PersistentEntity` memory to maintain persistent identity across frames, camera handovers, and temporary occlusions with explicit lifecycle states (`TENTATIVE`, `ACTIVE`, `OCCLUDED`, `STALE`, `FORGOTTEN`).
2. `free_space` and `spatial_map`: Accumulated into the local egocentric `SpatialMemoryGrid` maintaining observed traversable space, obstacle evidence, unknown space, and temporal aging/decay without assuming global metric SLAM.
3. `cameras`: Supplies multi-camera observations and cross-camera association state to avoid duplicate entity creation while preserving association ambiguity flags.

---

## Persistent Scene Memory & Temporal Scene Understanding

### Logical Architecture

```
                 CAM0                    CAM1
                   │                       │
                   ▼                       ▼
                  Existing Perception Pipeline
                   │                       │
                   ▼                       ▼
                  Existing Camera Fusion
                           │
                           ▼
                   Structured FrameState
                           │
                           ▼
                   Scene Memory Manager
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
         Entity Memory Spatial Memory Temporal Memory
              │            │            │
              └────────────┼────────────┘
                           ▼
                   Persistent Scene State
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
         Structured     Diagnostics   Existing
          Logging      Visualization Navigation
```

### Module Reference: `navigation/scene_memory.py`

#### 1. Entity Lifecycle State Machine
```
             First Observation
                    │
                    ▼
                TENTATIVE  (observation_count < min_observations_to_active)
                    │
          Consistent Observations
                    │
                    ▼
                  ACTIVE   (temporal_persistence_score reinforced)
                    │
           Temporarily Unobserved (frames_unobserved >= 1)
                    │
                    ▼
                 OCCLUDED  (evidence retained; spatial estimate marked)
                    │
           Evidence Becomes Stale (frames_unobserved > stale_after_frames)
                    │
                    ▼
                   STALE   (is_stale = True, persistence decayed)
                    │
             Retention Expires (frames_unobserved > retention_max_frames)
                    │
                    ▼
                 FORGOTTEN (purged from memory and tracker lookups)
```

#### 2. PersistentEntity Schema
- `persistent_id`: Globally unique persistent entity identifier.
- `class_id`, `class_name`: Semantic detector category.
- `camera_tracker_ids`: Mapping of camera ID to local tracker ID (`{"CAM0": trk0, "CAM1": trk1}`).
- `source_cameras`: List of camera provenance tags (`["CAM0", "CAM1"]`).
- `lifecycle_state`: `TENTATIVE` | `ACTIVE` | `OCCLUDED` | `STALE` | `FORGOTTEN`.
- `observation_state`: `VISIBLE` | `OCCLUDED` | `OUT_OF_FOV` | `STALE`.
- `is_stale`: Boolean indicating whether spatial estimate is unrefreshed beyond threshold.
- `bbox`, `center`, `bottom_center`: Latest bounding box and image coordinates.
- `relative_depth`, `relative_distance`: Normalized relative depth ($[0, 1]$).
- `relative_bearing_deg`: Azimuth angle in degrees.
- `horizontal_sector`, `depth_category`: Qualitative spatial categories.
- `spatial_position_ground`: Egocentric ground coordinates $[x, y]$ in meters (if calibrated).
- `confidence`: Detection confidence score.
- `temporal_persistence_score`: Monotonically reinforced score $[0.05, 1.0]$.
- `first_seen_frame`, `last_seen_frame`, `observation_count`, `frames_unobserved`: Temporal counters.
- `association_confidence`, `association_conflict`: Ambiguity and conflict flags.
- `observation_history`: Bounded circular buffer (`deque(maxlen=10)`) of historical states.

#### 3. SpatialMemoryGrid
- Local egocentric 2D grid tracking traversability evidence.
- Maintains per-cell evidence arrays: `cell_age`, `obstacle_evidence`, `free_evidence`.
- Cell classification:
  - `0: UNKNOWN`: Insufficiently observed or never observed.
  - `1: TRAVERSABLE_CURRENT`: Observed clear traversable space in current frame.
  - `2: TRAVERSABLE_REMEMBERED`: Historical traversable space undergoing decay.
  - `3: OBSTACLE_CURRENT`: Directly confirmed obstacle in current frame.
  - `4: OBSTACLE_REMEMBERED`: Historical obstacle evidence decaying over time.
  - `5: STALE`: Previously observed space aged beyond `spatial_stale_frames`.
- Respects coordinate boundaries: does NOT assume global odometry or drift-free SLAM.

#### 4. Baseline Preservation
- Scene Memory operates purely downstream of `build_stage_a_frame_state` and `build_stage_b_frame_state`.
- No modifications to path scoring, candidate generation, collision checking, or hysteresis filters.
- Existing navigation decisions are mathematically decoupled from scene memory during this phase.

---

## 11. Phase 3: Goal Grounding, Goal-Conditioned Navigation & Adaptive Replanning

### 11.1 Architecture & Pipeline Flow
Phase 3 extends ORCA-EYE from pure perception-driven obstacle avoidance to memory-aware, goal-directed navigation with continuous route reassessment:

```
[FrameState Perception & Geometry]
               │
               ▼
   [Persistent Scene Memory]
               │
   ┌───────────┴───────────────────────┐
   ▼                                   ▼
[NavigationGoal (CLI / File / Cfg)]  [Baseline Candidates & Safety Scores]
   │                                   │
   ▼                                   │
[GoalGrounder (Persistent Entities)]   │
   │                                   │
   ▼                                   │
[Goal Feasibility Check]               │
   │                                   │
   └───────────┬───────────────────────┘
               ▼
  [GoalConditionedPlanner]
  - Goal alignment reward: S_goal = max(0, cos(Δθ))
  - Blended evaluation: S_total = (1 - w_g) * S_base + w_g * S_goal
  - Invariant safety gate: Inadmissible candidates are NEVER selectable
               │
               ▼
  [AdaptiveReplanner]
  - Continuous route reassessment
  - Hysteresis band (ΔS >= 0.08) prevents route flapping
  - Explicit replan triggers: BLOCKAGE, BETTER_ROUTE, TARGET_LOST, GOAL_REACHED
               │
               ▼
  [Updated FrameState & Telemetry]
  - Enriched JSONL logs
  - Multi-camera HUD & BEV overlay with goal banner & vector indicators
  - Direct audio instructions (when enabled)
```

### 11.2 Core Components & Schemas (`navigation/goal_navigation.py`)

1. **Structured Navigation-Goal Representation (`NavigationGoal`)**:
   - `goal_id`: Unique identifier (e.g., `"goal_sem_door"`, `"goal_dir_LEFT"`).
   - `goal_type`: `GoalType.SEMANTIC_TARGET` | `GoalType.DIRECTIONAL` | `GoalType.SPATIAL_TARGET`.
   - `target_category`: Target semantic class name (e.g., `"door"`, `"chair"`).
   - `target_direction`: Relative directional string (`"LEFT"`, `"STRAIGHT"`, `"RIGHT"`, etc.).
   - `target_bearing_deg`: Explicit relative azimuth angle in degrees.
   - `target_coords`: Egocentric $[x, y]$ ground coordinates.
   - `target_entity_id`: Resolved persistent entity identifier from Scene Memory.
   - `status`: `GoalStatus.UNRESOLVED` | `RESOLVED` | `APPROACHING` | `REACHED` | `INFEASIBLE` | `UNSUPPORTED`.
   - `feasibility_status`: `FeasibilityStatus.UNKNOWN_REACHABILITY` | `ROUTE_AVAILABLE` | `BLOCKED` | `AMBIGUOUS_TARGET` | `UNSUPPORTED_COORDINATES`.
   - `constraints`: Dictionary of thresholds (`prefer_traversable_route`, `avoid_known_hazards`, `w_goal=0.35`, `replan_hysteresis=0.08`, `arrival_distance_m=1.0`).

2. **Deterministic Goal Grounder (`GoalGrounder`)**:
   - **Semantic Target Grounding**: Queries active/tentative entities in `SceneMemoryManager`.
   - **Ambiguity Detection**: If multiple distinct candidates match the requested category, marks the goal as `UNRESOLVED` with feasibility `AMBIGUOUS_TARGET` and populates `ambiguous_candidates`. Does NOT silently pick arbitrary targets.
   - **Missing / Occluded Targets**: If previously resolved target becomes occluded, retains identity but updates observation status (`OCCLUDED`) and lowers resolution confidence. If stale, transitions to `UNRESOLVED` (`TARGET_STALE`).
   - **Spatial Target Guardrail**: Rejects metric spatial coordinate goals as `UNSUPPORTED` (`UNSUPPORTED_COORDINATES`) unless relative constraints are explicitly flagged, preventing false metric precision from MiDaS relative depth.

3. **Goal-Conditioned Route Evaluator (`GoalConditionedPlanner`)**:
   - Computes angular alignment: $\Delta\theta = |\theta_{\text{candidate}} - \theta_{\text{goal}}|$, $S_{\text{goal}} = \max(0, \cos(\Delta\theta))$.
   - Total score: $S_{\text{total}}(\pi) = (1 - w_g) \cdot S_{\text{baseline}}(\pi) + w_g \cdot S_{\text{goal}}(\pi)$.
   - **Safety Invariance Principle**: Inadmissible candidates (corridor clearance $< 0.15$, dynamic risk, collision warnings) are strictly rejected regardless of goal score. Goal progress can NEVER override physical safety.
   - If no route is admissible, safely triggers `STOP`.

4. **Adaptive Replanner (`AdaptiveReplanner`)**:
   - Compares the candidate corresponding to the current active route against newly evaluated candidates.
   - A route change is only committed if:
     1. Current route becomes blocked/inadmissible (`ReplanReason.CURRENT_ROUTE_BLOCKED`).
     2. A new candidate exceeds the current route by at least the hysteresis margin: $S_{\text{new}} \ge S_{\text{curr}} + \Delta_{\text{hyst}}$ (`ReplanReason.BETTER_ROUTE_AVAILABLE`).
     3. Target resolution state changes (`TARGET_FOUND_OR_CHANGED`, `TARGET_LOST_OR_STALE`).
     4. Goal reaches completion (`GOAL_COMPLETED`).
   - Eliminates frame-to-frame direction oscillation.

5. **Goal Completion Evaluator**:
   - **Directional Goal**: Satisfied when stable route in the requested direction has been followed or aligned.
   - **Semantic Goal**: Evaluates relative distance/depth and azimuth alignment ($\le 1.0\text{ m}$ calibrated or relative depth $\le 0.25$ and bearing $|\theta| \le 15^\circ$).
   - Completion status is latched and reported in structured outputs.

6. **Full Baseline Preservation**:
   - When `--goal-type` is omitted or `None`, `GoalNavigationManager` operates in pass-through mode:
   - Evaluated decisions exactly match baseline `DecisionStateRecord`.
   - Zero alteration to existing perception, tracking, geometry, or path scoring logic.



