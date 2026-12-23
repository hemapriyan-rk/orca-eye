"""
ORCA EYE — Structured Navigation & Scene State Contract
========================================================
Exposes fine-grained, structured intermediate outputs from the perception,
geometry, free-space, path planning, safety, and decision pipelines.

This module is designed to be:
  1. Additive & minimally invasive: Wraps existing internal calculations
     without altering mathematics, thresholds, or triggering duplicate compute.
  2. Pure & Lightweight: Fast extraction into dataclasses with full JSON serialization.
  3. Ground truth aware: Distinguishes explicitly between raw continuous relative
     metrics (e.g. MiDaS relative depth) and qualitative coarse descriptors
     (e.g. NEAR / MEDIUM / FAR, LEFT / CENTER / RIGHT).
  4. Preparation for Persistent Scene Memory & Goal-Conditioned Navigation:
     Provides the per-frame structured atomic units required for future multi-frame
     temporal aggregation and semantic scene graphs.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Qualitative Categorization Helpers (Derived Cheaply from Continuous Values)
# ---------------------------------------------------------------------------

def classify_horizontal_sector(relative_bearing_deg: float) -> str:
    """
    Qualitative horizontal sector from optical bearing angle.
      LEFT   : bearing < -15.0 deg
      RIGHT  : bearing > +15.0 deg
      CENTER : -15.0 deg <= bearing <= +15.0 deg
    """
    if relative_bearing_deg < -15.0:
        return "LEFT"
    elif relative_bearing_deg > 15.0:
        return "RIGHT"
    return "CENTER"


def classify_depth_category(relative_distance: float) -> str:
    """
    Qualitative depth category from normalized relative distance [0.0, 1.0].
    NOTE: MiDaS depth is non-metric and relative (0 = closest, 1 = farthest).
      NEAR   : distance < 0.35
      MEDIUM : 0.35 <= distance < 0.70
      FAR    : distance >= 0.70
    """
    if relative_distance < 0.35:
        return "NEAR"
    elif relative_distance < 0.70:
        return "MEDIUM"
    return "FAR"


def classify_traversability(is_frontal_blocked: bool, center_clearance: float, lateral_warning: Optional[str] = None) -> str:
    """
    Qualitative corridor traversability descriptor.
      BLOCKED : frontal collision detected or clearance < 0.25
      CAUTION : clearance < 0.45 or lateral proximity warning
      CLEAR   : wide corridor ahead
    """
    if is_frontal_blocked or center_clearance < 0.25:
        return "BLOCKED"
    elif center_clearance < 0.45 or lateral_warning is not None:
        return "CAUTION"
    return "CLEAR"


def classify_risk_level(
    is_stop: bool,
    is_caution: bool,
    dynamic_conflict: bool,
    time_to_collision: Optional[float],
    min_clearance: float,
) -> str:
    """
    Qualitative safety risk level.
      CRITICAL : immediate stop required or TTC < 1.0s
      HIGH     : dynamic conflict or TTC < 2.5s or caution triggered
      MEDIUM   : low clearance (< 0.45)
      LOW      : clear, safe path
    """
    if is_stop or (time_to_collision is not None and time_to_collision < 1.0):
        return "CRITICAL"
    elif is_caution or dynamic_conflict or (time_to_collision is not None and time_to_collision < 2.5):
        return "HIGH"
    elif min_clearance < 0.45:
        return "MEDIUM"
    return "LOW"


# ---------------------------------------------------------------------------
# Structured Object State
# ---------------------------------------------------------------------------

@dataclass
class ObjectStateRecord:
    """
    Fine-grained object record fusing detector identity, temporal tracking,
    relative depth, kinematics, and spatial sector.
    """
    object_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: List[int]                                            # [x1, y1, x2, y2] in pixels
    center: List[float]                                        # [cx, cy] in pixels
    bottom_center: List[float]                                 # [bottom_cx, bottom_cy] ground contact
    relative_depth: float                                      # Normalized depth [0, 1] (0=closest)
    relative_distance: float                                   # Explicit relative distance [0, 1]
    relative_bearing_deg: float                                # Degrees from camera optical axis (-left, +right)
    horizontal_sector: str                                     # "LEFT" | "CENTER" | "RIGHT"
    depth_category: str                                        # "NEAR" | "MEDIUM" | "FAR"
    velocity: List[float] = field(default_factory=lambda: [0.0, 0.0])  # [vx, vy] px/frame
    acceleration: List[float] = field(default_factory=lambda: [0.0, 0.0])
    motion_state: str = "uncertain"                            # stationary | approaching | receding | crossing | parallel | uncertain
    frames_tracked: int = 1                                    # Temporal age
    is_stable: bool = True
    disappeared_count: int = 0
    camera_id: str = "PRIMARY_CAM"
    navigation_relevance: float = 0.5                          # Priority score [0.0, 1.0]
    spatial_position_ground: Optional[List[float]] = None      # [gx, gy] (meters) if 3D geometry available

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": int(self.object_id),
            "class_id": int(self.class_id),
            "class_name": str(self.class_name),
            "confidence": round(float(self.confidence), 4),
            "bbox": [int(x) for x in self.bbox],
            "center": [round(float(c), 2) for c in self.center],
            "bottom_center": [round(float(c), 2) for c in self.bottom_center],
            "relative_depth": round(float(self.relative_depth), 4),
            "relative_distance": round(float(self.relative_distance), 4),
            "relative_bearing_deg": round(float(self.relative_bearing_deg), 2),
            "horizontal_sector": str(self.horizontal_sector),
            "depth_category": str(self.depth_category),
            "velocity": [round(float(v), 2) for v in self.velocity],
            "acceleration": [round(float(a), 2) for a in self.acceleration],
            "motion_state": str(self.motion_state),
            "frames_tracked": int(self.frames_tracked),
            "is_stable": bool(self.is_stable),
            "disappeared_count": int(self.disappeared_count),
            "camera_id": str(self.camera_id),
            "navigation_relevance": round(float(self.navigation_relevance), 3),
            "spatial_position_ground": [round(float(p), 2) for p in self.spatial_position_ground] if self.spatial_position_ground else None,
        }


# ---------------------------------------------------------------------------
# Structured Free-Space & Traversability State
# ---------------------------------------------------------------------------

@dataclass
class FreeSpaceState:
    """
    Exposes free-space distribution, sector clearance, wall warnings,
    and coarse traversability without duplicating pixel grid operations.
    """
    free_fraction: float = 0.0
    obstacle_fraction: float = 0.0
    unknown_fraction: float = 0.0
    uncertainty: float = 0.0
    left_clearance: float = 1.0
    center_clearance: float = 1.0
    right_clearance: float = 1.0
    is_frontal_blocked: bool = False
    lateral_warning: Optional[str] = None                      # None | "LEFT" | "RIGHT"
    traversability: str = "CLEAR"                              # "CLEAR" | "CAUTION" | "BLOCKED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "free_fraction": round(float(self.free_fraction), 4),
            "obstacle_fraction": round(float(self.obstacle_fraction), 4),
            "unknown_fraction": round(float(self.unknown_fraction), 4),
            "uncertainty": round(float(self.uncertainty), 4),
            "left_clearance": round(float(self.left_clearance), 3),
            "center_clearance": round(float(self.center_clearance), 3),
            "right_clearance": round(float(self.right_clearance), 3),
            "is_frontal_blocked": bool(self.is_frontal_blocked),
            "lateral_warning": self.lateral_warning,
            "traversability": str(self.traversability),
        }


# ---------------------------------------------------------------------------
# Structured 3D Geometry State
# ---------------------------------------------------------------------------

@dataclass
class GeometryState:
    """
    Exposes physical 3D scene parameters and metric corridor clearance.
    """
    floor_height_m: Optional[float] = None                     # Camera height above ground plane (~1.2m)
    pitch_deg: Optional[float] = None                          # Estimated camera pitch tilt
    frontal_clearance_m: Optional[float] = None                # Metric distance ahead before obstacle
    is_frontal_collision: bool = False
    best_direction: Optional[str] = None
    corridors: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # direction -> metrics

    def to_dict(self) -> Dict[str, Any]:
        return {
            "floor_height_m": round(float(self.floor_height_m), 3) if self.floor_height_m is not None else None,
            "pitch_deg": round(float(self.pitch_deg), 2) if self.pitch_deg is not None else None,
            "frontal_clearance_m": round(float(self.frontal_clearance_m), 2) if self.frontal_clearance_m is not None else None,
            "is_frontal_collision": bool(self.is_frontal_collision),
            "best_direction": self.best_direction,
            "corridors": self.corridors,
        }


# ---------------------------------------------------------------------------
# Structured Path State & Candidate Breakdown
# ---------------------------------------------------------------------------

@dataclass
class CandidatePathState:
    """
    Evaluated metrics for an individual candidate trajectory.
    """
    direction: str
    angle_deg: float
    total_score: float
    clearance: float
    risk: float
    uncertainty: float
    dynamic_conflict_score: float = 0.0
    corridor_3d_clearance_m: Optional[float] = None
    is_admissible: bool = True
    is_selected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "direction": str(self.direction),
            "angle_deg": round(float(self.angle_deg), 1),
            "total_score": round(float(self.total_score), 4),
            "clearance": round(float(self.clearance), 4),
            "risk": round(float(self.risk), 4),
            "uncertainty": round(float(self.uncertainty), 4),
            "dynamic_conflict_score": round(float(self.dynamic_conflict_score), 4),
            "corridor_3d_clearance_m": round(float(self.corridor_3d_clearance_m), 2) if self.corridor_3d_clearance_m is not None else None,
            "is_admissible": bool(self.is_admissible),
            "is_selected": bool(self.is_selected),
        }


@dataclass
class PathState:
    """
    Summary of the path planning layer exposing both the winning trajectory
    and the evaluated candidate options with full score breakdowns.
    """
    selected_direction: str = "STRAIGHT"
    selected_score: float = 0.0
    selected_clearance: float = 0.0
    selected_uncertainty: float = 0.0
    candidates: List[CandidatePathState] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_direction": str(self.selected_direction),
            "selected_score": round(float(self.selected_score), 4),
            "selected_clearance": round(float(self.selected_clearance), 4),
            "selected_uncertainty": round(float(self.selected_uncertainty), 4),
            "candidates": [c.to_dict() for c in self.candidates],
        }


# ---------------------------------------------------------------------------
# Structured Safety & Conflict State
# ---------------------------------------------------------------------------

@dataclass
class SafetyState:
    """
    Fine-grained safety assessment including TTC, dynamic conflicts,
    wall proximity warnings, and critical entity identifiers.
    """
    nearest_obstacle_distance: float = 999.0
    time_to_collision: Optional[float] = None                  # Imminent dynamic collision horizon in seconds
    dynamic_conflict: bool = False
    wall_warning: Optional[str] = None                         # None | "LEFT" | "RIGHT" | "FRONTAL"
    critical_entities: List[int] = field(default_factory=list) # IDs in critical region E_k
    risk_level: str = "LOW"                                    # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nearest_obstacle_distance": round(float(self.nearest_obstacle_distance), 3),
            "time_to_collision": round(float(self.time_to_collision), 2) if self.time_to_collision is not None else None,
            "dynamic_conflict": bool(self.dynamic_conflict),
            "wall_warning": self.wall_warning,
            "critical_entities": [int(eid) for eid in self.critical_entities],
            "risk_level": str(self.risk_level),
        }


# ---------------------------------------------------------------------------
# Structured Perceptual Support State
# ---------------------------------------------------------------------------

@dataclass
class PerceptualSupportState:
    """
    Navigation-coupled perceptual support metrics (rho_FOV, S_cam, admissibility).
    """
    camera_support: float = 1.0                                # Support score S_cam in [0, 1]
    responsible_camera: str = "PRIMARY_CAM"
    responsibility_state: str = "PRIMARY"                      # PRIMARY | PRE_ARM | TRANSFER | SECONDARY
    admissibility_status: str = "ADMISSIBLE"                   # ADMISSIBLE | INADMISSIBLE
    rho_fov: Dict[int, float] = field(default_factory=dict)    # entity_id -> predicted continuous survival [0, 1]
    corridor_support: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "camera_support": round(float(self.camera_support), 4),
            "responsible_camera": str(self.responsible_camera),
            "responsibility_state": str(self.responsibility_state),
            "admissibility_status": str(self.admissibility_status),
            "rho_fov": {int(k): round(float(v), 4) for k, v in self.rho_fov.items()},
            "corridor_support": self.corridor_support,
        }


# ---------------------------------------------------------------------------
# Structured Decision State
# ---------------------------------------------------------------------------

@dataclass
class DecisionStateRecord:
    """
    Exposes the navigation action alongside the decision factors and stability.
    """
    command: str = "STRAIGHT"
    decision: str = "GO"                                       # "GO" | "CAUTION" | "STOP" | "SLOW" | "TURN"
    reason: str = "CLEAR_PATH"
    confidence: float = 0.8
    recommended_direction: str = "STRAIGHT"
    stability_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "command": str(self.command),
            "decision": str(self.decision),
            "reason": str(self.reason),
            "confidence": round(float(self.confidence), 4),
            "recommended_direction": str(self.recommended_direction),
            "stability_metrics": self.stability_metrics,
        }


# ---------------------------------------------------------------------------
# Stage B Camera Responsibility & State Record
# ---------------------------------------------------------------------------

@dataclass
class CameraState:
    """
    Per-camera operational record in dual-primary arrays (CAM0 / CAM1).
    """
    camera_id: str
    is_active: bool = True
    observed_entity_count: int = 0
    associated_entity_count: int = 0
    mean_rho_fov: float = 1.0
    is_responsible: bool = True
    responsibility_state: str = "PRIMARY"                      # PRIMARY | PRE_ARM | TRANSFER | SECONDARY | RELEASED
    handover_mode: Optional[str] = None
    reason: str = "NORMAL_TRACKING"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "camera_id": str(self.camera_id),
            "is_active": bool(self.is_active),
            "observed_entity_count": int(self.observed_entity_count),
            "associated_entity_count": int(self.associated_entity_count),
            "mean_rho_fov": round(float(self.mean_rho_fov), 4),
            "is_responsible": bool(self.is_responsible),
            "responsibility_state": str(self.responsibility_state),
            "handover_mode": self.handover_mode,
            "reason": str(self.reason),
        }


# ---------------------------------------------------------------------------
# Stage B Multi-Camera Visual & Overlap Uncertainty State
# ---------------------------------------------------------------------------

@dataclass
class MultiCameraVisualState:
    """
    Structured Stage B multi-camera coverage and overlap uncertainty state.
    Provides authoritative spatial and confidence metrics for multi-camera visualization
    and future Scene Memory fusion.
    """
    camera_coverage: Dict[str, List[float]] = field(default_factory=lambda: {
        "CAM0": [-50.0, 15.0],
        "CAM1": [-15.0, 50.0],
    })
    overlap_bounds_deg: List[float] = field(default_factory=lambda: [-15.0, 15.0])
    overlap_state: str = "NO_TARGET"           # STABLE | AMBIGUOUS | INCONSISTENT | NO_TARGET
    overlap_confidence: float = 1.0            # Confidence in overlap observation [0.0, 1.0]
    overlap_details: str = "CLEAR"
    world_forward_deg: float = 0.0
    responsible_camera: str = "CAM0"           # CAM0 | CAM1 | SHARED | NONE
    handover_state: str = "PRIMARY"            # PRIMARY | PRE_ARM | TRANSFER | SECONDARY | RELEASED
    association_confidence: Optional[float] = None
    active_overlap_entities: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "camera_coverage": self.camera_coverage,
            "overlap_bounds_deg": [round(float(b), 1) for b in self.overlap_bounds_deg],
            "overlap_state": str(self.overlap_state),
            "overlap_confidence": round(float(self.overlap_confidence), 4),
            "overlap_details": str(self.overlap_details),
            "world_forward_deg": round(float(self.world_forward_deg), 1),
            "responsible_camera": str(self.responsible_camera),
            "handover_state": str(self.handover_state),
            "association_confidence": round(float(self.association_confidence), 4) if self.association_confidence is not None else None,
            "active_overlap_entities": int(self.active_overlap_entities),
        }


def compute_overlap_state(
    entity_states: Optional[Dict[int, Any]] = None,
    associations: Optional[List[Any]] = None,
    obs0_list: Optional[List[Any]] = None,
    obs1_list: Optional[List[Any]] = None,
) -> Tuple[str, float, str, Optional[float], int]:
    """
    Evaluates perceptual overlap confidence / uncertainty in the calibrated geometric
    overlap window [-15.0 deg, +15.0 deg].

    Returns:
      (overlap_state, overlap_confidence, overlap_details, assoc_confidence, num_overlap_entities)
    """
    overlap_min_deg = -15.0
    overlap_max_deg = 15.0

    # 1. Identify entities in the overlap window [-15 deg, +15 deg]
    overlap_entities = []
    for ent in (entity_states.values() if entity_states else []):
        in_overlap = False
        for cam_id, obs in getattr(ent, "observations", {}).items():
            if obs and getattr(obs, "in_fov", False):
                b_deg = getattr(obs, "bearing_deg", None)
                if b_deg is None and getattr(obs, "world_pos", None):
                    wx, wy = obs.world_pos
                    b_deg = math.degrees(math.atan2(wx, max(wy, 1e-4)))
                if b_deg is not None and (overlap_min_deg <= b_deg <= overlap_max_deg):
                    in_overlap = True
                    break
        if in_overlap:
            overlap_entities.append(ent)

    if not overlap_entities:
        return "NO_TARGET", 1.0, "CLEAR (0 TARGETS)", None, 0

    # 2. Check association & consistency of overlap entities
    fused_entities = []
    asymmetric_entities = []
    inconsistent_entities = []

    for ent in overlap_entities:
        has_obs0 = "CAM0" in ent.observations and getattr(ent.observations["CAM0"], "in_fov", False)
        has_obs1 = "CAM1" in ent.observations and getattr(ent.observations["CAM1"], "in_fov", False)

        if has_obs0 and has_obs1:
            assoc_conf = getattr(ent, "association_confidence", 0.0)
            p0 = getattr(ent.observations["CAM0"], "world_pos", None)
            p1 = getattr(ent.observations["CAM1"], "world_pos", None)
            spatial_dist = math.hypot(p0[0] - p1[0], p0[1] - p1[1]) if (p0 and p1) else 0.0

            if spatial_dist > 1.20:
                inconsistent_entities.append((ent, spatial_dist))
            elif assoc_conf >= 0.70:
                fused_entities.append((ent, assoc_conf))
            else:
                asymmetric_entities.append((ent, assoc_conf))
        else:
            asymmetric_entities.append((ent, 0.0))

    num_ents = len(overlap_entities)
    if inconsistent_entities:
        mean_d = float(np.mean([d for _, d in inconsistent_entities]))
        return "INCONSISTENT", 0.30, f"SPATIAL DIVERGENCE ({mean_d:.1f}m > 1.2m)", None, num_ents

    if fused_entities:
        mean_assoc = float(np.mean([c for _, c in fused_entities]))
        details = f"{len(fused_entities)} FUSED (A01: {mean_assoc*100:.0f}%)"
        if asymmetric_entities:
            details += f" + {len(asymmetric_entities)} ASYM"
        return "STABLE", mean_assoc, details, mean_assoc, num_ents

    if asymmetric_entities:
        cam_sources = []
        for ent, _ in asymmetric_entities:
            if "CAM0" in ent.observations and getattr(ent.observations["CAM0"], "in_fov", False):
                cam_sources.append("CAM0")
            if "CAM1" in ent.observations and getattr(ent.observations["CAM1"], "in_fov", False):
                cam_sources.append("CAM1")
        source_str = f"ASYMMETRIC ({'/'.join(sorted(set(cam_sources))) if cam_sources else 'PARTIAL'})"
        return "AMBIGUOUS", 0.50, source_str, None, num_ents

    return "NO_TARGET", 1.0, "CLEAR (0 TARGETS)", None, 0


# ---------------------------------------------------------------------------
# Master Frame State Container
# ---------------------------------------------------------------------------

@dataclass
class FrameState:
    """
    Canonical, unified per-frame structured navigation and perception state.
    Serves as the structured bridge between Stage A/B perception-navigation and
    future Persistent Scene Memory / Goal-Conditioned Navigation layers.
    """
    frame_id: int
    timestamp: float
    pipeline_stage: str = "STAGE_A"                            # "STAGE_A" | "STAGE_B"
    primary_camera_id: str = "PRIMARY_CAM"
    objects: List[ObjectStateRecord] = field(default_factory=list)
    free_space: FreeSpaceState = field(default_factory=FreeSpaceState)
    geometry: Optional[GeometryState] = None
    paths: PathState = field(default_factory=PathState)
    safety: SafetyState = field(default_factory=SafetyState)
    perceptual_support: PerceptualSupportState = field(default_factory=PerceptualSupportState)
    decision: DecisionStateRecord = field(default_factory=DecisionStateRecord)
    cameras: Dict[str, CameraState] = field(default_factory=dict)
    multi_camera: Optional[MultiCameraVisualState] = None
    scene_memory: Optional[Any] = None
    goal_navigation: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert the entire FrameState into a clean, JSON-serializable dictionary."""
        sm_dict = None
        if self.scene_memory is not None:
            sm_dict = self.scene_memory.to_dict() if hasattr(self.scene_memory, "to_dict") else self.scene_memory

        gn_dict = None
        if self.goal_navigation is not None:
            gn_dict = self.goal_navigation.to_dict() if hasattr(self.goal_navigation, "to_dict") else self.goal_navigation

        return {
            "frame_id": int(self.frame_id),
            "timestamp": round(float(self.timestamp), 4),
            "pipeline_stage": str(self.pipeline_stage),
            "primary_camera_id": str(self.primary_camera_id),
            "objects": [obj.to_dict() for obj in self.objects],
            "free_space": self.free_space.to_dict(),
            "geometry": self.geometry.to_dict() if self.geometry is not None else None,
            "paths": self.paths.to_dict(),
            "safety": self.safety.to_dict(),
            "perceptual_support": self.perceptual_support.to_dict(),
            "decision": self.decision.to_dict(),
            "cameras": {k: cam.to_dict() for k, cam in self.cameras.items()},
            "multi_camera": self.multi_camera.to_dict() if self.multi_camera is not None else None,
            "scene_memory": sm_dict,
            "goal_navigation": gn_dict,
        }



# ---------------------------------------------------------------------------
# Zero-Cost State Builders
# ---------------------------------------------------------------------------

def build_stage_a_frame_state(
    frame_id: int,
    timestamp: float,
    camera_id: str = "PRIMARY_CAM",
    spatial_entities: Optional[List[Any]] = None,
    tracks: Optional[List[Any]] = None,
    freespace_result: Optional[Any] = None,
    spatial_map: Optional[Any] = None,
    wall_proximity: Optional[Dict[str, Any]] = None,
    geometry_3d_result: Optional[Any] = None,
    candidates: Optional[List[Any]] = None,
    decision: Optional[Any] = None,
    active_conflicts: Optional[List[Any]] = None,
    corridor_support: Optional[Dict[str, Any]] = None,
    stability: Optional[Dict[str, Any]] = None,
    scene_memory_state: Optional[Any] = None,
    goal_navigation_state: Optional[Any] = None,
) -> FrameState:
    """
    Construct a FrameState for Stage A single-camera pipeline.
    Pure data packaging — executes in < 0.1ms with zero redundant compute.
    """
    # 1. Objects
    object_records: List[ObjectStateRecord] = []
    track_lookup = {t.track_id: t for t in (tracks or []) if hasattr(t, "track_id")}

    for entity in (spatial_entities or []):
        tid = getattr(entity, "track_id", 0)
        trk = track_lookup.get(tid)

        rel_dist = float(getattr(entity, "relative_distance", 0.5))
        bearing_deg = float(getattr(entity, "relative_bearing", 0.0))
        bbox = list(getattr(entity, "bbox", [0, 0, 0, 0]))
        img_pos = list(getattr(entity, "image_position", [0.0, 0.0]))
        grd_pos = list(getattr(entity, "ground_position", [0.0, 0.0]))

        # Velocity & motion
        vel = list(getattr(trk, "velocity", getattr(entity, "velocity", [0.0, 0.0])))
        acc = list(getattr(trk, "acceleration", getattr(entity, "acceleration", [0.0, 0.0])))
        motion = getattr(trk, "motion_state", getattr(entity, "motion_direction", "uncertain"))
        age = int(getattr(trk, "age", 1))
        stable = bool(getattr(trk, "is_stable", True))
        disappeared = int(getattr(trk, "disappeared", 0))

        # Ground coords in metric space if geometry available
        ground_3d = None
        if hasattr(entity, "spatial_position_ground") and entity.spatial_position_ground:
            ground_3d = list(entity.spatial_position_ground)
        elif geometry_3d_result is not None:
            # Approximate ground plane projection from bearing and distance
            dist_m = max(0.5, rel_dist * 6.0)
            b_rad = math.radians(bearing_deg)
            ground_3d = [dist_m * math.sin(b_rad), dist_m * math.cos(b_rad)]

        rec = ObjectStateRecord(
            object_id=tid,
            class_id=int(getattr(entity, "class_id", 0)),
            class_name=str(getattr(entity, "class_name", "obstacle")),
            confidence=float(getattr(entity, "confidence", 0.5)),
            bbox=bbox,
            center=img_pos,
            bottom_center=grd_pos,
            relative_depth=rel_dist,
            relative_distance=rel_dist,
            relative_bearing_deg=bearing_deg,
            horizontal_sector=classify_horizontal_sector(bearing_deg),
            depth_category=classify_depth_category(rel_dist),
            velocity=vel,
            acceleration=acc,
            motion_state=motion,
            frames_tracked=age,
            is_stable=stable,
            disappeared_count=disappeared,
            camera_id=str(getattr(entity, "camera_id", camera_id)),
            navigation_relevance=float(getattr(entity, "navigation_relevance", 0.5)),
            spatial_position_ground=ground_3d,
        )
        object_records.append(rec)

    # 2. Free-space
    fs_stats = getattr(freespace_result, "statistics", {}) if freespace_result else {}
    free_frac = float(fs_stats.get("free_fraction", 0.0))
    obs_frac = float(fs_stats.get("obstacle_fraction", 0.0))
    unk_frac = float(fs_stats.get("unknown_fraction", 0.0))
    fs_unc = float(getattr(freespace_result, "uncertainty", 0.0))

    wp = wall_proximity or {}
    left_c = float(wp.get("left_clearance", 1.0))
    right_c = float(wp.get("right_clearance", 1.0))
    center_c = float(wp.get("min_frontal_free", 1.0))
    is_frontal_blk = bool(wp.get("is_frontal_collision", False))
    lat_warn = wp.get("lateral_warning", None)
    trav = classify_traversability(is_frontal_blk, center_c, lat_warn)

    fs_state = FreeSpaceState(
        free_fraction=free_frac,
        obstacle_fraction=obs_frac,
        unknown_fraction=unk_frac,
        uncertainty=fs_unc,
        left_clearance=left_c,
        center_clearance=center_c,
        right_clearance=right_c,
        is_frontal_blocked=is_frontal_blk,
        lateral_warning=lat_warn,
        traversability=trav,
    )

    # 3. Geometry (3D)
    geom_state = None
    if geometry_3d_result is not None:
        corr_dict = {}
        for c_name, c_prof in getattr(geometry_3d_result, "corridors", {}).items():
            corr_dict[c_name] = {
                "clearance_m": round(float(getattr(c_prof, "clearance_m", 0.0)), 2),
                "min_lateral_margin_m": round(float(getattr(c_prof, "min_lateral_margin_m", 0.0)), 2),
                "is_blocked": bool(getattr(c_prof, "is_blocked", False)),
                "obstacle_count": int(getattr(c_prof, "obstacle_count", 0)),
            }
        geom_state = GeometryState(
            floor_height_m=getattr(geometry_3d_result, "floor_height_m", None),
            pitch_deg=getattr(geometry_3d_result, "pitch_deg", None),
            frontal_clearance_m=getattr(geometry_3d_result, "frontal_clearance_m", None),
            is_frontal_collision=bool(getattr(geometry_3d_result, "is_frontal_collision", False)),
            best_direction=getattr(geometry_3d_result, "best_direction", None),
            corridors=corr_dict,
        )

    # 4. Path State & Candidates
    sel_dir = getattr(decision, "selected_path_direction", "STRAIGHT") if decision else "STRAIGHT"
    cand_records: List[CandidatePathState] = []
    support_lookup = corridor_support or {}

    for cand in (candidates or []):
        cdir = getattr(cand, "direction", "")
        tot_score = float(getattr(cand, "total_score", getattr(cand, "score", 0.0)))
        clr = float(getattr(cand, "clearance", getattr(cand, "min_clearance", 0.0)))
        risk = float(getattr(cand, "risk", 0.0))
        unc = float(getattr(cand, "uncertainty", 0.0))
        dyn_cost = float(getattr(cand, "dynamic_conflict_score", 0.0))
        corr_3d = getattr(cand, "corridor_3d_clearance_m", None)

        # Corridor support / admissibility check
        cs_rec = support_lookup.get(cdir)
        is_adm = getattr(cs_rec, "is_admissible", True) if cs_rec else True

        c_state = CandidatePathState(
            direction=cdir,
            angle_deg=float(getattr(cand, "angle_deg", getattr(cand, "heading", 0.0))),
            total_score=tot_score,
            clearance=clr,
            risk=risk,
            uncertainty=unc,
            dynamic_conflict_score=dyn_cost,
            corridor_3d_clearance_m=corr_3d,
            is_admissible=is_adm,
            is_selected=(cdir == sel_dir),
        )
        cand_records.append(c_state)

    path_state = PathState(
        selected_direction=sel_dir,
        selected_score=float(getattr(decision, "score", 0.0)) if decision else 0.0,
        selected_clearance=float(getattr(decision, "clearance", 0.0)) if decision else 0.0,
        selected_uncertainty=float(getattr(decision, "uncertainty", 0.0)) if decision else 0.0,
        candidates=cand_records,
    )

    # 5. Safety
    has_dyn_conf = bool(getattr(decision, "dynamic_conflict", False) or bool(active_conflicts))
    ttc = getattr(decision, "time_to_possible_conflict", None)
    is_stop_flag = bool(getattr(decision, "is_stop", False) or (decision and decision.decision == "STOP"))
    is_caut_flag = bool(getattr(decision, "is_caution", False) or (decision and decision.decision == "CAUTION"))
    min_clr = float(getattr(decision, "clearance", 1.0)) if decision else 1.0

    risk_lvl = classify_risk_level(is_stop_flag, is_caut_flag, has_dyn_conf, ttc, min_clr)

    safety_state = SafetyState(
        nearest_obstacle_distance=float(getattr(decision, "nearest_obstacle_distance", 999.0)) if decision else 999.0,
        time_to_collision=ttc,
        dynamic_conflict=has_dyn_conf,
        wall_warning=getattr(decision, "wall_warning", None) if decision else None,
        critical_entities=list(getattr(decision, "critical_entities", [])) if decision else [],
        risk_level=risk_lvl,
    )

    # 6. Perceptual Support
    support_corr_dict = {}
    for k, v in (corridor_support or {}).items():
        support_corr_dict[k] = {
            "support_score": round(float(getattr(v, "support_score", 1.0)), 4),
            "is_admissible": bool(getattr(v, "is_admissible", True)),
            "reason": str(getattr(v, "reason", "")),
        }

    ps_state = PerceptualSupportState(
        camera_support=float(getattr(decision, "camera_support", 1.0)) if decision else 1.0,
        responsible_camera=str(getattr(decision, "responsible_camera", camera_id)) if decision else camera_id,
        responsibility_state=str(getattr(decision, "responsibility_state", "PRIMARY")) if decision else "PRIMARY",
        admissibility_status=str(getattr(decision, "admissibility_status", "ADMISSIBLE")) if decision else "ADMISSIBLE",
        rho_fov=dict(getattr(decision, "rho_fov", {})) if decision else {},
        corridor_support=support_corr_dict,
    )

    # 7. Decision Record
    dec_record = DecisionStateRecord(
        command=str(getattr(decision, "command", "STRAIGHT")) if decision else "STRAIGHT",
        decision=str(getattr(decision, "decision", "GO")) if decision else "GO",
        reason=str(getattr(decision, "reason", "CLEAR_PATH")) if decision else "CLEAR_PATH",
        confidence=float(getattr(decision, "decision_confidence", 0.8)) if decision else 0.8,
        recommended_direction=str(getattr(decision, "recommended_direction", sel_dir)) if decision else sel_dir,
        stability_metrics=stability or {},
    )

    # 8. Single Camera State
    cam_state = {
        camera_id: CameraState(
            camera_id=camera_id,
            is_active=True,
            observed_entity_count=len(object_records),
            associated_entity_count=0,
            mean_rho_fov=float(getattr(decision, "camera_support", 1.0)) if decision else 1.0,
            is_responsible=True,
            responsibility_state="PRIMARY",
            reason="SINGLE_CAMERA_BASELINE",
        )
    }

    return FrameState(
        frame_id=frame_id,
        timestamp=timestamp,
        pipeline_stage="STAGE_A",
        primary_camera_id=camera_id,
        objects=object_records,
        free_space=fs_state,
        geometry=geom_state,
        paths=path_state,
        safety=safety_state,
        perceptual_support=ps_state,
        decision=dec_record,
        cameras=cam_state,
        scene_memory=scene_memory_state,
        goal_navigation=goal_navigation_state,
    )


def build_stage_b_frame_state(
    frame_id: int,
    timestamp: float,
    spatial_entities: Optional[List[Any]] = None,
    entity_states: Optional[Dict[int, Any]] = None,
    associations: Optional[List[Any]] = None,
    obs0_list: Optional[List[Any]] = None,
    obs1_list: Optional[List[Any]] = None,
    handover_mgr: Optional[Any] = None,
    spatial_map: Optional[Any] = None,
    wall_proximity: Optional[Dict[str, Any]] = None,
    geometry_3d_result: Optional[Any] = None,
    candidates: Optional[List[Any]] = None,
    decision: Optional[Any] = None,
    corridor_support: Optional[Dict[str, Any]] = None,
    stability: Optional[Dict[str, Any]] = None,
    scene_memory_state: Optional[Any] = None,
    goal_navigation_state: Optional[Any] = None,
) -> FrameState:
    """
    Construct a FrameState for Stage B dual-camera pipeline.
    Captures cross-camera associations, per-camera responsibility, and joint support.
    """
    # Build standard components via Stage A builder
    base_state = build_stage_a_frame_state(
        frame_id=frame_id,
        timestamp=timestamp,
        camera_id="CAM0",
        spatial_entities=spatial_entities,
        freespace_result=None,
        spatial_map=spatial_map,
        wall_proximity=wall_proximity,
        geometry_3d_result=geometry_3d_result,
        candidates=candidates,
        decision=decision,
        active_conflicts=None,
        corridor_support=corridor_support,
        stability=stability,
        scene_memory_state=scene_memory_state,
        goal_navigation_state=goal_navigation_state,
    )
    base_state.pipeline_stage = "STAGE_B"

    # Incorporate CAM1 observations into structured objects if not already present
    existing_cam1_ids = {o.object_id for o in base_state.objects if getattr(o, "camera_id", None) == "CAM1"}
    if obs1_list:
        for o1 in obs1_list:
            t1_id = int(getattr(o1, "track_id", 0))
            if t1_id in existing_cam1_ids:
                continue
            b_deg = float(getattr(o1, "local_bearing_deg", getattr(o1, "world_bearing_deg", 0.0)))
            d_norm = min(1.0, max(0.0, float(getattr(o1, "distance_m", 1.0)) / 4.0))
            w_pos = getattr(o1, "world_pos", None)
            grd = [float(w_pos[0]), float(w_pos[1])] if w_pos else None
            rec1 = ObjectStateRecord(
                object_id=t1_id,
                class_id=0,
                class_name=str(getattr(o1, "class_name", "obstacle")),
                confidence=float(getattr(o1, "detection_confidence", 0.88)),
                bbox=list(getattr(o1, "bbox", [0, 0, 0, 0])) if getattr(o1, "bbox", None) else [0, 0, 0, 0],
                center=[0.0, 0.0],
                bottom_center=[0.0, 0.0],
                relative_depth=d_norm,
                relative_distance=d_norm,
                relative_bearing_deg=b_deg,
                horizontal_sector=classify_horizontal_sector(b_deg),
                depth_category=classify_depth_category(d_norm),
                velocity=list(getattr(o1, "world_vel", [0.0, 0.0])) if getattr(o1, "world_vel", None) else [0.0, 0.0],
                camera_id="CAM1",
                spatial_position_ground=grd,
            )
            base_state.objects.append(rec1)
            existing_cam1_ids.add(t1_id)

    # Stage B Camera States (CAM0 and CAM1)
    num_obs0 = len(obs0_list or [])
    num_obs1 = len(obs1_list or [])
    matched_count = len(associations or [])

    mean_rho0 = float(np.mean([getattr(o, "rho_fov", 1.0) for o in (obs0_list or [])])) if obs0_list else 1.0
    mean_rho1 = float(np.mean([getattr(o, "rho_fov", 1.0) for o in (obs1_list or [])])) if obs1_list else 1.0

    resp_cam = getattr(decision, "responsible_camera", "CAM0") if decision else "CAM0"
    mode_str = str(getattr(handover_mgr, "mode", "B2_PREDICTIVE")) if handover_mgr else "B2_PREDICTIVE"

    cam0_state = CameraState(
        camera_id="CAM0",
        is_active=True,
        observed_entity_count=num_obs0,
        associated_entity_count=matched_count,
        mean_rho_fov=mean_rho0,
        is_responsible=(resp_cam == "CAM0"),
        responsibility_state="PRIMARY",
        handover_mode=mode_str,
        reason="PRIMARY_CAM_FEED",
    )

    cam1_state = CameraState(
        camera_id="CAM1",
        is_active=True,
        observed_entity_count=num_obs1,
        associated_entity_count=matched_count,
        mean_rho_fov=mean_rho1,
        is_responsible=(resp_cam == "CAM1"),
        responsibility_state="SECONDARY",
        handover_mode=mode_str,
        reason="SECONDARY_CAM_FEED",
    )

    base_state.cameras = {
        "CAM0": cam0_state,
        "CAM1": cam1_state,
    }

    # Stage B Multi-Camera Visual & Overlap State
    ov_state, ov_conf, ov_details, assoc_conf, num_ov = compute_overlap_state(
        entity_states=entity_states,
        associations=associations,
        obs0_list=obs0_list,
        obs1_list=obs1_list,
    )
    handover_st = "PRIMARY"
    if entity_states:
        for ent in entity_states.values():
            st = getattr(ent, "responsibility_state", "PRIMARY")
            if st in ("PRE_ARM", "TRANSFER", "SECONDARY"):
                handover_st = st
                break

    mc_state = MultiCameraVisualState(
        camera_coverage={"CAM0": [-50.0, 15.0], "CAM1": [-15.0, 50.0]},
        overlap_bounds_deg=[-15.0, 15.0],
        overlap_state=ov_state,
        overlap_confidence=ov_conf,
        overlap_details=ov_details,
        world_forward_deg=0.0,
        responsible_camera=resp_cam,
        handover_state=handover_st,
        association_confidence=assoc_conf,
        active_overlap_entities=num_ov,
    )
    base_state.multi_camera = mc_state

    return base_state
