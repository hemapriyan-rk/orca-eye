"""
ORCA EYE — Persistent Scene Memory & Temporal Scene Understanding
=================================================================
Maintains a temporally consistent representation of the observed environment
across successive frames without re-running perception or altering the navigation planner.

Architecture:
  - PersistentEntity: Rich temporal entity record tracking identity across frames,
    lifecycle states, observation history, kinematics, and camera provenance.
  - SpatialMemoryGrid: Local egocentric persistent grid maintaining observed traversable
    space, obstacles, unknown space, and evidence aging/decay.
  - SceneMemoryManager: Orchestrates entity association, lifecycle state machine
    (TENTATIVE -> ACTIVE -> OCCLUDED -> STALE -> FORGOTTEN), dual-camera fusion,
    spatial memory aging, and structured output generation.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Entity Lifecycle States
# ---------------------------------------------------------------------------

class EntityLifecycleState(str, Enum):
    """
    Explicit lifecycle states for persistent scene entities:
      TENTATIVE : Initial observation, awaiting temporal confirmation.
      ACTIVE    : Confirmed persistent entity with consistent observations.
      OCCLUDED  : Temporarily unobserved while in FOV or behind near obstacles.
      STALE     : Evidence unrefreshed beyond staleness threshold; spatial estimate uncertain.
      FORGOTTEN : Retention limit exceeded; purged from active memory.
    """
    TENTATIVE = "TENTATIVE"
    ACTIVE = "ACTIVE"
    OCCLUDED = "OCCLUDED"
    STALE = "STALE"
    FORGOTTEN = "FORGOTTEN"


# ---------------------------------------------------------------------------
# Persistent Scene Entity Representation
# ---------------------------------------------------------------------------

class PersistentEntity:
    """
    Maintains persistent identity, multi-camera provenance, geometric attributes,
    temporal stability, and observation history for an observed physical entity.
    """

    def __init__(
        self,
        persistent_id: int,
        class_id: int,
        class_name: str,
        frame_id: int,
        timestamp: float,
        tracker_id: Optional[int] = None,
        source_camera: str = "PRIMARY_CAM",
        confidence: float = 0.80,
        bbox: Optional[List[int]] = None,
        center: Optional[List[float]] = None,
        bottom_center: Optional[List[float]] = None,
        relative_depth: float = 0.5,
        relative_distance: float = 0.5,
        relative_bearing_deg: float = 0.0,
        horizontal_sector: str = "CENTER",
        depth_category: str = "MEDIUM",
        spatial_position_ground: Optional[List[float]] = None,
        velocity: Optional[List[float]] = None,
        motion_state: str = "uncertain",
        navigation_relevance: float = 0.5,
        global_entity_id: Optional[int] = None,
        max_history_len: int = 10,
    ) -> None:
        self.persistent_id: int = int(persistent_id)
        self.class_id: int = int(class_id)
        self.class_name: str = str(class_name)
        self.global_entity_id: Optional[int] = global_entity_id

        # Camera provenance & tracker mapping
        self.primary_camera_id: str = str(source_camera)
        self.source_cameras: List[str] = [str(source_camera)]
        self.camera_tracker_ids: Dict[str, int] = {}
        if tracker_id is not None:
            self.camera_tracker_ids[str(source_camera)] = int(tracker_id)

        # Lifecycle & Observation State
        self.lifecycle_state: EntityLifecycleState = EntityLifecycleState.TENTATIVE
        self.observation_state: str = "VISIBLE"  # VISIBLE | OCCLUDED | OUT_OF_FOV | STALE
        self.is_stale: bool = False

        # Current Spatial & Geometric Attributes
        self.bbox: Optional[List[int]] = list(bbox) if bbox else None
        self.center: Optional[List[float]] = list(center) if center else None
        self.bottom_center: Optional[List[float]] = list(bottom_center) if bottom_center else None
        self.relative_depth: float = float(relative_depth)
        self.relative_distance: float = float(relative_distance)
        self.relative_bearing_deg: float = float(relative_bearing_deg)
        self.horizontal_sector: str = str(horizontal_sector)
        self.depth_category: str = str(depth_category)
        self.spatial_position_ground: Optional[List[float]] = list(spatial_position_ground) if spatial_position_ground else None

        # Kinematics & Temporal Persistence
        self.confidence: float = float(confidence)
        self.velocity: List[float] = list(velocity) if velocity else [0.0, 0.0]
        self.motion_state: str = str(motion_state)
        self.navigation_relevance: float = float(navigation_relevance)
        self.temporal_persistence_score: float = 0.50

        # Temporal Tracking Counters
        self.first_seen_frame: int = int(frame_id)
        self.last_seen_frame: int = int(frame_id)
        self.first_seen_timestamp: float = float(timestamp)
        self.last_seen_timestamp: float = float(timestamp)
        self.observation_count: int = 1
        self.frames_unobserved: int = 0
        self.time_since_last_observed_s: float = 0.0

        # Association Telemetry & Uncertainty
        self.association_confidence: Optional[float] = 1.0
        self.association_conflict: bool = False

        # Observation History (bounded circular buffer)
        self.max_history_len: int = max_history_len
        self.observation_history: deque = deque(maxlen=max_history_len)
        self._record_history_entry(frame_id, timestamp)

    def _record_history_entry(self, frame_id: int, timestamp: float) -> None:
        """Appends a compact historical snapshot of the entity's state."""
        self.observation_history.append({
            "frame_id": int(frame_id),
            "timestamp": round(float(timestamp), 4),
            "bearing_deg": round(float(self.relative_bearing_deg), 2),
            "relative_depth": round(float(self.relative_depth), 4),
            "center": [round(float(c), 1) for c in self.center] if self.center else None,
            "ground_pos": [round(float(p), 2) for p in self.spatial_position_ground] if self.spatial_position_ground else None,
            "cameras": list(self.source_cameras),
        })

    def update_observation(
        self,
        frame_id: int,
        timestamp: float,
        source_camera: str,
        confidence: float,
        bbox: Optional[List[int]],
        center: Optional[List[float]],
        bottom_center: Optional[List[float]],
        relative_depth: float,
        relative_distance: float,
        relative_bearing_deg: float,
        horizontal_sector: str,
        depth_category: str,
        spatial_position_ground: Optional[List[float]] = None,
        tracker_id: Optional[int] = None,
        velocity: Optional[List[float]] = None,
        motion_state: Optional[str] = None,
        navigation_relevance: Optional[float] = None,
        association_confidence: Optional[float] = None,
        association_conflict: bool = False,
    ) -> None:
        """
        Updates persistent entity with a fresh observation from the current frame.
        """
        self.last_seen_frame = int(frame_id)
        self.last_seen_timestamp = float(timestamp)
        self.observation_count += 1
        self.frames_unobserved = 0
        self.time_since_last_observed_s = 0.0
        self.observation_state = "VISIBLE"
        self.is_stale = False

        # Source camera attribution
        cam_str = str(source_camera)
        if cam_str not in self.source_cameras:
            self.source_cameras.append(cam_str)
        if tracker_id is not None:
            self.camera_tracker_ids[cam_str] = int(tracker_id)

        # Geometric & spatial update
        if bbox is not None:
            self.bbox = list(bbox)
        if center is not None:
            self.center = list(center)
        if bottom_center is not None:
            self.bottom_center = list(bottom_center)

        self.relative_depth = float(relative_depth)
        self.relative_distance = float(relative_distance)
        self.relative_bearing_deg = float(relative_bearing_deg)
        self.horizontal_sector = str(horizontal_sector)
        self.depth_category = str(depth_category)

        if spatial_position_ground is not None:
            self.spatial_position_ground = list(spatial_position_ground)

        self.confidence = float(confidence)
        if velocity is not None:
            self.velocity = list(velocity)
        if motion_state is not None:
            self.motion_state = str(motion_state)
        if navigation_relevance is not None:
            self.navigation_relevance = float(navigation_relevance)

        self.association_confidence = association_confidence
        self.association_conflict = bool(association_conflict)

        # Persistence score increases monotonically with consistent observations
        self.temporal_persistence_score = min(1.0, 0.40 + 0.10 * math.log2(self.observation_count + 1))

        # Record to history
        self._record_history_entry(frame_id, timestamp)

    def mark_unobserved(self, frame_id: int, timestamp: float, in_camera_fov: bool = True) -> None:
        """
        Marks entity as unobserved in the current frame and ages its temporal state.
        """
        self.frames_unobserved += 1
        self.time_since_last_observed_s = max(0.0, float(timestamp) - self.last_seen_timestamp)

        # Distinguish between leaving FOV vs occlusion within FOV
        if not in_camera_fov:
            self.observation_state = "OUT_OF_FOV"
        else:
            self.observation_state = "OCCLUDED"

        # Decay persistence score when unobserved
        self.temporal_persistence_score = max(0.05, self.temporal_persistence_score * 0.94)

    def to_dict(self) -> Dict[str, Any]:
        """Compact serialization for structured logs and FrameState."""
        return {
            "persistent_id": int(self.persistent_id),
            "class_id": int(self.class_id),
            "class_name": str(self.class_name),
            "lifecycle_state": self.lifecycle_state.value,
            "observation_state": str(self.observation_state),
            "is_stale": bool(self.is_stale),
            "source_cameras": list(self.source_cameras),
            "confidence": round(float(self.confidence), 4),
            "relative_bearing_deg": round(float(self.relative_bearing_deg), 2),
            "relative_depth": round(float(self.relative_depth), 4),
            "relative_distance": round(float(self.relative_distance), 4),
            "horizontal_sector": str(self.horizontal_sector),
            "depth_category": str(self.depth_category),
            "bbox": [int(b) for b in self.bbox] if self.bbox else None,
            "center": [round(float(c), 1) for c in self.center] if self.center else None,
            "spatial_position_ground": [round(float(p), 2) for p in self.spatial_position_ground] if self.spatial_position_ground else None,
            "velocity": [round(float(v), 2) for v in self.velocity],
            "motion_state": str(self.motion_state),
            "first_seen_frame": int(self.first_seen_frame),
            "last_seen_frame": int(self.last_seen_frame),
            "observation_count": int(self.observation_count),
            "frames_unobserved": int(self.frames_unobserved),
            "temporal_persistence_score": round(float(self.temporal_persistence_score), 4),
            "association_conflict": bool(self.association_conflict),
        }


# ---------------------------------------------------------------------------
# Spatial Scene Memory Grid
# ---------------------------------------------------------------------------

class SpatialMemoryGrid:
    """
    Maintains a persistent, local egocentric grid of traversable space,
    obstacles, and unknown space with evidence aging and temporal decay.
    """

    def __init__(self, rows: int = 10, cols: int = 20) -> None:
        self.rows: int = int(rows)
        self.cols: int = int(cols)

        # 2D arrays:
        # cell_age: frames elapsed since cell was last directly observed
        self.cell_age: np.ndarray = np.full((self.rows, self.cols), 999, dtype=np.int32)
        # Persistent obstacle evidence in [0.0, 1.0]
        self.obstacle_evidence: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.float32)
        # Persistent free-space evidence in [0.0, 1.0]
        self.free_evidence: np.ndarray = np.full((self.rows, self.cols), 0.5, dtype=np.float32)
        # Qualitative state classification
        # 0: UNKNOWN, 1: TRAVERSABLE_CURRENT, 2: TRAVERSABLE_REMEMBERED,
        # 3: OBSTACLE_CURRENT, 4: OBSTACLE_REMEMBERED, 5: STALE
        self.traversability_state: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.int32)

    def update(
        self,
        spatial_map: Any,
        frame_id: int,
        timestamp: float,
        decay_factor: float = 0.95,
        stale_frames: int = 15,
    ) -> None:
        """
        Updates persistent spatial memory from current spatial map outputs,
        decaying unobserved evidence and aging historical cells.
        """
        if spatial_map is not None:
            occ_arr = getattr(spatial_map, "occ_arr", None)
            free_arr = getattr(spatial_map, "free_arr", None)
            unc_arr = getattr(spatial_map, "unc_arr", None)
        else:
            occ_arr, free_arr, unc_arr = None, None, None

        has_valid_maps = (
            occ_arr is not None
            and free_arr is not None
            and unc_arr is not None
            and occ_arr.shape == (self.rows, self.cols)
        )

        if has_valid_maps:
            directly_observed = (unc_arr < 0.65) | (occ_arr > 0.25) | (free_arr > 0.35)
            self.cell_age[directly_observed] = 0
            self.obstacle_evidence[directly_observed] = occ_arr[directly_observed]
            self.free_evidence[directly_observed] = free_arr[directly_observed]
        else:
            directly_observed = np.zeros((self.rows, self.cols), dtype=bool)

        # 2. Age and decay unobserved cells
        unobserved = ~directly_observed
        self.cell_age[unobserved] += 1
        self.obstacle_evidence[unobserved] *= decay_factor
        self.free_evidence[unobserved] = 0.5 + (self.free_evidence[unobserved] - 0.5) * decay_factor

        # 3. Classify qualitative traversability states
        # Default: 0 = UNKNOWN
        new_states = np.zeros((self.rows, self.cols), dtype=np.int32)

        # Observed current obstacles
        obs_curr = directly_observed & (self.obstacle_evidence >= 0.35)
        new_states[obs_curr] = 3

        # Observed current traversable space
        trav_curr = directly_observed & (~obs_curr) & (self.free_evidence >= 0.45)
        new_states[trav_curr] = 1

        # Remembered unobserved cells
        never_observed = unobserved & (self.cell_age >= 900)
        new_states[never_observed] = 0

        stale_mask = unobserved & (self.cell_age < 900) & (self.cell_age >= stale_frames)
        new_states[stale_mask] = 5  # STALE

        remembered_mask = unobserved & (self.cell_age < 900) & (~stale_mask)
        rem_obs = remembered_mask & (self.obstacle_evidence >= 0.25)
        new_states[rem_obs] = 4  # OBSTACLE_REMEMBERED

        rem_trav = remembered_mask & (~rem_obs) & (self.free_evidence >= 0.45)
        new_states[rem_trav] = 2  # TRAVERSABLE_REMEMBERED

        self.traversability_state = new_states

    def get_statistics(self) -> Dict[str, float]:
        """Calculates area statistics for traversability and observation state."""
        total = float(self.rows * self.cols)
        if total <= 0:
            return {
                "observed_fraction": 0.0,
                "traversable_fraction": 0.0,
                "obstacle_fraction": 0.0,
                "unknown_fraction": 1.0,
                "stale_fraction": 0.0,
            }

        obs_count = float(np.sum(self.cell_age == 0))
        trav_count = float(np.sum((self.traversability_state == 1) | (self.traversability_state == 2)))
        obs_cell_count = float(np.sum((self.traversability_state == 3) | (self.traversability_state == 4)))
        stale_count = float(np.sum(self.traversability_state == 5))
        unknown_count = float(np.sum(self.traversability_state == 0))

        return {
            "observed_fraction": round(obs_count / total, 4),
            "traversable_fraction": round(trav_count / total, 4),
            "obstacle_fraction": round(obs_cell_count / total, 4),
            "unknown_fraction": round(unknown_count / total, 4),
            "stale_fraction": round(stale_count / total, 4),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Compact serialization for structured logging."""
        stats = self.get_statistics()
        stats["grid_shape"] = [self.rows, self.cols]
        return stats


# ---------------------------------------------------------------------------
# Structured Scene Memory State Container
# ---------------------------------------------------------------------------

class SceneMemoryState:
    """
    Comprehensive snapshot of the Persistent Scene Memory at a given frame.
    """

    def __init__(
        self,
        frame_id: int,
        timestamp: float,
        total_entity_count: int,
        visible_entity_count: int,
        tentative_entity_count: int,
        active_entity_count: int,
        occluded_entity_count: int,
        stale_entity_count: int,
        lifecycle_transitions: List[Dict[str, Any]],
        spatial_memory: Dict[str, Any],
        entities: List[Dict[str, Any]],
        has_association_conflicts: bool = False,
        memory_update_ms: float = 0.0,
    ) -> None:
        self.frame_id: int = int(frame_id)
        self.timestamp: float = float(timestamp)
        self.total_entity_count: int = int(total_entity_count)
        self.visible_entity_count: int = int(visible_entity_count)
        self.tentative_entity_count: int = int(tentative_entity_count)
        self.active_entity_count: int = int(active_entity_count)
        self.occluded_entity_count: int = int(occluded_entity_count)
        self.stale_entity_count: int = int(stale_entity_count)
        self.lifecycle_transitions: List[Dict[str, Any]] = list(lifecycle_transitions)
        self.spatial_memory: Dict[str, Any] = dict(spatial_memory)
        self.entities: List[Dict[str, Any]] = list(entities)
        self.has_association_conflicts: bool = bool(has_association_conflicts)
        self.memory_update_ms: float = float(memory_update_ms)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": int(self.frame_id),
            "timestamp": round(float(self.timestamp), 4),
            "entity_count": int(self.total_entity_count),
            "visible_entity_count": int(self.visible_entity_count),
            "tentative_count": int(self.tentative_entity_count),
            "active_count": int(self.active_entity_count),
            "occluded_count": int(self.occluded_entity_count),
            "stale_count": int(self.stale_entity_count),
            "lifecycle_transitions": self.lifecycle_transitions,
            "spatial_memory": self.spatial_memory,
            "entities": self.entities,
            "has_association_conflicts": bool(self.has_association_conflicts),
            "memory_update_ms": round(float(self.memory_update_ms), 3),
        }


# ---------------------------------------------------------------------------
# Scene Memory Manager
# ---------------------------------------------------------------------------

class SceneMemoryManager:
    """
    Coordinates Persistent Entity Memory, Spatial Scene Memory, and Lifecycle
    transitions across successive frames.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        mem_cfg = (cfg or {}).get("scene_memory", {})
        self.enabled: bool = bool(mem_cfg.get("enabled", True))

        # Lifecycle thresholds
        self.min_observations_to_active: int = int(mem_cfg.get("min_observations_to_active", 3))
        self.occluded_max_frames: int = int(mem_cfg.get("occluded_max_frames", 10))
        self.stale_after_frames: int = int(mem_cfg.get("stale_after_frames", 20))
        self.retention_max_frames: int = int(mem_cfg.get("retention_max_frames", 45))

        # Spatial decay and aging thresholds
        self.spatial_decay_factor: float = float(mem_cfg.get("spatial_decay_factor", 0.95))
        self.spatial_stale_frames: int = int(mem_cfg.get("spatial_stale_frames", 15))

        # Association tolerances
        self.max_bearing_match_diff_deg: float = float(mem_cfg.get("max_bearing_match_diff_deg", 18.0))
        self.max_depth_match_diff: float = float(mem_cfg.get("max_depth_match_diff", 0.30))
        self.max_history_len: int = int(mem_cfg.get("max_history_len", 10))
        self.max_remembered_entities: int = int(mem_cfg.get("max_remembered_entities", 50))

        # Memory stores
        self.entities: Dict[int, PersistentEntity] = {}
        self.spatial_memory: SpatialMemoryGrid = SpatialMemoryGrid()
        self.next_persistent_id: int = 1

        # Lookups for zero-cost ID association
        self.camera_track_to_persistent: Dict[Tuple[str, int], int] = {}
        self.global_entity_to_persistent: Dict[int, int] = {}

    def update(
        self,
        frame_state: Any,
        spatial_map: Optional[Any] = None,
        entity_states: Optional[Dict[int, Any]] = None,
    ) -> SceneMemoryState:
        """
        Updates Scene Memory from the current FrameState observations.
        Consumes structured perception outputs without running duplicate inference.
        """
        t0 = time.perf_counter()
        if not self.enabled or frame_state is None:
            return SceneMemoryState(
                frame_id=getattr(frame_state, "frame_id", 0) if frame_state else 0,
                timestamp=getattr(frame_state, "timestamp", 0.0) if frame_state else 0.0,
                total_entity_count=0,
                visible_entity_count=0,
                tentative_entity_count=0,
                active_entity_count=0,
                occluded_entity_count=0,
                stale_entity_count=0,
                lifecycle_transitions=[],
                spatial_memory=self.spatial_memory.to_dict(),
                entities=[],
            )

        frame_id = int(getattr(frame_state, "frame_id", 0))
        timestamp = float(getattr(frame_state, "timestamp", time.time()))
        objects = getattr(frame_state, "objects", []) or []

        lifecycle_transitions: List[Dict[str, Any]] = []
        observed_persistent_ids: Set[int] = set()
        has_association_conflicts = False

        # Build Stage B global entity mapping if available
        track_to_gid: Dict[Tuple[str, int], int] = {}
        if entity_states:
            for gid, m_ent in entity_states.items():
                for c_id, obs in getattr(m_ent, "observations", {}).items():
                    t_id = getattr(obs, "track_id", None)
                    if t_id is not None:
                        track_to_gid[(str(c_id), int(t_id))] = int(gid)
                        if (str(c_id), int(t_id)) in self.camera_track_to_persistent:
                            self.global_entity_to_persistent[int(gid)] = self.camera_track_to_persistent[(str(c_id), int(t_id))]

        # ---------------------------------------------------------------------
        # 1. Match current frame object observations to persistent entities
        # ---------------------------------------------------------------------
        for obj in objects:
            cam_id = str(getattr(obj, "camera_id", "PRIMARY_CAM"))
            trk_id = getattr(obj, "object_id", None)
            matched_pid: Optional[int] = None
            assoc_conf = 1.0
            assoc_conflict = False

            # Check direct camera-tracker mapping
            if trk_id is not None and (cam_id, trk_id) in self.camera_track_to_persistent:
                matched_pid = self.camera_track_to_persistent[(cam_id, trk_id)]

            # Check global entity mapping (Stage B)
            if matched_pid is None and trk_id is not None:
                gid = track_to_gid.get((cam_id, int(trk_id)))
                if gid is not None and gid in self.global_entity_to_persistent:
                    matched_pid = self.global_entity_to_persistent[gid]

            # If no direct tracker match, attempt geometric & semantic re-association
            if matched_pid is None:
                candidates: List[Tuple[int, float]] = []
                c_name = str(getattr(obj, "class_name", ""))
                bearing = float(getattr(obj, "relative_bearing_deg", 0.0))
                depth = float(getattr(obj, "relative_depth", 0.5))

                for pid, ent in self.entities.items():
                    if ent.class_name == c_name and pid not in observed_persistent_ids:
                        b_diff = abs(ent.relative_bearing_deg - bearing)
                        d_diff = abs(ent.relative_depth - depth)
                        if b_diff <= self.max_bearing_match_diff_deg and d_diff <= self.max_depth_match_diff:
                            cost = (b_diff / self.max_bearing_match_diff_deg) + (d_diff / self.max_depth_match_diff)
                            candidates.append((pid, cost))

                if candidates:
                    candidates.sort(key=lambda x: x[1])
                    best_pid, best_cost = candidates[0]
                    # Check for ambiguity: multiple close matches
                    if len(candidates) > 1 and (candidates[1][1] - best_cost) < 0.20:
                        assoc_conflict = True
                        assoc_conf = 0.50
                        has_association_conflicts = True
                    else:
                        assoc_conf = max(0.60, 1.0 - 0.3 * best_cost)
                    matched_pid = best_pid

            # Update or create persistent entity
            if matched_pid is not None and matched_pid in self.entities:
                entity = self.entities[matched_pid]
                entity.update_observation(
                    frame_id=frame_id,
                    timestamp=timestamp,
                    source_camera=cam_id,
                    confidence=float(getattr(obj, "confidence", 0.8)),
                    bbox=getattr(obj, "bbox", None),
                    center=getattr(obj, "center", None),
                    bottom_center=getattr(obj, "bottom_center", None),
                    relative_depth=float(getattr(obj, "relative_depth", 0.5)),
                    relative_distance=float(getattr(obj, "relative_distance", 0.5)),
                    relative_bearing_deg=float(getattr(obj, "relative_bearing_deg", 0.0)),
                    horizontal_sector=str(getattr(obj, "horizontal_sector", "CENTER")),
                    depth_category=str(getattr(obj, "depth_category", "MEDIUM")),
                    spatial_position_ground=getattr(obj, "spatial_position_ground", None),
                    tracker_id=trk_id,
                    velocity=getattr(obj, "velocity", None),
                    motion_state=getattr(obj, "motion_state", None),
                    navigation_relevance=getattr(obj, "navigation_relevance", None),
                    association_confidence=assoc_conf,
                    association_conflict=assoc_conflict,
                )
                observed_persistent_ids.add(matched_pid)
                if trk_id is not None:
                    self.camera_track_to_persistent[(cam_id, trk_id)] = matched_pid
                    gid = track_to_gid.get((cam_id, int(trk_id)))
                    if gid is not None:
                        self.global_entity_to_persistent[gid] = matched_pid
            elif len(self.entities) < self.max_remembered_entities:
                # Create a new TENTATIVE persistent entity
                new_pid = self.next_persistent_id
                self.next_persistent_id += 1
                new_ent = PersistentEntity(
                    persistent_id=new_pid,
                    class_id=int(getattr(obj, "class_id", 0)),
                    class_name=str(getattr(obj, "class_name", "object")),
                    frame_id=frame_id,
                    timestamp=timestamp,
                    tracker_id=trk_id,
                    source_camera=cam_id,
                    confidence=float(getattr(obj, "confidence", 0.8)),
                    bbox=getattr(obj, "bbox", None),
                    center=getattr(obj, "center", None),
                    bottom_center=getattr(obj, "bottom_center", None),
                    relative_depth=float(getattr(obj, "relative_depth", 0.5)),
                    relative_distance=float(getattr(obj, "relative_distance", 0.5)),
                    relative_bearing_deg=float(getattr(obj, "relative_bearing_deg", 0.0)),
                    horizontal_sector=str(getattr(obj, "horizontal_sector", "CENTER")),
                    depth_category=str(getattr(obj, "depth_category", "MEDIUM")),
                    spatial_position_ground=getattr(obj, "spatial_position_ground", None),
                    velocity=getattr(obj, "velocity", None),
                    motion_state=getattr(obj, "motion_state", "uncertain"),
                    navigation_relevance=float(getattr(obj, "navigation_relevance", 0.5)),
                    max_history_len=self.max_history_len,
                )
                self.entities[new_pid] = new_ent
                observed_persistent_ids.add(new_pid)
                if trk_id is not None:
                    self.camera_track_to_persistent[(cam_id, trk_id)] = new_pid
                    gid = track_to_gid.get((cam_id, int(trk_id)))
                    if gid is not None:
                        self.global_entity_to_persistent[gid] = new_pid

        # ---------------------------------------------------------------------
        # 2. Age unobserved persistent entities & execute Lifecycle Transitions
        # ---------------------------------------------------------------------
        entities_to_evict: List[int] = []

        for pid, entity in self.entities.items():
            prev_state = entity.lifecycle_state

            if pid not in observed_persistent_ids:
                # Conservative FOV departure check: bearing within camera limits [-50, +50] deg
                in_fov = (-50.0 <= entity.relative_bearing_deg <= 50.0)
                entity.mark_unobserved(frame_id, timestamp, in_camera_fov=in_fov)

            # State Machine Transitions
            if entity.lifecycle_state == EntityLifecycleState.TENTATIVE:
                if pid in observed_persistent_ids:
                    if entity.observation_count >= self.min_observations_to_active:
                        entity.lifecycle_state = EntityLifecycleState.ACTIVE
                elif entity.frames_unobserved >= 3:
                    # Dropped tentative observation before confirmation
                    entity.lifecycle_state = EntityLifecycleState.FORGOTTEN

            elif entity.lifecycle_state == EntityLifecycleState.ACTIVE:
                if entity.frames_unobserved > self.stale_after_frames:
                    entity.lifecycle_state = EntityLifecycleState.STALE
                    entity.is_stale = True
                elif entity.frames_unobserved >= 1:
                    entity.lifecycle_state = EntityLifecycleState.OCCLUDED

            elif entity.lifecycle_state == EntityLifecycleState.OCCLUDED:
                if pid in observed_persistent_ids:
                    entity.lifecycle_state = EntityLifecycleState.ACTIVE
                elif entity.frames_unobserved > self.stale_after_frames:
                    entity.lifecycle_state = EntityLifecycleState.STALE
                    entity.is_stale = True

            elif entity.lifecycle_state == EntityLifecycleState.STALE:
                if pid in observed_persistent_ids:
                    entity.lifecycle_state = EntityLifecycleState.ACTIVE
                    entity.is_stale = False
                elif entity.frames_unobserved > self.retention_max_frames:
                    entity.lifecycle_state = EntityLifecycleState.FORGOTTEN

            # Eviction check
            if entity.lifecycle_state == EntityLifecycleState.FORGOTTEN:
                entities_to_evict.append(pid)

            # Record state transitions
            if entity.lifecycle_state != prev_state:
                lifecycle_transitions.append({
                    "persistent_id": int(pid),
                    "class_name": str(entity.class_name),
                    "from_state": prev_state.value,
                    "to_state": entity.lifecycle_state.value,
                    "frame_id": int(frame_id),
                })

        # Evict forgotten entities from memory store & tracker lookups
        for pid in entities_to_evict:
            del self.entities[pid]
            # Prune lookups
            to_remove_tracks = [k for k, v in self.camera_track_to_persistent.items() if v == pid]
            for k in to_remove_tracks:
                del self.camera_track_to_persistent[k]
            to_remove_globals = [k for k, v in self.global_entity_to_persistent.items() if v == pid]
            for k in to_remove_globals:
                del self.global_entity_to_persistent[k]

        # ---------------------------------------------------------------------
        # 3. Spatial Scene Memory Grid Update
        # ---------------------------------------------------------------------
        self.spatial_memory.update(
            spatial_map=spatial_map,
            frame_id=frame_id,
            timestamp=timestamp,
            decay_factor=self.spatial_decay_factor,
            stale_frames=self.spatial_stale_frames,
        )

        # ---------------------------------------------------------------------
        # 4. Construct Final SceneMemoryState
        # ---------------------------------------------------------------------
        visible_cnt = sum(1 for e in self.entities.values() if e.frames_unobserved == 0)
        tentative_cnt = sum(1 for e in self.entities.values() if e.lifecycle_state == EntityLifecycleState.TENTATIVE)
        active_cnt = sum(1 for e in self.entities.values() if e.lifecycle_state == EntityLifecycleState.ACTIVE)
        occluded_cnt = sum(1 for e in self.entities.values() if e.lifecycle_state == EntityLifecycleState.OCCLUDED)
        stale_cnt = sum(1 for e in self.entities.values() if e.lifecycle_state == EntityLifecycleState.STALE)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return SceneMemoryState(
            frame_id=frame_id,
            timestamp=timestamp,
            total_entity_count=len(self.entities),
            visible_entity_count=visible_cnt,
            tentative_entity_count=tentative_cnt,
            active_entity_count=active_cnt,
            occluded_entity_count=occluded_cnt,
            stale_entity_count=stale_cnt,
            lifecycle_transitions=lifecycle_transitions,
            spatial_memory=self.spatial_memory.to_dict(),
            entities=[e.to_dict() for e in self.entities.values()],
            has_association_conflicts=has_association_conflicts,
            memory_update_ms=elapsed_ms,
        )
