"""
ORCA EYE — Goal Grounding, Goal-Conditioned Navigation, and Adaptive Replanning
================================================================================
Phase 3 Implementation:
  - Structured Navigation-Goal Representation (Semantic, Directional, Spatial)
  - Deterministic Goal Grounding using Persistent Scene Memory
  - Ambiguity & Staleness Resolution
  - Goal-Conditioned Candidate-Path Evaluation (Hazard- & Uncertainty-Aware)
  - Continuous Route Reassessment & Adaptive Replanning (with Hysteresis)
  - Explicit Goal Completion Criteria
  - Structured State Export & Serialization for FrameState and Logging
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Goal Enums & Status Definitions
# ---------------------------------------------------------------------------

class GoalType(str, Enum):
    """Supported navigation goal types."""
    SEMANTIC_TARGET = "semantic_target"   # Target is a remembered object category (e.g. door, chair, person)
    DIRECTIONAL = "directional"           # Target is a preferred heading or bearing (e.g. LEFT, 25.0 deg)
    SPATIAL_TARGET = "spatial_target"     # Target is an egocentric 2D ground coordinate [x, y] in meters
    NONE = "none"                         # No goal active (baseline perception-driven navigation)


class GoalStatus(str, Enum):
    """Lifecycle status of the active navigation goal."""
    NO_GOAL = "no_goal"                   # No goal provided
    UNRESOLVED = "unresolved"             # Goal not yet grounded in scene memory (missing or ambiguous)
    RESOLVED = "resolved"                 # Goal uniquely grounded to scene entity or valid heading
    APPROACHING = "approaching"           # Active route selected and advancing toward target
    REACHED = "reached"                   # Goal satisfied according to explicit completion criteria
    INFEASIBLE = "infeasible"             # Grounded but unreachable (all corridors blocked / hazardous)
    LOST = "lost"                         # Previously grounded entity was forgotten / lost beyond retention
    UNSUPPORTED = "unsupported"           # Goal type or constraints cannot be verified with available sensors


class FeasibilityStatus(str, Enum):
    """Feasibility of routes toward the active goal."""
    ROUTE_AVAILABLE = "route_available"           # Safe, admissible route exists toward goal
    ROUTE_BLOCKED = "route_blocked"               # Candidate toward goal is physically blocked; alternative chosen
    NO_TRAVERSABLE_ROUTE = "no_traversable_route" # No admissible corridor exists; safe stop required
    UNKNOWN_REACHABILITY = "unknown_reachability" # Target ungrounded or in unobserved space


class ReplanReason(str, Enum):
    """Explicit reasons for triggering an adaptive replanning event."""
    NO_REPLAN = "NO_REPLAN"                       # Current route remains optimal and safe
    INITIAL_SELECTION = "INITIAL_SELECTION"       # First route chosen upon goal activation
    ROUTE_BLOCKED = "ROUTE_BLOCKED"               # Previously chosen candidate became blocked / low clearance
    HAZARD_AVOIDANCE = "HAZARD_AVOIDANCE"         # Detected dynamic conflict or frontal hazard
    TARGET_APPEARED = "TARGET_APPEARED"           # Previously missing target newly observed and grounded
    TARGET_STALE = "TARGET_STALE"                 # Grounded target became stale or departed FOV
    GOAL_COMPLETED = "GOAL_COMPLETED"             # Reached goal proximity threshold
    SIGNIFICANT_IMPROVEMENT = "SIGNIFICANT_IMPROVEMENT" # Better admissible candidate beat margin threshold
    FALLBACK_TO_BASELINE = "FALLBACK_TO_BASELINE" # Goal unresolved or cancelled; fallback to safest path


# ---------------------------------------------------------------------------
# Structured Navigation Goal Specification
# ---------------------------------------------------------------------------

@dataclass
class NavigationGoal:
    """
    Structured navigation goal specification and state container.
    """
    goal_id: str = "goal_default"
    goal_type: GoalType = GoalType.NONE
    target_category: Optional[str] = None          # e.g. "door", "chair", "person"
    target_direction: Optional[str] = None         # "LEFT" | "SLIGHT_LEFT" | "STRAIGHT" | "SLIGHT_RIGHT" | "RIGHT"
    target_bearing_deg: Optional[float] = None     # explicit target azimuth in degrees [-180, 180]
    target_spatial_coords: Optional[List[float]] = None # egocentric [x_m, y_m] ground plane coordinates
    target_entity_id: Optional[int] = None         # Persistent entity ID if grounded
    status: GoalStatus = GoalStatus.NO_GOAL
    feasibility_status: FeasibilityStatus = FeasibilityStatus.UNKNOWN_REACHABILITY
    reason: str = "No goal specified"
    constraints: Dict[str, Any] = field(default_factory=lambda: {
        "prefer_traversable_route": True,
        "avoid_known_hazards": True,
        "w_goal": 0.35,
        "replan_hysteresis": 0.08,
    })
    created_frame: int = 0
    created_timestamp: float = field(default_factory=time.time)
    last_resolved_frame: int = 0
    last_resolved_timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "goal_id": str(self.goal_id),
            "goal_type": self.goal_type.value,
            "target_category": self.target_category,
            "target_direction": self.target_direction,
            "target_bearing_deg": round(float(self.target_bearing_deg), 2) if self.target_bearing_deg is not None else None,
            "target_spatial_coords": [round(float(c), 2) for c in self.target_spatial_coords] if self.target_spatial_coords else None,
            "target_entity_id": self.target_entity_id,
            "status": self.status.value,
            "feasibility_status": self.feasibility_status.value,
            "reason": str(self.reason),
            "constraints": self.constraints,
            "created_frame": int(self.created_frame),
            "created_timestamp": round(float(self.created_timestamp), 4),
            "last_resolved_frame": int(self.last_resolved_frame),
            "last_resolved_timestamp": round(float(self.last_resolved_timestamp), 4),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> NavigationGoal:
        """Construct NavigationGoal from a dictionary (e.g. from JSON file or CLI)."""
        g_type = GoalType(data.get("goal_type", "none"))
        return cls(
            goal_id=str(data.get("goal_id", "goal_cli")),
            goal_type=g_type,
            target_category=data.get("target_category"),
            target_direction=data.get("target_direction"),
            target_bearing_deg=data.get("target_bearing_deg"),
            target_spatial_coords=data.get("target_spatial_coords"),
            target_entity_id=data.get("target_entity_id"),
            status=GoalStatus(data.get("status", "unresolved" if g_type != GoalType.NONE else "no_goal")),
            feasibility_status=FeasibilityStatus(data.get("feasibility_status", "unknown_reachability")),
            reason=str(data.get("reason", "Initialized from dict")),
            constraints=data.get("constraints", {
                "prefer_traversable_route": True,
                "avoid_known_hazards": True,
                "w_goal": 0.35,
                "replan_hysteresis": 0.08,
            }),
            created_frame=int(data.get("created_frame", 0)),
            created_timestamp=float(data.get("created_timestamp", time.time())),
        )


# ---------------------------------------------------------------------------
# Deterministic Goal Grounder
# ---------------------------------------------------------------------------

class GoalGrounder:
    """
    Connects a NavigationGoal to the Persistent Scene Memory.
    Resolves semantic targets, validates directions, flags ambiguity,
    and updates resolution state without fabricating metric coordinates.
    """

    # Normalized direction angle mappings (degrees, negative=left)
    DIRECTION_BEARINGS: Dict[str, float] = {
        "LEFT": -30.0,
        "SLIGHT_LEFT": -15.0,
        "STRAIGHT": 0.0,
        "SLIGHT_RIGHT": 15.0,
        "RIGHT": 30.0,
    }

    # Semantic category aliases mapping goal target names to detection classes
    CATEGORY_ALIASES: Dict[str, Set[str]] = {
        "person": {"person", "man", "woman", "human", "pedestrian"},
        "man": {"man", "person"},
        "woman": {"woman", "person"},
        "door": {"door", "door handle", "doorway"},
        "window": {"window", "window blind"},
        "chair": {"chair", "armchair", "bench", "seat"},
        "table": {"table", "dining table", "desk"},
        "bin": {"waste container", "trash can", "garbage bin", "waste bin", "bin"},
        "waste container": {"waste container", "trash can", "garbage bin", "waste bin", "bin"},
    }

    @classmethod
    def is_category_match(cls, entity_class: str, target_category: str) -> bool:
        """Determines if detected entity class satisfies semantic target category."""
        c_ent = str(entity_class or "").lower().strip()
        c_tgt = str(target_category or "").lower().strip()
        if not c_ent or not c_tgt:
            return False
        if c_ent == c_tgt:
            return True
        aliases = cls.CATEGORY_ALIASES.get(c_tgt, {c_tgt})
        if c_ent in aliases:
            return True
        if c_tgt in c_ent or c_ent in c_tgt:
            return True
        return False

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        min_observations_to_ground: Optional[int] = None,
        ambiguity_bearing_margin_deg: Optional[float] = None,
    ) -> None:
        goal_cfg = (cfg or {}).get("goal_navigation", {})
        self.min_observations_to_ground: int = int(
            min_observations_to_ground
            if min_observations_to_ground is not None
            else goal_cfg.get("min_observations_to_ground", 1)
        )
        self.ambiguity_bearing_margin_deg: float = float(
            ambiguity_bearing_margin_deg
            if ambiguity_bearing_margin_deg is not None
            else goal_cfg.get("ambiguity_bearing_margin_deg", 12.0)
        )

    def ground(
        self,
        goal: NavigationGoal,
        scene_memory: Optional[Any] = None,
        frame_id: int = 0,
        timestamp: float = 0.0,
    ) -> Tuple[NavigationGoal, List[int]]:
        """
        Reassess and ground the goal against the current scene memory.

        Returns
        -------
        Tuple[NavigationGoal, List[int]]
            Updated goal and list of ambiguous entity candidate IDs (if any).
        """
        if goal.goal_type == GoalType.NONE:
            goal.status = GoalStatus.NO_GOAL
            goal.reason = "No goal active"
            return goal, []

        if goal.status == GoalStatus.REACHED:
            return goal, []

        ambiguous_candidates: List[int] = []

        # ------------------------------------------------------------------
        # 1. Directional Goal Grounding
        # ------------------------------------------------------------------
        if goal.goal_type == GoalType.DIRECTIONAL:
            target_dir = str(goal.target_direction or "").upper().strip()
            if target_dir in self.DIRECTION_BEARINGS:
                goal.target_bearing_deg = self.DIRECTION_BEARINGS[target_dir]
                goal.status = GoalStatus.RESOLVED
                goal.reason = f"Directional target '{target_dir}' resolved to {goal.target_bearing_deg:+.1f} deg"
                goal.last_resolved_frame = frame_id
                goal.last_resolved_timestamp = timestamp
            elif goal.target_bearing_deg is not None:
                b_val = float(goal.target_bearing_deg)
                if -180.0 <= b_val <= 180.0:
                    goal.status = GoalStatus.RESOLVED
                    goal.reason = f"Explicit bearing {b_val:+.1f} deg resolved"
                    goal.last_resolved_frame = frame_id
                    goal.last_resolved_timestamp = timestamp
                else:
                    goal.status = GoalStatus.UNSUPPORTED
                    goal.reason = f"Target bearing {b_val} out of valid range [-180, 180]"
            else:
                goal.status = GoalStatus.UNRESOLVED
                goal.reason = f"Invalid or missing direction '{goal.target_direction}'"
            return goal, ambiguous_candidates

        # ------------------------------------------------------------------
        # 2. Spatial Target Grounding (Strict Sensor Grounding Validation)
        # ------------------------------------------------------------------
        if goal.goal_type == GoalType.SPATIAL_TARGET:
            if not goal.target_spatial_coords or len(goal.target_spatial_coords) != 2:
                goal.status = GoalStatus.UNRESOLVED
                goal.reason = "Spatial target requires 2D coordinates [x, y]"
                return goal, ambiguous_candidates

            # Rejection of unsupported metric coordinates (relative depth without SLAM odometry)
            if not goal.constraints.get("allow_uncalibrated_spatial", False):
                goal.status = GoalStatus.UNSUPPORTED
                goal.reason = "METRIC_COORDINATES_UNSUPPORTED: System uses relative depth without metric odometry or global SLAM"
                return goal, ambiguous_candidates

            x_m, y_m = float(goal.target_spatial_coords[0]), float(goal.target_spatial_coords[1])
            if y_m <= 0.0:
                goal.status = GoalStatus.UNSUPPORTED
                goal.reason = f"Spatial target behind camera (y={y_m:.2f}m <= 0) not supported in local FOV"
                return goal, ambiguous_candidates

            # Derive target bearing in camera frame
            calc_bearing = math.degrees(math.atan2(x_m, y_m))
            goal.target_bearing_deg = calc_bearing
            goal.status = GoalStatus.RESOLVED
            goal.reason = f"Egocentric spatial target [{x_m:.2f}m, {y_m:.2f}m] bearing {calc_bearing:+.1f} deg"
            goal.last_resolved_frame = frame_id
            goal.last_resolved_timestamp = timestamp
            return goal, ambiguous_candidates

        # ------------------------------------------------------------------
        # 3. Semantic Target Grounding
        # ------------------------------------------------------------------
        if goal.goal_type == GoalType.SEMANTIC_TARGET:
            target_cat = str(goal.target_category or "").lower().strip()
            if not target_cat:
                goal.status = GoalStatus.UNRESOLVED
                goal.reason = "Semantic target category not specified"
                return goal, ambiguous_candidates

            # Extract entities from scene memory
            entities_dict = getattr(scene_memory, "entities", {}) if scene_memory else {}
            if isinstance(entities_dict, list):
                entity_records = entities_dict
            elif isinstance(entities_dict, dict):
                entity_records = list(entities_dict.values())
            else:
                entity_records = []

            # Filter compatible candidates matching target category
            compatible: List[Any] = []
            for ent in entity_records:
                c_name = str(ent.get("class_name", "") if isinstance(ent, dict) else getattr(ent, "class_name", "")).lower()
                l_state = ent.get("lifecycle_state", ent.get("observation_state", "")) if isinstance(ent, dict) else getattr(ent, "lifecycle_state", getattr(ent, "observation_state", ""))
                if hasattr(l_state, "value"):
                    l_state = l_state.value

                # Must match category and not be forgotten
                is_match = self.is_category_match(c_name, target_cat)
                if is_match and str(l_state) != "FORGOTTEN":
                    obs_cnt = int(ent.get("observation_count", ent.get("total_observations", 1)) if isinstance(ent, dict) else getattr(ent, "observation_count", getattr(ent, "total_observations", 1)))
                    if obs_cnt < self.min_observations_to_ground and str(l_state) == "TENTATIVE":
                        continue
                    pid = ent.get("persistent_id", ent.get("entity_id", None)) if isinstance(ent, dict) else getattr(ent, "persistent_id", getattr(ent, "entity_id", None))
                    if goal.target_entity_id is not None and pid != goal.target_entity_id:
                        continue
                    compatible.append(ent)

            if not compatible:
                # If previously resolved, check if target is temporarily unobserved or lost
                if goal.target_entity_id is not None and goal.status in (GoalStatus.RESOLVED, GoalStatus.APPROACHING):
                    goal.status = GoalStatus.UNRESOLVED
                    goal.reason = f"TARGET_NOT_OBSERVED: Target {target_cat} (ID {goal.target_entity_id}) no longer visible in scene memory"
                else:
                    goal.status = GoalStatus.UNRESOLVED
                    goal.reason = f"TARGET_NOT_OBSERVED: No active or remembered entities match category '{target_cat}'"
                return goal, ambiguous_candidates

            # If an explicit entity was already selected and remains present
            if goal.target_entity_id is not None:
                matched_ent = next(
                    (e for e in compatible if (e.get("persistent_id", e.get("entity_id")) if isinstance(e, dict) else getattr(e, "persistent_id", getattr(e, "entity_id", None))) == goal.target_entity_id),
                    None
                )
                if matched_ent is not None:
                    return self._apply_grounding(goal, matched_ent, frame_id, timestamp), ambiguous_candidates

            # Single compatible candidate -> Clean resolution
            if len(compatible) == 1:
                return self._apply_grounding(goal, compatible[0], frame_id, timestamp), ambiguous_candidates

            # Multiple compatible candidates -> Check for ambiguity
            # Rank candidates by: observation count * temporal persistence score
            def score_candidate(e: Any) -> float:
                cnt = float(e.get("observation_count", e.get("total_observations", 1)) if isinstance(e, dict) else getattr(e, "observation_count", getattr(e, "total_observations", 1)))
                persist = float(e.get("temporal_persistence_score", 0.5) if isinstance(e, dict) else getattr(e, "temporal_persistence_score", 0.5))
                conf = float(e.get("confidence", 0.5) if isinstance(e, dict) else getattr(e, "confidence", 0.5))
                return cnt * persist * conf

            compatible.sort(key=score_candidate, reverse=True)
            top_ent = compatible[0]
            second_ent = compatible[1]

            top_id = top_ent.get("persistent_id", top_ent.get("entity_id")) if isinstance(top_ent, dict) else getattr(top_ent, "persistent_id", getattr(top_ent, "entity_id", None))
            sec_id = second_ent.get("persistent_id", second_ent.get("entity_id")) if isinstance(second_ent, dict) else getattr(second_ent, "persistent_id", getattr(second_ent, "entity_id", None))
            ambiguous_candidates = [top_id, sec_id]

            top_score = score_candidate(top_ent)
            sec_score = score_candidate(second_ent)

            # Check angular separation between candidates with angle wraparound
            top_b = float(top_ent.get("relative_bearing_deg", 0.0) if isinstance(top_ent, dict) else getattr(top_ent, "relative_bearing_deg", 0.0))
            sec_b = float(second_ent.get("relative_bearing_deg", 0.0) if isinstance(second_ent, dict) else getattr(second_ent, "relative_bearing_deg", 0.0))
            b_diff = abs((top_b - sec_b + 180.0) % 360.0 - 180.0)

            # If directions differ significantly without an overwhelming winner, flag ambiguity conservatively!
            if (top_score - sec_score) < (0.50 * top_score) and b_diff > self.ambiguity_bearing_margin_deg:
                goal.status = GoalStatus.UNRESOLVED
                goal.reason = (
                    f"AMBIGUOUS_TARGET: Multiple '{target_cat}' candidates found (IDs {top_id} at {top_b:+.1f}d, "
                    f"{sec_id} at {sec_b:+.1f}d) without disambiguating criteria"
                )
                return goal, ambiguous_candidates

            # Distinct winner established by consistent observation history
            return self._apply_grounding(goal, top_ent, frame_id, timestamp), ambiguous_candidates

        return goal, ambiguous_candidates

    def _apply_grounding(
        self,
        goal: NavigationGoal,
        ent: Any,
        frame_id: int,
        timestamp: float,
    ) -> NavigationGoal:
        """Applies grounded entity attributes to the NavigationGoal."""
        pid = ent.get("persistent_id", ent.get("entity_id", 1)) if isinstance(ent, dict) else getattr(ent, "persistent_id", getattr(ent, "entity_id", 1))
        b_deg = float(ent.get("relative_bearing_deg", 0.0) if isinstance(ent, dict) else getattr(ent, "relative_bearing_deg", 0.0))
        depth = float(ent.get("relative_depth", ent.get("relative_distance", 0.5)) if isinstance(ent, dict) else getattr(ent, "relative_depth", getattr(ent, "relative_distance", 0.5)))
        l_state = ent.get("lifecycle_state", ent.get("observation_state", "ACTIVE")) if isinstance(ent, dict) else getattr(ent, "lifecycle_state", getattr(ent, "observation_state", "ACTIVE"))
        if hasattr(l_state, "value"):
            l_state = l_state.value
        obs_state = ent.get("observation_state", "VISIBLE") if isinstance(ent, dict) else getattr(ent, "observation_state", "VISIBLE")
        if hasattr(obs_state, "value"):
            obs_state = obs_state.value
        is_stale = bool(ent.get("is_stale", False) if isinstance(ent, dict) else getattr(ent, "is_stale", False))

        goal.target_entity_id = int(pid)
        goal.target_bearing_deg = b_deg
        if goal.status != GoalStatus.REACHED:
            goal.status = GoalStatus.RESOLVED
        goal.last_resolved_frame = frame_id
        goal.last_resolved_timestamp = timestamp

        state_tag = f"[{l_state}]"
        if str(obs_state) == "OCCLUDED" or str(l_state) == "OCCLUDED":
            state_tag = "[OCCLUDED]"
        elif is_stale:
            state_tag = "[STALE_EVIDENCE]"

        if goal.status != GoalStatus.REACHED:
            goal.reason = (
                f"Grounded to {goal.target_category} (ID {pid}) {state_tag} at bearing {b_deg:+.1f} deg, "
                f"relative depth {depth:.2f}"
            )
        return goal


# ---------------------------------------------------------------------------
# Goal-Conditioned Candidate-Path Evaluator
# ---------------------------------------------------------------------------

class GoalConditionedPlanner:
    """
    Evaluates candidate walking trajectories in relation to the active goal.
    Combines baseline traversability/hazard scores with goal progress without
    violating physical safety or admissibility constraints.
    """

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        w_goal: Optional[float] = None,
        min_go_score: Optional[float] = None,
        min_clearance: Optional[float] = None,
    ) -> None:
        goal_cfg = (cfg or {}).get("goal_navigation", {})
        self.w_goal: float = float(w_goal if w_goal is not None else goal_cfg.get("w_goal", 0.35))
        self.min_go_score: float = float(min_go_score if min_go_score is not None else (cfg or {}).get("decision", {}).get("min_go_score", 0.35))
        self.min_clearance: float = float(min_clearance if min_clearance is not None else (cfg or {}).get("decision", {}).get("min_clearance", 0.15))

    def select_best(self, candidates: List[Any]) -> Optional[Any]:
        """Returns the highest scoring admissible candidate, or None if none admissible."""
        admissible = [
            c for c in candidates
            if not getattr(c, "is_stop", False)
            and getattr(c, "is_admissible", True)
            and getattr(c, "clearance", 1.0) >= self.min_clearance
            and getattr(c, "score", 1.0) >= self.min_go_score
        ]
        if not admissible:
            return None
        return max(admissible, key=lambda c: getattr(c, "total_score", getattr(c, "score", 0.0)))

    def evaluate_candidates(
        self,
        candidates: List[Any],
        goal: NavigationGoal,
        corridor_support: Optional[Dict[str, Any]] = None,
        wall_proximity: Optional[Dict[str, Any]] = None,
    ) -> List[Any]:
        """
        Calculates goal progress and total goal-conditioned score for each candidate path.

        Parameters
        ----------
        candidates       : List[PathCandidate]
        goal             : NavigationGoal
        corridor_support : Optional corridor perceptual support records
        wall_proximity   : Optional frontal/lateral wall proximity indicators

        Returns
        -------
        List[PathCandidate] with updated total_score, goal_progress, and is_admissible fields.
        """
        if not candidates:
            return []

        # If no goal or goal unresolved, retain baseline scores
        if goal.status not in (GoalStatus.RESOLVED, GoalStatus.APPROACHING):
            for c in candidates:
                c.goal_progress = 0.0
                c.total_score = float(getattr(c, "score", 0.0))
            return candidates

        target_bearing = float(goal.target_bearing_deg if goal.target_bearing_deg is not None else 0.0)

        for c in candidates:
            if getattr(c, "is_stop", False):
                # STOP has zero goal progress
                c.goal_progress = 0.0
                c.total_score = float(getattr(c, "score", 0.10))
                continue

            cand_angle = float(getattr(c, "angle_deg", GoalGrounder.DIRECTION_BEARINGS.get(getattr(c, "direction", "STRAIGHT"), 0.0)))
            # Angular difference with wraparound in [-180, 180] -> [0, 180] degrees
            delta_deg = abs((cand_angle - target_bearing + 180.0) % 360.0 - 180.0)
            # Mandatory angle conversion: degrees to radians before calling math.cos()
            delta_rad = math.radians(delta_deg)

            # Documented score: S_goal = max(0, cos(|theta_candidate - theta_goal|))
            alignment_score = max(0.0, math.cos(delta_rad))
            goal_progress = round(alignment_score, 4)
            c.goal_progress = goal_progress

            # Baseline score from PathScorer (incorporating clearance, free space, 3D depth, risk)
            base_score = float(getattr(c, "score", 0.0))

            # Weighted objective: J(pi | g, M) = (1 - w_g) * S_base + w_g * S_goal
            # Preserves base score scale [-0.1, 1.0]
            total_score = (1.0 - self.w_goal) * base_score + self.w_goal * goal_progress
            c.total_score = round(max(-0.1, min(1.0, total_score)), 4)

        return candidates


# ---------------------------------------------------------------------------
# Adaptive Replanner & Route Monitor
# ---------------------------------------------------------------------------

class AdaptiveReplanner:
    """
    Monitors route feasibility across successive frames, detects invalidations,
    applies replanning hysteresis margins, and assesses goal completion.
    """

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        replan_hysteresis: Optional[float] = None,
        arrival_distance_m: Optional[float] = None,
        arrival_depth_threshold: Optional[float] = None,
        min_go_score: Optional[float] = None,
        min_clearance: Optional[float] = None,
        arrival_bearing_margin_deg: Optional[float] = None,
        arrival_bbox_ratio: Optional[float] = None,
        min_arrival_confirmations: Optional[int] = None,
    ) -> None:
        goal_cfg = (cfg or {}).get("goal_navigation", {})
        self.replan_hysteresis: float = float(
            replan_hysteresis if replan_hysteresis is not None else goal_cfg.get("replan_hysteresis", 0.08)
        )
        self.arrival_distance_m: float = float(
            arrival_distance_m if arrival_distance_m is not None else goal_cfg.get("arrival_distance_m", 1.2)
        )
        self.arrival_depth_threshold: float = float(
            arrival_depth_threshold if arrival_depth_threshold is not None else goal_cfg.get("arrival_depth_threshold", 0.45)
        )
        self.arrival_bearing_margin_deg: float = float(
            arrival_bearing_margin_deg if arrival_bearing_margin_deg is not None else goal_cfg.get("arrival_bearing_margin_deg", 25.0)
        )
        self.arrival_bbox_ratio: float = float(
            arrival_bbox_ratio if arrival_bbox_ratio is not None else goal_cfg.get("arrival_bbox_ratio", 0.20)
        )
        self.min_arrival_confirmations: int = int(
            min_arrival_confirmations if min_arrival_confirmations is not None else goal_cfg.get("min_arrival_confirmations", 1)
        )
        self.min_go_score: float = float(
            min_go_score if min_go_score is not None else (cfg or {}).get("decision", {}).get("min_go_score", 0.35)
        )
        self.min_clearance: float = float(
            min_clearance if min_clearance is not None else (cfg or {}).get("decision", {}).get("min_clearance", 0.15)
        )

        # Replan tracking state
        self.current_route_direction: Optional[str] = None
        self.current_candidate: Optional[Any] = None
        self.replan_count: int = 0
        self.last_replan_frame: int = 0
        self.frames_on_current_route: int = 0

        # Goal arrival and evidence confirmation tracking
        self.arrival_confirmation_count: int = 0
        self.last_arrival_entity_id: Optional[int] = None
        self.directional_turn_confirmed: bool = False
        self.directional_turn_confirmation_count: int = 0
        self.last_completion_diagnostics: Dict[str, Any] = {}

    def check_completion(
        self,
        goal: NavigationGoal,
        entity: Optional[Any] = None,
        scene_memory: Optional[Any] = None,
    ) -> bool:
        """Evaluates explicit goal completion criteria for the active goal."""
        is_completed, comp_reason = self._check_goal_completion(goal, scene_memory, entity=entity)
        if is_completed:
            goal.status = GoalStatus.REACHED
            goal.reason = comp_reason
            return True
        else:
            goal.reason = comp_reason
        return False

    def should_replan(
        self,
        new_candidate: Any,
        goal: NavigationGoal,
        frame_id: int = 0,
        all_candidates: Optional[List[Any]] = None,
    ) -> Tuple[bool, ReplanReason]:
        """Determines whether the system should replan to new_candidate given current route status."""
        if self.current_route_direction is None:
            return True, ReplanReason.INITIAL_SELECTION

        new_dir = getattr(new_candidate, "direction", "STOP")

        if all_candidates is not None:
            curr_in_all = next((c for c in all_candidates if getattr(c, "direction", "") == self.current_route_direction), None)
            if curr_in_all is not None:
                is_curr_blocked = (
                    not getattr(curr_in_all, "is_admissible", True)
                    or getattr(curr_in_all, "clearance", 1.0) < self.min_clearance
                    or getattr(curr_in_all, "score", 1.0) < self.min_go_score
                )
                if is_curr_blocked and new_dir != self.current_route_direction:
                    return True, ReplanReason.ROUTE_BLOCKED

        if self.current_candidate is not None:
            curr_score = float(getattr(self.current_candidate, "total_score", getattr(self.current_candidate, "score", 0.0)))
            new_score = float(getattr(new_candidate, "total_score", getattr(new_candidate, "score", 0.0)))
            improvement = new_score - curr_score
            if improvement > self.replan_hysteresis and new_dir != self.current_route_direction:
                return True, ReplanReason.SIGNIFICANT_IMPROVEMENT

        return False, ReplanReason.NO_REPLAN

    def confirm_route(self, candidate: Any, reason: ReplanReason, frame_id: int = 0) -> None:
        """Confirms route selection, updating tracking state and replan counts."""
        new_dir = getattr(candidate, "direction", "STOP")
        if reason != ReplanReason.NO_REPLAN:
            self.current_route_direction = new_dir
            self.current_candidate = candidate
            self.replan_count += 1
            self.last_replan_frame = frame_id
            self.frames_on_current_route = 1
        else:
            self.current_candidate = candidate
            self.frames_on_current_route += 1

    def assess_and_select(
        self,
        scored_candidates: List[Any],
        baseline_decision: Any,
        goal: NavigationGoal,
        scene_memory: Optional[Any],
        frame_id: int,
        timestamp: float,
        corridor_support: Optional[Dict[str, Any]] = None,
        wall_proximity: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, bool, ReplanReason, str]:
        """
        Reassesses current route and selects the optimal goal-conditioned candidate.

        Returns
        -------
        Tuple[selected_candidate, replanned_bool, ReplanReason, explanation_str]
        """
        if not scored_candidates:
            return None, False, ReplanReason.NO_REPLAN, "No candidates available"

        # Separate stop and directional candidates
        stop_cand = next((c for c in scored_candidates if getattr(c, "is_stop", False)), None)
        directional = [c for c in scored_candidates if not getattr(c, "is_stop", False)]

        # ------------------------------------------------------------------
        # 1. Goal Completion Check
        # ------------------------------------------------------------------
        if goal.status in (GoalStatus.RESOLVED, GoalStatus.APPROACHING):
            is_completed, comp_reason = self._check_goal_completion(goal, scene_memory)
            if is_completed:
                goal.status = GoalStatus.REACHED
                goal.reason = comp_reason
                self.current_route_direction = "STOP"
                return (
                    stop_cand,
                    True,
                    ReplanReason.GOAL_COMPLETED,
                    f"[GOAL_COMPLETED] {comp_reason}",
                )
        elif goal.status == GoalStatus.REACHED:
            self.current_route_direction = "STOP"
            return (
                stop_cand,
                False,
                ReplanReason.NO_REPLAN,
                f"[GOAL_COMPLETED] {goal.reason}",
            )

        # ------------------------------------------------------------------
        # 2. Safety Admissibility Filtering (MANDATORY INVARIANCE)
        # ------------------------------------------------------------------
        # A candidate is admissible ONLY if it satisfies physical clearance & risk rules
        admissible_cands: List[Any] = []
        blocked_cands: List[Any] = []

        is_frontal_coll = bool(wall_proximity and wall_proximity.get("is_frontal_collision", False))

        for c in directional:
            c_dir = getattr(c, "direction", "STRAIGHT")
            c_clr = float(getattr(c, "clearance", 0.0))
            c_base = float(getattr(c, "score", 0.0))

            # Filter out physically blocked or near-collision corridors
            # Mandatory Safety Invariance: never select candidate marked inadmissible or non-viable
            is_blocked = (
                not getattr(c, "is_admissible", True)
                or not getattr(c, "is_viable", True)
                or (c_clr < self.min_clearance)
                or (c_base < self.min_go_score)
            )
            if is_frontal_coll and c_dir == "STRAIGHT":
                is_blocked = True

            # Check perceptual support admissibility if available
            if corridor_support and c_dir in corridor_support:
                sup_rec = corridor_support[c_dir]
                if sup_rec is not None and not getattr(sup_rec, "is_admissible", True):
                    is_blocked = True

            if is_blocked:
                blocked_cands.append(c)
            else:
                admissible_cands.append(c)

        # ------------------------------------------------------------------
        # 3. Route Selection and Replanning Decision
        # ------------------------------------------------------------------
        # Fallback if no goal is active or goal unresolved -> follow baseline decision
        if goal.status not in (GoalStatus.RESOLVED, GoalStatus.APPROACHING):
            base_dir = getattr(baseline_decision, "selected_path_direction", getattr(baseline_decision, "command", "STOP"))
            chosen = next((c for c in directional if c.direction == base_dir), directional[0] if directional else stop_cand)
            goal.feasibility_status = FeasibilityStatus.UNKNOWN_REACHABILITY
            return chosen, False, ReplanReason.NO_REPLAN, f"Baseline navigation active: {base_dir}"

        # If all directional corridors are physically blocked
        if not admissible_cands:
            goal.feasibility_status = FeasibilityStatus.NO_TRAVERSABLE_ROUTE
            self.current_route_direction = "STOP"
            return (
                stop_cand,
                True,
                ReplanReason.ROUTE_BLOCKED,
                "No safe, traversable corridors available toward goal; stopping safely",
            )

        # Sort admissible candidates by total goal-conditioned score descending
        admissible_cands.sort(key=lambda c: getattr(c, "total_score", 0.0), reverse=True)
        best_cand = admissible_cands[0]
        best_dir = getattr(best_cand, "direction", "STRAIGHT")

        # Initial selection upon first frame of resolved goal
        if self.current_route_direction is None:
            self.current_route_direction = best_dir
            self.current_candidate = best_cand
            self.replan_count += 1
            self.last_replan_frame = frame_id
            self.frames_on_current_route = 1
            if goal.status != GoalStatus.REACHED:
                goal.status = GoalStatus.APPROACHING
            goal.feasibility_status = FeasibilityStatus.ROUTE_AVAILABLE
            return (
                best_cand,
                True,
                ReplanReason.INITIAL_SELECTION,
                f"Initial route selected: {best_dir} (goal_progress={best_cand.goal_progress:.2f})",
            )

        # Check if current route remains admissible
        curr_cand = next((c for c in admissible_cands if c.direction == self.current_route_direction), None)

        # Case A: Current route became physically BLOCKED / HAZARDOUS -> Immediate Replan
        if curr_cand is None:
            prev_dir = self.current_route_direction
            self.current_route_direction = best_dir
            self.current_candidate = best_cand
            self.replan_count += 1
            self.last_replan_frame = frame_id
            self.frames_on_current_route = 1
            if goal.status != GoalStatus.REACHED:
                goal.status = GoalStatus.APPROACHING
            goal.feasibility_status = FeasibilityStatus.ROUTE_BLOCKED
            return (
                best_cand,
                True,
                ReplanReason.ROUTE_BLOCKED,
                f"Previous route '{prev_dir}' became blocked/unsafe; replanned to '{best_dir}'",
            )

        # Case B: Current route is still admissible -> Apply Hysteresis to prevent flapping
        score_improvement = best_cand.total_score - curr_cand.total_score
        if score_improvement > self.replan_hysteresis and best_dir != self.current_route_direction:
            prev_dir = self.current_route_direction
            self.current_route_direction = best_dir
            self.current_candidate = best_cand
            self.replan_count += 1
            self.last_replan_frame = frame_id
            self.frames_on_current_route = 1
            if goal.status != GoalStatus.REACHED:
                goal.status = GoalStatus.APPROACHING
            goal.feasibility_status = FeasibilityStatus.ROUTE_AVAILABLE
            return (
                best_cand,
                True,
                ReplanReason.SIGNIFICANT_IMPROVEMENT,
                f"Replanned from '{prev_dir}' to '{best_dir}' (improvement={score_improvement:.3f} > {self.replan_hysteresis:.2f})",
            )

        # Case C: Retain current route (Hysteresis Hold / Stable Execution)
        self.frames_on_current_route += 1
        self.current_candidate = curr_cand
        if goal.status != GoalStatus.REACHED:
            goal.status = GoalStatus.APPROACHING
        goal.feasibility_status = FeasibilityStatus.ROUTE_AVAILABLE
        return (
            curr_cand,
            False,
            ReplanReason.NO_REPLAN,
            f"Continuing route '{self.current_route_direction}' (stable for {self.frames_on_current_route} frames)",
        )

    def _check_goal_completion(
        self,
        goal: NavigationGoal,
        scene_memory: Optional[Any] = None,
        entity: Optional[Any] = None,
    ) -> Tuple[bool, str]:
        """
        Evaluates explicit evidence-based goal completion criteria without fabricating odometry.
        """
        if goal.status == GoalStatus.REACHED:
            return True, goal.reason

        # ------------------------------------------------------------------
        # 1. Directional Goal Completion Evaluation
        # ------------------------------------------------------------------
        if goal.goal_type == GoalType.DIRECTIONAL:
            req_dir = str(goal.target_direction or "").upper().strip()
            # Separate concepts:
            # 1. Requested direction: req_dir
            # 2. Selected direction: self.current_route_direction
            # 3. Observed directional change: explicit external evidence of heading change / ego-motion
            observed_turn = goal.constraints.get("observed_turn")
            observed_heading_delta = goal.constraints.get("observed_heading_delta_deg")
            has_motion_evidence = False
            turn_matches = False

            if observed_turn is not None:
                has_motion_evidence = True
                turn_matches = (str(observed_turn).upper().strip() == req_dir)
            elif observed_heading_delta is not None:
                has_motion_evidence = True
                delta = float(observed_heading_delta)
                if req_dir == "LEFT" and delta <= -20.0:
                    turn_matches = True
                elif req_dir == "SLIGHT_LEFT" and delta <= -10.0:
                    turn_matches = True
                elif req_dir == "RIGHT" and delta >= 20.0:
                    turn_matches = True
                elif req_dir == "SLIGHT_RIGHT" and delta >= 10.0:
                    turn_matches = True
                elif req_dir == "STRAIGHT" and abs(delta) <= 8.0:
                    turn_matches = True

            min_conf = int(goal.constraints.get("min_directional_confirmations", 1))

            self.last_completion_diagnostics = {
                "goal_type": "directional",
                "requested_direction": req_dir,
                "selected_direction": self.current_route_direction,
                "directional_evidence_available": has_motion_evidence,
                "turn_confirmed": self.directional_turn_confirmed or turn_matches,
                "confirmation_count": self.directional_turn_confirmation_count,
            }

            if self.directional_turn_confirmed:
                return True, f"Directional goal '{req_dir}' previously confirmed by observed directional motion evidence"

            if has_motion_evidence:
                if turn_matches:
                    self.directional_turn_confirmation_count += 1
                    if self.directional_turn_confirmation_count >= min_conf:
                        self.directional_turn_confirmed = True
                        self.last_completion_diagnostics["turn_confirmed"] = True
                        return True, f"Directional turn '{req_dir}' confirmed by observed directional motion evidence ({self.directional_turn_confirmation_count} frames)"
                    else:
                        return False, f"Directional turn '{req_dir}' observing motion: {self.directional_turn_confirmation_count}/{min_conf} frames"
                else:
                    self.directional_turn_confirmation_count = 0
                    return False, f"Observed motion '{observed_turn or observed_heading_delta}' does not match requested direction '{req_dir}'"

            # Backward-compatible testing constraint if explicitly requested
            if goal.constraints.get("auto_complete_directional", False) and self.frames_on_current_route >= 30:
                self.directional_turn_confirmed = True
                self.last_completion_diagnostics["turn_confirmed"] = True
                return True, f"Directional target '{req_dir}' sustained across 30 frames (auto-completed per test constraint)"

            # Honest reporting: Without motion estimation sensors (IMU / visual odometry), turn execution is unobserved.
            # Planner recommendation or rendered trajectory alone must NOT produce completion.
            return False, f"Directional guidance active: '{req_dir}' (continuous policy without actuation feedback; physical turn unverified without odometry or heading sensor)"

        # ------------------------------------------------------------------
        # 2. Semantic Target Goal Completion Evaluation
        # ------------------------------------------------------------------
        if goal.goal_type == GoalType.SEMANTIC_TARGET:
            ent = entity
            if ent is None and scene_memory is not None:
                entities_dict = getattr(scene_memory, "entities", {})
                if isinstance(entities_dict, dict):
                    ent = entities_dict.get(goal.target_entity_id)
                elif isinstance(entities_dict, list):
                    ent = next((e for e in entities_dict if (
                        getattr(e, "persistent_id", e.get("persistent_id") if isinstance(e, dict) else None) == goal.target_entity_id
                        or getattr(e, "entity_id", e.get("entity_id") if isinstance(e, dict) else None) == goal.target_entity_id
                    )), None)

            if ent is None:
                self.arrival_confirmation_count = 0
                self.last_completion_diagnostics = {
                    "goal_type": "semantic_target",
                    "target_category": goal.target_category,
                    "target_entity_id": goal.target_entity_id,
                    "observed": False,
                    "criterion_satisfied": False,
                    "confirmation_count": 0,
                }
                return False, f"Target entity #{goal.target_entity_id} unobserved in scene memory"

            ent_id = int(ent.get("persistent_id", ent.get("entity_id", 0)) if isinstance(ent, dict) else getattr(ent, "persistent_id", getattr(ent, "entity_id", 0)))
            ent_cls = str(ent.get("class_name", "") if isinstance(ent, dict) else getattr(ent, "class_name", "")).lower()
            l_state = str(ent.get("lifecycle_state", "ACTIVE") if isinstance(ent, dict) else getattr(ent, "lifecycle_state", "ACTIVE"))
            if hasattr(l_state, "value"):
                l_state = l_state.value
            obs_state = str(ent.get("observation_state", "VISIBLE") if isinstance(ent, dict) else getattr(ent, "observation_state", "VISIBLE"))
            if hasattr(obs_state, "value"):
                obs_state = obs_state.value
            is_stale = bool(ent.get("is_stale", False) if isinstance(ent, dict) else getattr(ent, "is_stale", False))
            obs_cnt = int(ent.get("observation_count", ent.get("total_observations", 1)) if isinstance(ent, dict) else getattr(ent, "observation_count", getattr(ent, "total_observations", 1)))
            conf = float(ent.get("confidence", 0.5) if isinstance(ent, dict) else getattr(ent, "confidence", 0.5))

            rel_depth = float(ent.get("relative_depth", ent.get("relative_distance", 0.5)) if isinstance(ent, dict) else getattr(ent, "relative_depth", getattr(ent, "relative_distance", 0.5)))
            b_deg = abs(float(ent.get("relative_bearing_deg", 0.0) if isinstance(ent, dict) else getattr(ent, "relative_bearing_deg", 0.0)))
            ground_pos = ent.get("spatial_position_ground") if isinstance(ent, dict) else getattr(ent, "spatial_position_ground", None)
            bbox = ent.get("bbox") if isinstance(ent, dict) else getattr(ent, "bbox", None)

            # Evaluate Bounding Box Height Ratio
            bbox_h_ratio = 0.0
            if bbox and len(bbox) >= 4:
                bbox_h = max(0, bbox[3] - bbox[1])
                bbox_h_ratio = round(bbox_h / 360.0, 3)

            # Retrieve thresholds
            arrival_depth_th = float(goal.constraints.get("arrival_depth_threshold", self.arrival_depth_threshold))
            arrival_dist_th = float(goal.constraints.get("arrival_distance_m", self.arrival_distance_m))
            arrival_bearing_th = float(goal.constraints.get("arrival_bearing_margin_deg", self.arrival_bearing_margin_deg))
            min_confirmations = int(goal.constraints.get("min_arrival_confirmations", self.min_arrival_confirmations))

            # Visibility & Lifecycle Preconditions
            # Target must be active, unoccluded, and fresh
            if obs_state in ("OCCLUDED", "OUT_OF_FOV") or l_state == "OCCLUDED":
                self.arrival_confirmation_count = 0
                return False, f"Target {goal.target_category} (ID {ent_id}) is temporarily occluded; awaiting clear visual evidence"

            if is_stale or l_state == "STALE":
                self.arrival_confirmation_count = 0
                return False, f"Target {goal.target_category} (ID {ent_id}) evidence is stale beyond validity threshold"

            if l_state == "FORGOTTEN":
                self.arrival_confirmation_count = 0
                return False, f"Target {goal.target_category} (ID {ent_id}) lost/forgotten from scene memory"

            # Category sanity check
            if not GoalGrounder.is_category_match(ent_cls, str(goal.target_category or "")):
                self.arrival_confirmation_count = 0
                return False, f"Target entity ID {ent_id} class '{ent_cls}' does not match goal '{goal.target_category}'"

            # Evaluate Evidence-Based Proximity
            proximity_satisfied = False
            evidence_source = "relative_depth"
            dist_m = None

            # Criterion 1: Calibrated metric ground distance (if valid ground estimate available)
            if ground_pos and len(ground_pos) == 2 and not goal.constraints.get("force_relative_depth", False):
                dist_m = float(math.hypot(ground_pos[0], ground_pos[1]))
                if dist_m <= arrival_dist_th:
                    proximity_satisfied = True
                    evidence_source = "metric_ground_distance"

            # Criterion 2: Defensible Visual Proximity (relative depth + centering + prominence)
            if not proximity_satisfied:
                # Relative depth in near-field AND target centered within corridor FOV
                depth_ok = (rel_depth <= arrival_depth_th)
                bearing_ok = (b_deg <= arrival_bearing_th)
                prominence_ok = (bbox_h_ratio >= self.arrival_bbox_ratio or rel_depth <= 0.35)

                if depth_ok and bearing_ok and prominence_ok and obs_cnt >= 1:
                    proximity_satisfied = True
                    evidence_source = "visual_relative_depth"

            self.last_completion_diagnostics = {
                "goal_type": "semantic_target",
                "target_category": goal.target_category,
                "target_entity_id": ent_id,
                "observed": True,
                "lifecycle_state": l_state,
                "observation_state": obs_state,
                "confidence": conf,
                "relative_depth": rel_depth,
                "is_metric": (evidence_source == "metric_ground_distance"),
                "metric_distance_m": dist_m,
                "bearing_deg": b_deg,
                "bbox_height_ratio": bbox_h_ratio,
                "criterion_satisfied": proximity_satisfied,
                "evidence_source": evidence_source,
                "confirmation_count": self.arrival_confirmation_count,
                "required_confirmations": min_confirmations,
            }

            # Temporal Confirmation Handling
            if proximity_satisfied:
                if self.last_arrival_entity_id == ent_id:
                    self.arrival_confirmation_count += 1
                else:
                    self.last_arrival_entity_id = ent_id
                    self.arrival_confirmation_count = 1

                self.last_completion_diagnostics["confirmation_count"] = self.arrival_confirmation_count

                if self.arrival_confirmation_count >= min_confirmations:
                    if evidence_source == "metric_ground_distance":
                        msg = f"TARGET_REACHED: Arrived at {goal.target_category} (ID {ent_id}) (estimated ground distance {dist_m:.2f}m <= {arrival_dist_th:.1f}m)"
                    else:
                        msg = (
                            f"TARGET_REACHED: Arrived at {goal.target_category} (ID {ent_id}) "
                            f"(near-field relative depth {rel_depth:.2f} <= {arrival_depth_th:.2f}, "
                            f"bearing {b_deg:.1f} deg; metric arrival unverified without odometry)"
                        )
                    return True, msg
                else:
                    return False, f"Approaching {goal.target_category} (ID {ent_id}): proximity confirmed {self.arrival_confirmation_count}/{min_confirmations} frames (depth={rel_depth:.2f})"
            else:
                self.arrival_confirmation_count = 0
                return False, f"Approaching {goal.target_category} (depth={rel_depth:.2f}, bearing={b_deg:.1f}d)"

        return False, "In progress"


# ---------------------------------------------------------------------------
# Structured Goal Navigation State (Container for FrameState & Logging)
# ---------------------------------------------------------------------------

@dataclass
class GoalNavigationState:
    """
    Exposes complete goal grounding, route selection, and replanning diagnostics
    in a backward-compatible format for FrameState and structured logging.
    """
    is_goal_active: bool = True
    goal_id: str = "goal_default"
    goal_type: str = "none"
    target_category: Optional[str] = None
    target_direction: Optional[str] = None
    requested_direction: Optional[str] = None
    target_entity_id: Optional[int] = None
    goal_status: str = "no_goal"
    feasibility_status: str = "unknown_reachability"
    target_bearing_deg: Optional[float] = None
    selected_candidate: str = "STOP"
    baseline_selected_candidate: str = "STOP"
    goal_progress_score: float = 0.0
    total_score: float = 0.0
    is_completed: bool = False
    completion_reason: Optional[str] = None
    proximity_evidence: Optional[str] = None
    directional_evidence_available: bool = False
    turn_confirmed: bool = False
    arrival_confirmation_count: int = 0
    completion_diagnostics: Dict[str, Any] = field(default_factory=dict)
    replanned: bool = False
    replan_count: int = 0
    replan_reason: str = "NO_REPLAN"
    explanation: str = ""
    constraints: Dict[str, Any] = field(default_factory=dict)
    ambiguous_candidates: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert state to a JSON-serializable dictionary."""
        return {
            "is_goal_active": bool(self.is_goal_active),
            "goal_id": str(self.goal_id),
            "goal_type": str(self.goal_type),
            "target_category": self.target_category,
            "target_direction": self.target_direction,
            "requested_direction": self.requested_direction,
            "target_entity_id": self.target_entity_id,
            "goal_status": str(self.goal_status),
            "feasibility_status": str(self.feasibility_status),
            "target_bearing_deg": round(float(self.target_bearing_deg), 2) if self.target_bearing_deg is not None else None,
            "selected_candidate": str(self.selected_candidate),
            "baseline_selected_candidate": str(self.baseline_selected_candidate),
            "goal_progress_score": round(float(self.goal_progress_score), 4),
            "total_score": round(float(self.total_score), 4),
            "is_completed": bool(self.is_completed),
            "completion_reason": self.completion_reason,
            "proximity_evidence": self.proximity_evidence,
            "directional_evidence_available": bool(self.directional_evidence_available),
            "turn_confirmed": bool(self.turn_confirmed),
            "arrival_confirmation_count": int(self.arrival_confirmation_count),
            "completion_diagnostics": self.completion_diagnostics,
            "replanning": {
                "occurred": bool(self.replanned),
                "replan_count": int(self.replan_count),
                "reason": str(self.replan_reason),
            },
            "explanation": str(self.explanation),
            "constraints": self.constraints,
            "ambiguous_candidates": [int(i) for i in self.ambiguous_candidates],
        }


# ---------------------------------------------------------------------------
# Master Goal Navigation Manager
# ---------------------------------------------------------------------------

class GoalNavigationManager:
    """
    High-level orchestrator for Goal Grounding, Goal-Conditioned Navigation,
    and Adaptive Replanning.
    Integrates directly into Stage A and Stage B loops without disrupting baseline.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None, goal: Optional[NavigationGoal] = None) -> None:
        self.cfg = cfg or {}
        goal_cfg = self.cfg.get("goal_navigation", {})
        self.enabled: bool = bool(goal_cfg.get("enabled", False))

        self.active_goal: NavigationGoal = goal or NavigationGoal()
        if self.active_goal.goal_type != GoalType.NONE:
            self.enabled = True

        self.grounder: GoalGrounder = GoalGrounder(self.cfg)
        self.planner: GoalConditionedPlanner = GoalConditionedPlanner(self.cfg)
        self.replanner: AdaptiveReplanner = AdaptiveReplanner(self.cfg)

    def set_goal(self, goal: NavigationGoal) -> None:
        """Sets or replaces the active navigation goal."""
        self.active_goal = goal
        self.enabled = (goal.goal_type != GoalType.NONE)
        # Reset replanner state for new goal
        self.replanner.current_route_direction = None
        self.replanner.frames_on_current_route = 0
        self.replanner.arrival_confirmation_count = 0
        self.replanner.last_arrival_entity_id = None
        self.replanner.directional_turn_confirmed = False
        self.replanner.directional_turn_confirmation_count = 0
        self.replanner.last_completion_diagnostics = {}
        logger.info(
            "Set active navigation goal: ID=%s, type=%s, target=%s",
            goal.goal_id, goal.goal_type.value, goal.target_category or goal.target_direction,
        )

    def step(
        self,
        frame_id: int,
        candidates: List[Any],
        baseline_decision: Any,
        scene_memory_state: Optional[Any] = None,
        timestamp: float = 0.0,
        corridor_support: Optional[Dict[str, Any]] = None,
        wall_proximity: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Optional[GoalNavigationState]]:
        """Convenience alias for update()."""
        return self.update(
            frame_id=frame_id,
            timestamp=timestamp,
            candidates=candidates,
            baseline_decision=baseline_decision,
            scene_memory=scene_memory_state,
            corridor_support=corridor_support,
            wall_proximity=wall_proximity,
        )

    def update(
        self,
        frame_id: int,
        timestamp: float,
        candidates: List[Any],
        baseline_decision: Any,
        scene_memory: Optional[Any] = None,
        corridor_support: Optional[Dict[str, Any]] = None,
        wall_proximity: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Optional[GoalNavigationState]]:
        """
        Updates goal grounding, candidate scoring, and route replanning for the current frame.

        Parameters
        ----------
        frame_id           : Current frame index
        timestamp          : Current frame timestamp
        candidates         : Scored PathCandidate list from PathScorer
        baseline_decision  : Decision output from DecisionMaker (baseline NavigationState)
        scene_memory       : SceneMemoryState snapshot from SceneMemoryManager
        corridor_support   : Optional Stage A corridor admissibility records
        wall_proximity     : Optional wall / collision proximity records

        Returns
        -------
        Tuple[NavigationState, Optional[GoalNavigationState]]
            Final navigation decision (updated if goal active, or baseline if no goal),
            and structured GoalNavigationState diagnostic record.
        """
        # If goal navigation is inactive, retain baseline behavior unconditionally
        if not self.enabled or self.active_goal is None or self.active_goal.goal_type == GoalType.NONE:
            base_dir = getattr(baseline_decision, "selected_path_direction", getattr(baseline_decision, "command", "STOP"))
            state = GoalNavigationState(
                is_goal_active=False,
                goal_id="none",
                goal_type=GoalType.NONE.value,
                target_category=None,
                target_direction=None,
                requested_direction=None,
                target_entity_id=None,
                goal_status=GoalStatus.NO_GOAL.value,
                feasibility_status=FeasibilityStatus.UNKNOWN_REACHABILITY.value,
                target_bearing_deg=None,
                selected_candidate=base_dir,
                baseline_selected_candidate=base_dir,
                goal_progress_score=0.0,
                total_score=float(getattr(baseline_decision, "score", 0.0)),
                is_completed=False,
                completion_reason=None,
                proximity_evidence=None,
                directional_evidence_available=False,
                turn_confirmed=False,
                arrival_confirmation_count=0,
                completion_diagnostics={},
                replanned=False,
                replan_count=0,
                replan_reason=ReplanReason.NO_REPLAN.value,
                explanation="No active goal; baseline navigation preserved",
            )
            return baseline_decision, state

        # ------------------------------------------------------------------
        # 1. Deterministic Goal Grounding
        # ------------------------------------------------------------------
        updated_goal, ambiguous_cands = self.grounder.ground(
            self.active_goal, scene_memory, frame_id, timestamp
        )
        self.active_goal = updated_goal

        # ------------------------------------------------------------------
        # 2. Goal-Conditioned Candidate Evaluation
        # ------------------------------------------------------------------
        scored_candidates = self.planner.evaluate_candidates(
            candidates, updated_goal, corridor_support, wall_proximity
        )

        # ------------------------------------------------------------------
        # 3. Adaptive Route Reassessment & Replanning
        # ------------------------------------------------------------------
        selected_cand, replanned, replan_reason, explanation = self.replanner.assess_and_select(
            scored_candidates=scored_candidates,
            baseline_decision=baseline_decision,
            goal=updated_goal,
            scene_memory=scene_memory,
            frame_id=frame_id,
            timestamp=timestamp,
            corridor_support=corridor_support,
            wall_proximity=wall_proximity,
        )

        # ------------------------------------------------------------------
        # 4. Synthesize Final Navigation Decision
        # ------------------------------------------------------------------
        final_decision = self._build_final_decision(
            baseline_decision=baseline_decision,
            selected_cand=selected_cand,
            goal=updated_goal,
            replan_reason=replan_reason,
            explanation=explanation,
        )

        # ------------------------------------------------------------------
        # 5. Build Structured Diagnostic State
        # ------------------------------------------------------------------
        base_dir = getattr(baseline_decision, "selected_path_direction", getattr(baseline_decision, "command", "STOP"))
        chosen_dir = getattr(selected_cand, "direction", base_dir) if selected_cand else base_dir
        progress_score = float(getattr(selected_cand, "goal_progress", 0.0)) if selected_cand else 0.0
        tot_score = float(getattr(selected_cand, "total_score", getattr(baseline_decision, "score", 0.0))) if selected_cand else float(getattr(baseline_decision, "score", 0.0))

        diag = getattr(self.replanner, "last_completion_diagnostics", {}) or {}
        req_dir = updated_goal.target_direction or diag.get("requested_direction")
        prox_ev = diag.get("evidence_source")
        dir_ev = bool(diag.get("directional_evidence_available", False))
        turn_conf = bool(diag.get("turn_confirmed", False))
        conf_count = int(diag.get("confirmation_count", getattr(self.replanner, "arrival_confirmation_count", 0)))

        state = GoalNavigationState(
            goal_id=updated_goal.goal_id,
            goal_type=updated_goal.goal_type.value,
            target_category=updated_goal.target_category,
            target_direction=updated_goal.target_direction,
            requested_direction=req_dir,
            target_entity_id=updated_goal.target_entity_id,
            goal_status=updated_goal.status.value,
            feasibility_status=updated_goal.feasibility_status.value,
            target_bearing_deg=updated_goal.target_bearing_deg,
            selected_candidate=chosen_dir,
            baseline_selected_candidate=base_dir,
            goal_progress_score=progress_score,
            total_score=tot_score,
            is_completed=(updated_goal.status == GoalStatus.REACHED),
            completion_reason=updated_goal.reason if updated_goal.status == GoalStatus.REACHED else None,
            proximity_evidence=prox_ev,
            directional_evidence_available=dir_ev,
            turn_confirmed=turn_conf,
            arrival_confirmation_count=conf_count,
            completion_diagnostics=diag,
            replanned=replanned,
            replan_count=self.replanner.replan_count,
            replan_reason=replan_reason.value,
            explanation=explanation,
            constraints=updated_goal.constraints,
            ambiguous_candidates=ambiguous_cands,
        )

        return final_decision, state

    def _build_final_decision(
        self,
        baseline_decision: Any,
        selected_cand: Any,
        goal: NavigationGoal,
        replan_reason: ReplanReason,
        explanation: str,
    ) -> Any:
        """
        Updates the NavigationState command and reason fields while preserving
        all underlying safety thresholds, stability metrics, and telemetry records.
        """
        if selected_cand is None or goal.status == GoalStatus.REACHED:
            # Safe Stop if goal reached or no route
            if hasattr(baseline_decision, "command"):
                baseline_decision.command = "STOP"
                baseline_decision.selected_path_direction = "STOP"
                baseline_decision.decision = "STOP"
                baseline_decision.is_stop = True
                baseline_decision.reason = f"[{replan_reason.value}] {explanation}"
            return baseline_decision

        chosen_dir = getattr(selected_cand, "direction", "STOP")
        # MANDATORY SAFETY INVARIANCE:
        # If baseline decision was already a safety STOP (wall collision, dynamic obstacle, high uncertainty,
        # or all corridors blocked), goal navigation must NEVER override it with a movement command!
        if getattr(baseline_decision, "is_stop", False):
            if hasattr(baseline_decision, "command"):
                baseline_decision.command = "STOP"
                baseline_decision.selected_path_direction = "STOP"
                baseline_decision.decision = "STOP"
            return baseline_decision

        # Apply goal-selected candidate direction
        if hasattr(baseline_decision, "command"):
            baseline_decision.command = chosen_dir
            baseline_decision.selected_path_direction = chosen_dir
            baseline_decision.score = float(getattr(selected_cand, "total_score", getattr(selected_cand, "score", baseline_decision.score)))
            baseline_decision.clearance = float(getattr(selected_cand, "clearance", baseline_decision.clearance))
            baseline_decision.uncertainty = float(getattr(selected_cand, "uncertainty", baseline_decision.uncertainty))

            if chosen_dir == "STOP":
                baseline_decision.decision = "STOP"
                baseline_decision.is_stop = True
            elif chosen_dir in ("LEFT", "RIGHT", "SLIGHT_LEFT", "SLIGHT_RIGHT"):
                baseline_decision.decision = "TURN"
            else:
                baseline_decision.decision = "GO"

            baseline_decision.reason = f"[{replan_reason.value}] {explanation}"

        return baseline_decision

    def get_summary(self) -> Dict[str, Any]:
        """Returns session summary for telemetry and structured logging."""
        g = self.active_goal
        return {
            "active": self.enabled and g is not None and g.goal_type != GoalType.NONE,
            "goal_id": g.goal_id if g else None,
            "goal_type": g.goal_type.value if g else None,
            "target_category": g.target_category if g else None,
            "goal_status": g.status.value if g else None,
            "feasibility_status": g.feasibility_status.value if g else None,
            "target_entity_id": g.target_entity_id if g else None,
            "replan_count": self.replanner.replan_count,
            "is_completed": (g.status == GoalStatus.REACHED) if g else False,
        }
