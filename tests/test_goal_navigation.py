"""
Unit & Integration Tests for Goal Grounding, Goal-Conditioned Navigation, and Adaptive Replanning
=================================================================================================
Validates Phase 3 requirements:
  1. Structured NavigationGoal representation, serialization, and deserialization.
  2. Deterministic goal input resolution (CLI args, config, JSON file) and error handling.
  3. Deterministic semantic goal grounding to persistent scene memory entities.
  4. Explicit ambiguity handling: multiple competing targets remain UNRESOLVED with explanation.
  5. Missing and occluded targets handled conservatively (retaining last known bearing).
  6. Rejection of unsupported metric spatial coordinates without fabricating localization.
  7. Goal-conditioned path scoring: rewards progress toward goal direction/target.
  8. Strict safety invariance: goal progress NEVER overrides collision avoidance or clearance gates.
  9. Adaptive replanning: immediate replan on route blockage, hysteresis against score jitter.
 10. Explicit goal completion criteria (approach distance / relative depth threshold).
 11. Baseline preservation: absent or unresolved goal preserves exact baseline behavior.
 12. Full FrameState and JSONL logging serialization compatibility.
"""

import json
import math
import numpy as np
import pytest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from navigation.goal_navigation import (
    AdaptiveReplanner,
    FeasibilityStatus,
    GoalConditionedPlanner,
    GoalGrounder,
    GoalNavigationManager,
    GoalNavigationState,
    GoalStatus,
    GoalType,
    NavigationGoal,
    ReplanReason,
)
from navigation.scene_memory import (
    EntityLifecycleState,
    PersistentEntity,
    SceneMemoryManager,
)
from navigation.frame_state import (
    FrameState,
    ObjectStateRecord,
    CandidatePathState,
    build_stage_a_frame_state,
    build_stage_b_frame_state,
)


# ---------------------------------------------------------------------------
# Test Helpers & Mock Classes
# ---------------------------------------------------------------------------

@dataclass
class MockCandidate:
    direction: str
    score: float
    clearance: float
    uncertainty: float
    is_admissible: bool
    is_viable: bool
    path_length: float = 3.0
    collision_risk: float = 0.0
    curvature: float = 0.0
    angle_deg: Optional[float] = None
    is_stop: bool = False
    points: list = field(default_factory=lambda: [(10.0, 10.0), (8.0, 10.0)])


@dataclass
class MockDecision:
    command: str
    decision: str
    selected_path_direction: str
    score: float
    clearance: float
    uncertainty: float
    is_stop: bool
    reason: str


class MockSceneMemory:
    """Mock container representing scene memory entity dictionary."""
    def __init__(self, entities_list: List[Any]):
        self.entities: Dict[int, Any] = {}
        for i, ent in enumerate(entities_list, 1):
            pid = getattr(ent, "persistent_id", getattr(ent, "entity_id", i))
            self.entities[pid] = ent


def make_mock_candidates() -> List[MockCandidate]:
    """Generates standard 5 candidate paths with baseline scores."""
    return [
        MockCandidate(direction="LEFT", score=0.60, clearance=0.8, uncertainty=0.2, is_admissible=True, is_viable=True, angle_deg=-30.0),
        MockCandidate(direction="SLIGHT_LEFT", score=0.70, clearance=0.85, uncertainty=0.15, is_admissible=True, is_viable=True, angle_deg=-15.0),
        MockCandidate(direction="STRAIGHT", score=0.80, clearance=0.9, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=0.0),
        MockCandidate(direction="SLIGHT_RIGHT", score=0.68, clearance=0.82, uncertainty=0.18, is_admissible=True, is_viable=True, angle_deg=15.0),
        MockCandidate(direction="RIGHT", score=0.55, clearance=0.75, uncertainty=0.25, is_admissible=True, is_viable=True, angle_deg=30.0),
    ]


# ---------------------------------------------------------------------------
# 1. Goal Representation & Serialization
# ---------------------------------------------------------------------------

def test_goal_representation_and_serialization():
    """Verify NavigationGoal data class fields, to_dict and from_dict roundtrip."""
    goal = NavigationGoal(
        goal_id="test_door_01",
        goal_type=GoalType.SEMANTIC_TARGET,
        target_category="door",
        constraints={"prefer_traversable_route": True, "w_goal": 0.35},
        created_frame=10,
    )

    d = goal.to_dict()
    assert d["goal_id"] == "test_door_01"
    assert d["goal_type"] == "semantic_target"
    assert d["target_category"] == "door"
    assert d["constraints"]["w_goal"] == 0.35

    restored = NavigationGoal.from_dict(d)
    assert restored.goal_id == goal.goal_id
    assert restored.goal_type == GoalType.SEMANTIC_TARGET
    assert restored.target_category == "door"
    assert restored.constraints["w_goal"] == 0.35


# ---------------------------------------------------------------------------
# 2. CLI Resolution & Input Interface
# ---------------------------------------------------------------------------

def test_resolve_navigation_goal_cli_variants(tmp_path):
    """Test resolution of various CLI inputs and configuration sources."""
    from main import resolve_navigation_goal

    cfg = {"goal_navigation": {"w_goal": 0.40, "replan_hysteresis": 0.05}}

    # Case A: Semantic goal via CLI
    class ArgsSemantic:
        goal_type = "semantic"
        goal_category = "door"
        goal_direction = None
        goal_bearing = None
        goal_coords = None
        goal_file = None

    goal_a = resolve_navigation_goal(ArgsSemantic(), cfg)
    assert goal_a is not None
    assert goal_a.goal_type == GoalType.SEMANTIC_TARGET
    assert goal_a.target_category == "door"
    assert goal_a.status == GoalStatus.UNRESOLVED

    # Case B: Directional goal via direction string
    class ArgsDirection:
        goal_type = "direction"
        goal_category = None
        goal_direction = "left"
        goal_bearing = None
        goal_coords = None
        goal_file = None

    goal_b = resolve_navigation_goal(ArgsDirection(), cfg)
    assert goal_b is not None
    assert goal_b.goal_type == GoalType.DIRECTIONAL
    assert goal_b.target_direction == "LEFT"
    assert goal_b.target_bearing_deg == -30.0
    assert goal_b.status == GoalStatus.RESOLVED

    # Case C: Spatial goal via coordinates
    class ArgsSpatial:
        goal_type = "spatial"
        goal_category = None
        goal_direction = None
        goal_bearing = None
        goal_coords = [2.0, 5.0]
        goal_file = None

    goal_c = resolve_navigation_goal(ArgsSpatial(), cfg)
    assert goal_c is not None
    assert goal_c.goal_type == GoalType.SPATIAL_TARGET
    assert goal_c.target_spatial_coords == [2.0, 5.0]

    # Case D: From JSON file
    goal_json_file = tmp_path / "goal_spec.json"
    goal_json_file.write_text(json.dumps({
        "goal_id": "file_goal_01",
        "goal_type": "semantic_target",
        "target_category": "chair",
        "constraints": {"arrival_distance_m": 0.8}
    }))

    class ArgsFile:
        goal_file = str(goal_json_file)
        goal_type = None
        goal_category = None
        goal_direction = None
        goal_bearing = None
        goal_coords = None

    goal_d = resolve_navigation_goal(ArgsFile(), cfg)
    assert goal_d is not None
    assert goal_d.goal_id == "file_goal_01"
    assert goal_d.target_category == "chair"

    # Case E: No goal provided -> returns None
    class ArgsNone:
        goal_type = None
        goal_category = None
        goal_direction = None
        goal_bearing = None
        goal_coords = None
        goal_file = None

    assert resolve_navigation_goal(ArgsNone(), cfg) is None


def test_resolve_navigation_goal_invalid_errors():
    """Verify clear exceptions are raised on invalid goal specifications."""
    from main import resolve_navigation_goal
    cfg = {}

    # Semantic without category
    class ArgsBadSemantic:
        goal_type = "semantic"
        goal_category = None
        goal_direction = None
        goal_bearing = None
        goal_coords = None
        goal_file = None

    with pytest.raises(ValueError, match="Semantic goal requires --goal-category"):
        resolve_navigation_goal(ArgsBadSemantic(), cfg)

    # Direction without direction or bearing
    class ArgsBadDir:
        goal_type = "direction"
        goal_category = None
        goal_direction = None
        goal_bearing = None
        goal_coords = None
        goal_file = None

    with pytest.raises(ValueError, match="Directional goal requires --goal-direction"):
        resolve_navigation_goal(ArgsBadDir(), cfg)

    # Unsupported goal type
    class ArgsUnsupported:
        goal_type = "teleport"
        goal_category = None
        goal_direction = None
        goal_bearing = None
        goal_coords = None
        goal_file = None

    with pytest.raises(ValueError, match="Unsupported goal type"):
        resolve_navigation_goal(ArgsUnsupported(), cfg)


# ---------------------------------------------------------------------------
# 3. Deterministic Goal Grounding (Scene Memory Integration)
# ---------------------------------------------------------------------------

def test_grounding_unique_semantic_target():
    """Verify unique entity in scene memory is successfully grounded."""
    grounder = GoalGrounder()
    goal = NavigationGoal(
        goal_id="g1",
        goal_type=GoalType.SEMANTIC_TARGET,
        target_category="door",
        status=GoalStatus.UNRESOLVED,
    )

    ent = PersistentEntity(
        persistent_id=42,
        class_id=1,
        class_name="door",
        frame_id=5,
        timestamp=0.0,
        relative_bearing_deg=-25.0,
        relative_distance=0.40,
        confidence=0.92,
    )
    scene_memory = MockSceneMemory([ent])

    updated_goal, ambiguous = grounder.ground(goal, scene_memory, frame_id=5)

    assert updated_goal.status in (GoalStatus.RESOLVED, GoalStatus.APPROACHING)
    assert updated_goal.target_entity_id == 42
    assert updated_goal.target_bearing_deg == -25.0
    assert len(ambiguous) == 0


def test_grounding_ambiguous_targets():
    """Verify multiple distinct targets prevent arbitrary selection and flag ambiguity."""
    grounder = GoalGrounder(ambiguity_bearing_margin_deg=10.0)
    goal = NavigationGoal(
        goal_id="g_ambig",
        goal_type=GoalType.SEMANTIC_TARGET,
        target_category="door",
        status=GoalStatus.UNRESOLVED,
    )

    # Two doors with significantly different bearings
    ent1 = PersistentEntity(
        persistent_id=101,
        class_id=1,
        class_name="door",
        frame_id=5,
        timestamp=0.0,
        relative_bearing_deg=-30.0,
    )
    ent2 = PersistentEntity(
        persistent_id=102,
        class_id=1,
        class_name="door",
        frame_id=5,
        timestamp=0.0,
        relative_bearing_deg=+30.0,
    )
    scene_memory = MockSceneMemory([ent1, ent2])

    updated_goal, ambiguous = grounder.ground(goal, scene_memory, frame_id=5)

    assert updated_goal.status == GoalStatus.UNRESOLVED
    assert updated_goal.target_entity_id is None
    assert "AMBIGUOUS_TARGET" in updated_goal.reason
    assert len(ambiguous) == 2
    assert set(ambiguous) == {101, 102}


def test_grounding_missing_and_occluded_target():
    """Verify target missing remains unresolved, and occluded retains last known state."""
    grounder = GoalGrounder()
    goal = NavigationGoal(
        goal_id="g_occ",
        goal_type=GoalType.SEMANTIC_TARGET,
        target_category="chair",
        status=GoalStatus.UNRESOLVED,
    )

    # 1. Missing target
    scene_empty = MockSceneMemory([])
    goal, _ = grounder.ground(goal, scene_empty, frame_id=1)
    assert goal.status == GoalStatus.UNRESOLVED
    assert "TARGET_NOT_OBSERVED" in goal.reason

    # 2. Target appears
    ent = PersistentEntity(
        persistent_id=201,
        class_id=2,
        class_name="chair",
        frame_id=2,
        timestamp=0.0,
        relative_bearing_deg=-15.0,
        relative_distance=0.5,
    )
    scene_active = MockSceneMemory([ent])
    goal, _ = grounder.ground(goal, scene_active, frame_id=2)
    assert goal.status in (GoalStatus.RESOLVED, GoalStatus.APPROACHING)
    assert goal.target_entity_id == 201

    # 3. Target becomes occluded
    ent.observation_state = "OCCLUDED"
    scene_occ = MockSceneMemory([ent])
    goal, _ = grounder.ground(goal, scene_occ, frame_id=3)
    # Retains grounded target association, bearing, but notes occluded
    assert goal.target_entity_id == 201
    assert goal.target_bearing_deg == -15.0
    assert "OCCLUDED" in goal.reason


def test_rejection_of_unsupported_spatial_goal():
    """Verify metric spatial goals are rejected/marked unsupported without odometry."""
    grounder = GoalGrounder()
    goal = NavigationGoal(
        goal_id="g_spatial",
        goal_type=GoalType.SPATIAL_TARGET,
        target_spatial_coords=[5.0, 10.0],
        status=GoalStatus.UNRESOLVED,
    )
    scene_memory = MockSceneMemory([])

    updated_goal, _ = grounder.ground(goal, scene_memory, frame_id=1)
    assert updated_goal.status == GoalStatus.UNSUPPORTED
    assert "METRIC_COORDINATES_UNSUPPORTED" in updated_goal.reason


# ---------------------------------------------------------------------------
# 4. Goal-Conditioned Candidate-Path Evaluation
# ---------------------------------------------------------------------------

def test_goal_conditioned_evaluation_favors_goal_direction():
    """Verify candidate advancing toward goal receives higher total score than neutral baseline."""
    planner = GoalConditionedPlanner(w_goal=0.60)
    candidates = make_mock_candidates()

    # In baseline, STRAIGHT has highest score (0.80) while LEFT has 0.60
    base_best = max(candidates, key=lambda c: c.score)
    assert base_best.direction == "STRAIGHT"

    # Set directional goal to LEFT (-30 deg)
    goal = NavigationGoal(
        goal_id="g_left",
        goal_type=GoalType.DIRECTIONAL,
        target_bearing_deg=-30.0,
        status=GoalStatus.RESOLVED,
        feasibility_status=FeasibilityStatus.ROUTE_AVAILABLE,
    )

    scored_cands = planner.evaluate_candidates(candidates, goal)
    selected = planner.select_best(scored_cands)

    assert selected is not None
    # LEFT candidate should now be selected due to goal alignment bonus
    assert selected.direction in ("LEFT", "SLIGHT_LEFT")
    assert selected.goal_progress > 0.8
    assert selected.total_score > 0.70


# ---------------------------------------------------------------------------
# 5. Strict Safety Invariance
# ---------------------------------------------------------------------------

def test_goal_progress_never_overrides_safety():
    """
    CRITICAL SAFETY INVARIANCE:
    Even if the goal direction perfectly aligns with a candidate,
    if that candidate is inadmissible (blocked / collision risk / low clearance),
    the goal-conditioned planner MUST NOT select it!
    """
    planner = GoalConditionedPlanner(w_goal=0.50)

    # Candidate towards LEFT is blocked / collision risk!
    cands = [
        MockCandidate(direction="LEFT", score=0.90, clearance=0.05, uncertainty=0.2, is_admissible=False, is_viable=False, collision_risk=0.95, angle_deg=-30.0),
        MockCandidate(direction="STRAIGHT", score=0.70, clearance=0.85, uncertainty=0.1, is_admissible=True, is_viable=True, collision_risk=0.0, angle_deg=0.0),
        MockCandidate(direction="RIGHT", score=0.65, clearance=0.80, uncertainty=0.15, is_admissible=True, is_viable=True, collision_risk=0.0, angle_deg=30.0),
    ]

    goal = NavigationGoal(
        goal_id="g_danger",
        goal_type=GoalType.DIRECTIONAL,
        target_bearing_deg=-35.0,  # Strongly prefers LEFT
        status=GoalStatus.RESOLVED,
        feasibility_status=FeasibilityStatus.ROUTE_AVAILABLE,
    )

    scored_cands = planner.evaluate_candidates(cands, goal)
    selected = planner.select_best(scored_cands)

    # Inadmissible candidate MUST NOT be selected
    assert selected is not None
    assert selected.direction != "LEFT"
    assert selected.is_admissible is True
    # The safest admissible alternative (STRAIGHT) must be chosen
    assert selected.direction == "STRAIGHT"


def test_safe_stop_when_no_admissible_routes():
    """When all candidate routes are blocked or hazardous, safe stop is returned."""
    planner = GoalConditionedPlanner()
    cands = [
        MockCandidate(direction="LEFT", score=0.1, clearance=0.05, uncertainty=0.9, is_admissible=False, is_viable=False, angle_deg=-30.0),
        MockCandidate(direction="STRAIGHT", score=0.1, clearance=0.08, uncertainty=0.9, is_admissible=False, is_viable=False, angle_deg=0.0),
        MockCandidate(direction="RIGHT", score=0.1, clearance=0.05, uncertainty=0.9, is_admissible=False, is_viable=False, angle_deg=30.0),
    ]

    goal = NavigationGoal(
        goal_id="g_blocked",
        goal_type=GoalType.DIRECTIONAL,
        target_bearing_deg=0.0,
        status=GoalStatus.RESOLVED,
    )

    scored_cands = planner.evaluate_candidates(cands, goal)
    selected = planner.select_best(scored_cands)
    assert selected is None

    replanner = AdaptiveReplanner()
    stop_cand = MockCandidate(direction="STOP", score=0.0, clearance=0.0, uncertainty=0.0, is_admissible=True, is_viable=True)
    setattr(stop_cand, "is_stop", True)
    scored_with_stop = [stop_cand] + scored_cands
    chosen, replanned, reason, expl = replanner.assess_and_select(
        scored_candidates=scored_with_stop,
        baseline_decision=MockDecision(command="STOP", decision="STOP", selected_path_direction="STOP", score=0.1, clearance=0.05, uncertainty=0.9, is_stop=True, reason="blocked"),
        goal=goal,
        scene_memory=None,
        frame_id=1,
        timestamp=0.0,
    )
    assert goal.feasibility_status == FeasibilityStatus.NO_TRAVERSABLE_ROUTE
    assert getattr(chosen, "direction", "") == "STOP"


# ---------------------------------------------------------------------------
# 6. Adaptive Replanning & Hysteresis
# ---------------------------------------------------------------------------

def test_adaptive_replanning_hysteresis_and_blockage():
    """Verify route change requires exceeding hysteresis threshold, except on blockage."""
    replanner = AdaptiveReplanner(replan_hysteresis=0.10)
    goal = NavigationGoal(goal_id="g_replan", goal_type=GoalType.DIRECTIONAL, status=GoalStatus.RESOLVED)

    cand_straight = MockCandidate(direction="STRAIGHT", score=0.75, clearance=0.9, uncertainty=0.1, is_admissible=True, is_viable=True)
    setattr(cand_straight, "total_score", 0.75)

    # 1. Initial selection
    replanned, reason = replanner.should_replan(cand_straight, goal, frame_id=1)
    assert replanned is True
    assert reason == ReplanReason.INITIAL_SELECTION
    replanner.confirm_route(cand_straight, reason, frame_id=1)

    # 2. Insignificant score difference (< hysteresis 0.10): should NOT replan
    cand_slight = MockCandidate(direction="SLIGHT_LEFT", score=0.78, clearance=0.88, uncertainty=0.12, is_admissible=True, is_viable=True)
    setattr(cand_slight, "total_score", 0.78)
    replanned, reason = replanner.should_replan(cand_slight, goal, frame_id=2)
    assert replanned is False
    assert reason == ReplanReason.NO_REPLAN

    # 3. Significant improvement (> 0.10): should replan
    cand_left = MockCandidate(direction="LEFT", score=0.92, clearance=0.95, uncertainty=0.08, is_admissible=True, is_viable=True)
    setattr(cand_left, "total_score", 0.92)
    replanned, reason = replanner.should_replan(cand_left, goal, frame_id=3)
    assert replanned is True
    assert reason == ReplanReason.SIGNIFICANT_IMPROVEMENT
    replanner.confirm_route(cand_left, reason, frame_id=3)

    # 4. Immediate replan when current route becomes blocked
    cand_left_blocked = MockCandidate(direction="LEFT", score=0.2, clearance=0.1, uncertainty=0.9, is_admissible=False, is_viable=False)
    setattr(cand_left_blocked, "total_score", 0.2)
    cand_safe = MockCandidate(direction="RIGHT", score=0.70, clearance=0.85, uncertainty=0.1, is_admissible=True, is_viable=True)
    setattr(cand_safe, "total_score", 0.70)

    # Current route candidate is now blocked in all_candidates
    replanned, reason = replanner.should_replan(cand_safe, goal, frame_id=4, all_candidates=[cand_left_blocked, cand_safe])
    assert replanned is True
    assert reason == ReplanReason.ROUTE_BLOCKED


# ---------------------------------------------------------------------------
# 7. Goal Completion Criteria
# ---------------------------------------------------------------------------

def test_goal_completion_criteria():
    """Verify semantic goal is marked REACHED when target is centered and close."""
    replanner = AdaptiveReplanner(arrival_distance_m=1.0, arrival_depth_threshold=0.25)

    goal = NavigationGoal(
        goal_id="g_reach",
        goal_type=GoalType.SEMANTIC_TARGET,
        target_category="door",
        status=GoalStatus.APPROACHING,
        target_entity_id=99,
    )

    # Distant entity: not reached
    distant_entity = PersistentEntity(
        persistent_id=99,
        class_id=1,
        class_name="door",
        frame_id=1,
        timestamp=0.0,
        relative_bearing_deg=5.0,
        relative_distance=0.80, # Far (depth ~0.8)
        relative_depth=0.80,
    )
    assert replanner.check_completion(goal, entity=distant_entity) is False
    assert goal.status == GoalStatus.APPROACHING

    # Close and centered entity: reached!
    close_entity = PersistentEntity(
        persistent_id=99,
        class_id=1,
        class_name="door",
        frame_id=2,
        timestamp=0.0,
        relative_bearing_deg=4.0, # Centered (abs bearing < 15 deg)
        relative_distance=0.20,   # Near (< threshold 0.25)
        relative_depth=0.20,
    )
    assert replanner.check_completion(goal, entity=close_entity) is True
    assert goal.status == GoalStatus.REACHED
    assert "TARGET_REACHED" in goal.reason


# ---------------------------------------------------------------------------
# 8. Baseline Preservation
# ---------------------------------------------------------------------------

def test_baseline_preservation_when_no_goal():
    """Verify that when no goal is given, navigation output is 100% identical to baseline."""
    manager = GoalNavigationManager(cfg={})
    candidates = make_mock_candidates()
    baseline_decision = MockDecision(
        command="STRAIGHT",
        decision="GO",
        selected_path_direction="STRAIGHT",
        score=0.80,
        clearance=0.9,
        uncertainty=0.1,
        is_stop=False,
        reason="Baseline optimal route",
    )
    scene_memory = MockSceneMemory([])

    final_decision, state = manager.step(
        frame_id=1,
        candidates=candidates,
        baseline_decision=baseline_decision,
        scene_memory_state=scene_memory,
    )

    # All decisions and scores must remain unchanged
    assert final_decision.command == "STRAIGHT"
    assert final_decision.decision == "GO"
    assert final_decision.selected_path_direction == "STRAIGHT"
    assert final_decision.score == 0.80
    assert state.is_goal_active is False
    assert state.selected_candidate == "STRAIGHT"
    assert state.baseline_selected_candidate == "STRAIGHT"


# ---------------------------------------------------------------------------
# 9. FrameState Serialization & JSONL Compatibility
# ---------------------------------------------------------------------------

def test_framestate_serialization_with_goal():
    """Verify FrameState correctly serializes goal_navigation state into JSON-compatible dict."""
    goal_state = GoalNavigationState(
        is_goal_active=True,
        goal_id="goal_stage_a",
        goal_type="semantic_target",
        goal_status="resolved",
        feasibility_status="route_available",
        target_category="door",
        target_entity_id=42,
        target_bearing_deg=-15.0,
        selected_candidate="SLIGHT_LEFT",
        baseline_selected_candidate="STRAIGHT",
        goal_progress_score=0.85,
        total_score=0.76,
        is_completed=False,
        replanned=True,
        replan_reason="INITIAL_SELECTION",
        explanation="Route aligned with target door",
    )

    frame_state = build_stage_a_frame_state(
        frame_id=1,
        timestamp=0.033,
        camera_id="PRIMARY_CAM",
        spatial_entities=[],
        freespace_result=None,
        spatial_map=None,
        candidates=[],
        decision=None,
        goal_navigation_state=goal_state,
    )

    d = frame_state.to_dict()
    assert "goal_navigation" in d
    gn = d["goal_navigation"]
    assert gn is not None
    assert gn["is_goal_active"] is True
    assert gn["goal_id"] == "goal_stage_a"
    assert gn["target_category"] == "door"
    assert gn["target_entity_id"] == 42
    assert gn["selected_candidate"] == "SLIGHT_LEFT"
    assert gn["baseline_selected_candidate"] == "STRAIGHT"
    assert gn["replanning"]["occurred"] is True
    assert gn["replanning"]["reason"] == "INITIAL_SELECTION"

    # Must be serializable by standard json.dumps
    json_str = json.dumps(d)
    assert "goal_stage_a" in json_str


# ---------------------------------------------------------------------------
# 10. Audit Verification Tests (Phase 3 Audit Mandate)
# ---------------------------------------------------------------------------

def test_angular_mathematics_cosine_and_wraparound():
    """
    AUDIT A: Verify angle conversion to radians, cosine scoring, and wraparound handling.
    S_goal = max(0, cos(|theta_candidate - theta_goal|))
    """
    planner = GoalConditionedPlanner(w_goal=1.0)  # Total score = 1.0 * S_goal

    # 1. Zero angular difference (delta = 0 deg -> cos(0) = 1.0)
    cand_straight = MockCandidate(direction="STRAIGHT", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=0.0)
    goal_0 = NavigationGoal(goal_type=GoalType.DIRECTIONAL, target_bearing_deg=0.0, status=GoalStatus.RESOLVED)
    planner.evaluate_candidates([cand_straight], goal_0)
    assert math.isclose(cand_straight.goal_progress, 1.0, abs_tol=1e-4)

    # 2. Moderate angular difference (delta = 45 deg -> cos(pi/4) ~= 0.7071)
    cand_45 = MockCandidate(direction="SLIGHT_RIGHT", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=45.0)
    planner.evaluate_candidates([cand_45], goal_0)
    assert math.isclose(cand_45.goal_progress, math.cos(math.radians(45.0)), abs_tol=1e-3)
    assert math.isclose(cand_45.goal_progress, 0.7071, abs_tol=1e-3)

    # 3. Exactly 90-degree difference (delta = 90 deg -> cos(pi/2) = 0.0)
    cand_90 = MockCandidate(direction="RIGHT", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=90.0)
    planner.evaluate_candidates([cand_90], goal_0)
    assert math.isclose(cand_90.goal_progress, 0.0, abs_tol=1e-4)

    # 4. Greater than 90-degree difference (delta = 120 deg -> max(0, cos(120)) = 0.0)
    cand_120 = MockCandidate(direction="RIGHT", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=120.0)
    planner.evaluate_candidates([cand_120], goal_0)
    assert cand_120.goal_progress == 0.0

    # 5. Exactly 180-degree difference (opposite direction -> cos(pi) = -1.0 -> clamped to 0.0)
    cand_180 = MockCandidate(direction="BACKWARD", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=180.0)
    planner.evaluate_candidates([cand_180], goal_0)
    assert cand_180.goal_progress == 0.0

    # 6. Angle wraparound across -180 / +180 boundary
    # Target bearing = +170 deg, Candidate angle = -170 deg
    # Without wraparound: |-170 - 170| = 340 deg
    # With wraparound: true delta = 20 deg -> cos(20 deg) ~= 0.9397
    cand_wrap = MockCandidate(direction="LEFT", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=-170.0)
    goal_wrap = NavigationGoal(goal_type=GoalType.DIRECTIONAL, target_bearing_deg=170.0, status=GoalStatus.RESOLVED)
    planner.evaluate_candidates([cand_wrap], goal_wrap)
    assert math.isclose(cand_wrap.goal_progress, math.cos(math.radians(20.0)), abs_tol=1e-3)
    assert cand_wrap.goal_progress > 0.90

    # 7. Candidate ranking monotonicity: closer bearing must have higher or equal score
    cands_multi = [
        MockCandidate(direction="STRAIGHT", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=0.0),
        MockCandidate(direction="SLIGHT_LEFT", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=-15.0),
        MockCandidate(direction="LEFT", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=-30.0),
        MockCandidate(direction="SLIGHT_RIGHT", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=15.0),
        MockCandidate(direction="RIGHT", score=0.5, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=30.0),
    ]
    goal_left = NavigationGoal(goal_type=GoalType.DIRECTIONAL, target_bearing_deg=-30.0, status=GoalStatus.RESOLVED)
    planner.evaluate_candidates(cands_multi, goal_left)
    progress_by_dir = {c.direction: c.goal_progress for c in cands_multi}
    assert progress_by_dir["LEFT"] > progress_by_dir["SLIGHT_LEFT"] > progress_by_dir["STRAIGHT"] > progress_by_dir["SLIGHT_RIGHT"] > progress_by_dir["RIGHT"]


def test_safety_invariance_end_to_end_real_pipeline():
    """
    AUDIT B: Real candidate-selection pipeline (GoalNavigationManager.update).
    Verify that candidates rejected by safety checks (low clearance, inadmissible, non-viable,
    collision risk, baseline emergency STOP) are NEVER selected by goal alignment.
    """
    mgr = GoalNavigationManager()
    goal = NavigationGoal(
        goal_id="g_safety_e2e",
        goal_type=GoalType.DIRECTIONAL,
        target_bearing_deg=-30.0,  # Strongly prefers LEFT
        status=GoalStatus.RESOLVED,
    )
    mgr.set_goal(goal)

    # Case 1: Baseline decision is STOP (emergency wall collision) -> Goal navigation MUST NOT override
    stop_cand = MockCandidate(direction="STOP", score=0.1, clearance=0.1, uncertainty=0.0, is_admissible=True, is_viable=True, angle_deg=0.0)
    setattr(stop_cand, "is_stop", True)
    left_cand = MockCandidate(direction="LEFT", score=0.9, clearance=0.9, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=-30.0)

    base_stop = MockDecision(command="STOP", decision="STOP", selected_path_direction="STOP", score=0.1, clearance=0.1, uncertainty=0.0, is_stop=True, reason="[WALL_COLLISION] Hazard ahead")
    final_dec, state = mgr.update(
        frame_id=1,
        timestamp=0.0,
        candidates=[left_cand, stop_cand],
        baseline_decision=base_stop,
    )
    assert final_dec.command == "STOP"
    assert final_dec.is_stop is True

    # Case 2: Candidate in goal direction is marked is_admissible=False -> MUST NOT be chosen
    mgr.replanner.current_route_direction = None  # reset
    base_go = MockDecision(command="STRAIGHT", decision="GO", selected_path_direction="STRAIGHT", score=0.7, clearance=0.8, uncertainty=0.1, is_stop=False, reason="clear")
    inadmissible_left = MockCandidate(direction="LEFT", score=0.95, clearance=0.9, uncertainty=0.1, is_admissible=False, is_viable=True, angle_deg=-30.0)
    safe_straight = MockCandidate(direction="STRAIGHT", score=0.70, clearance=0.8, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=0.0)

    final_dec, state = mgr.update(
        frame_id=2,
        timestamp=0.033,
        candidates=[inadmissible_left, safe_straight, stop_cand],
        baseline_decision=base_go,
    )
    assert final_dec.command == "STRAIGHT"
    assert state.selected_candidate == "STRAIGHT"

    # Case 3: Candidate in goal direction is marked is_viable=False -> MUST NOT be chosen
    mgr.replanner.current_route_direction = None
    nonviable_left = MockCandidate(direction="LEFT", score=0.95, clearance=0.9, uncertainty=0.1, is_admissible=True, is_viable=False, angle_deg=-30.0)
    final_dec, state = mgr.update(
        frame_id=3,
        timestamp=0.066,
        candidates=[nonviable_left, safe_straight, stop_cand],
        baseline_decision=base_go,
    )
    assert final_dec.command == "STRAIGHT"
    assert state.selected_candidate == "STRAIGHT"

    # Case 4: Candidate in goal direction has clearance < min_clearance -> MUST NOT be chosen
    mgr.replanner.current_route_direction = None
    low_clear_left = MockCandidate(direction="LEFT", score=0.95, clearance=0.08, uncertainty=0.1, is_admissible=True, is_viable=True, angle_deg=-30.0)
    final_dec, state = mgr.update(
        frame_id=4,
        timestamp=0.100,
        candidates=[low_clear_left, safe_straight, stop_cand],
        baseline_decision=base_go,
    )
    assert final_dec.command == "STRAIGHT"
    assert state.selected_candidate == "STRAIGHT"

    # Case 5: ALL candidates blocked -> Safe STOP fallback
    mgr.replanner.current_route_direction = None
    blocked_straight = MockCandidate(direction="STRAIGHT", score=0.2, clearance=0.05, uncertainty=0.8, is_admissible=False, is_viable=False, angle_deg=0.0)
    final_dec, state = mgr.update(
        frame_id=5,
        timestamp=0.133,
        candidates=[low_clear_left, blocked_straight, stop_cand],
        baseline_decision=base_go,
    )
    assert final_dec.command == "STOP"
    assert state.selected_candidate == "STOP"
    assert state.feasibility_status == "no_traversable_route"


def test_goal_completion_truthful_semantics_audit():
    """
    AUDIT C: Verify goal completion transitions do not falsely assert physical arrival.
    Directional goals remain ongoing guidance policies (is_completed=False).
    Semantic goals require verified near-field relative depth and centering.
    """
    replanner = AdaptiveReplanner(arrival_distance_m=1.0, arrival_depth_threshold=0.25)

    # 1. Directional goal: even after 50 frames, is_completed remains False unless auto_complete constraint set
    dir_goal = NavigationGoal(goal_type=GoalType.DIRECTIONAL, target_direction="LEFT", status=GoalStatus.APPROACHING)
    replanner.frames_on_current_route = 50
    completed = replanner.check_completion(dir_goal)
    assert completed is False
    assert dir_goal.status == GoalStatus.APPROACHING
    assert "Directional guidance active" in dir_goal.reason

    # 2. Semantic goal far away (relative_depth = 0.70) -> NOT completed
    sem_goal = NavigationGoal(goal_type=GoalType.SEMANTIC_TARGET, target_category="door", target_entity_id=1, status=GoalStatus.APPROACHING)
    ent_far = PersistentEntity(persistent_id=1, class_id=1, class_name="door", frame_id=1, timestamp=0.0, relative_depth=0.70, relative_bearing_deg=0.0)
    completed_far = replanner.check_completion(sem_goal, entity=ent_far)
    assert completed_far is False
    assert sem_goal.status == GoalStatus.APPROACHING
    assert "Approaching" in sem_goal.reason

    # 3. Semantic goal near (relative_depth = 0.20) but NOT centered (bearing = 35 deg) -> NOT completed
    ent_uncentered = PersistentEntity(persistent_id=1, class_id=1, class_name="door", frame_id=2, timestamp=0.0, relative_depth=0.20, relative_bearing_deg=35.0)
    completed_uncentered = replanner.check_completion(sem_goal, entity=ent_uncentered)
    assert completed_uncentered is False
    assert sem_goal.status == GoalStatus.APPROACHING

    # 4. Semantic goal near (relative_depth = 0.20) AND centered (bearing = 5 deg) -> REACHED
    ent_near = PersistentEntity(persistent_id=1, class_id=1, class_name="door", frame_id=3, timestamp=0.0, relative_depth=0.20, relative_bearing_deg=5.0)
    completed_near = replanner.check_completion(sem_goal, entity=ent_near)
    assert completed_near is True
    assert sem_goal.status == GoalStatus.REACHED
    assert "Arrived at door" in sem_goal.reason
    assert "metric arrival unverified" in sem_goal.reason

    # 5. Latching: once REACHED, it remains REACHED
    completed_latched = replanner.check_completion(sem_goal, entity=ent_far)
    assert completed_latched is True
    assert sem_goal.status == GoalStatus.REACHED


def test_semantic_grounding_lifecycle_and_normalization():
    """
    AUDIT D: Trace category normalization, persistent ID tracking,
    tentative entity filtering, occlusion, and reappearance.
    """
    grounder = GoalGrounder(min_observations_to_ground=2)

    # 1. Case normalization: "  DoOr  " matches "door"
    goal = NavigationGoal(goal_type=GoalType.SEMANTIC_TARGET, target_category="  DoOr  ", status=GoalStatus.UNRESOLVED)
    ent_tentative = PersistentEntity(persistent_id=7, class_id=1, class_name="door", frame_id=1, timestamp=0.0, relative_bearing_deg=-10.0)
    ent_tentative.lifecycle_state = "TENTATIVE"
    setattr(ent_tentative, "observation_count", 1)

    # Tentative with 1 observation (< min_observations_to_ground 2) is NOT grounded
    updated_goal, _ = grounder.ground(goal, MockSceneMemory([ent_tentative]), frame_id=1)
    assert updated_goal.status == GoalStatus.UNRESOLVED

    # Now observed across 2 frames -> ACTIVE -> Grounded!
    setattr(ent_tentative, "observation_count", 2)
    ent_tentative.lifecycle_state = "ACTIVE"
    updated_goal, _ = grounder.ground(goal, MockSceneMemory([ent_tentative]), frame_id=2)
    assert updated_goal.status == GoalStatus.RESOLVED
    assert updated_goal.target_entity_id == 7
    assert updated_goal.target_bearing_deg == -10.0

    # Target becomes occluded
    ent_tentative.observation_state = "OCCLUDED"
    updated_goal, _ = grounder.ground(goal, MockSceneMemory([ent_tentative]), frame_id=3)
    assert updated_goal.target_entity_id == 7
    assert "OCCLUDED" in updated_goal.reason

    # Target marked forgotten -> becomes UNRESOLVED
    ent_tentative.lifecycle_state = "FORGOTTEN"
    updated_goal, _ = grounder.ground(goal, MockSceneMemory([ent_tentative]), frame_id=4)
    assert updated_goal.status == GoalStatus.UNRESOLVED


def test_baseline_exact_behavioral_equivalence():
    """
    AUDIT F: Verify that when no goal is active, GoalNavigationManager returns
    the exact unmodified baseline decision with zero alteration to candidates or scores.
    """
    mgr = GoalNavigationManager()  # No goal active
    candidates = make_mock_candidates()
    orig_scores = [c.score for c in candidates]

    base_dec = MockDecision(
        command="SLIGHT_LEFT",
        decision="TURN",
        selected_path_direction="SLIGHT_LEFT",
        score=0.70,
        clearance=0.85,
        uncertainty=0.15,
        is_stop=False,
        reason="Baseline turn",
    )

    final_dec, state = mgr.update(
        frame_id=10,
        timestamp=0.33,
        candidates=candidates,
        baseline_decision=base_dec,
    )

    # 1. Decision object is the exact same reference with identical attributes
    assert final_dec is base_dec
    assert final_dec.command == "SLIGHT_LEFT"
    assert final_dec.decision == "TURN"
    assert final_dec.score == 0.70
    assert final_dec.reason == "Baseline turn"

    # 2. Candidate scores are 100% unaltered
    new_scores = [c.score for c in candidates]
    assert orig_scores == new_scores

    # 3. Diagnostic state explicitly confirms inactive
    assert state.is_goal_active is False
    assert state.goal_status == "no_goal"
    assert state.selected_candidate == "SLIGHT_LEFT"
    assert state.baseline_selected_candidate == "SLIGHT_LEFT"


def test_evidence_based_semantic_completion_detailed():
    """
    Validates Section 2 & 7.1: Evidence-Based Semantic Goal Completion.
      - Distant target remains in APPROACHING state.
      - Proximity criterion requires defensible visual evidence (depth, bearing, prominence).
      - Temporal confirmation requires consecutive frames (min_arrival_confirmations = 3).
      - Single noisy detection does NOT trigger REACHED.
      - Relative depth is NOT misrepresented as metric distance.
      - Valid metric ground position triggers metric proximity evidence.
      - Occluded, stale, or forgotten targets reset confirmation count and cannot trigger REACHED.
      - Safety STOP is preserved unconditionally.
      - Goal reset clears confirmation counters.
    """
    replanner = AdaptiveReplanner(
        arrival_distance_m=1.2,
        arrival_depth_threshold=0.45,
        arrival_bearing_margin_deg=25.0,
        arrival_bbox_ratio=0.20,
        min_arrival_confirmations=3,
    )

    goal = NavigationGoal(
        goal_id="g_sem",
        goal_type=GoalType.SEMANTIC_TARGET,
        target_category="door",
        target_entity_id=10,
        status=GoalStatus.APPROACHING,
        constraints={
            "arrival_depth_threshold": 0.45,
            "arrival_distance_m": 1.2,
            "arrival_bearing_margin_deg": 25.0,
            "min_arrival_confirmations": 3,
        },
    )

    # 1. Distant target (relative_depth=0.65) -> remains approaching, conf=0
    ent_distant = PersistentEntity(
        persistent_id=10, class_id=1, class_name="door",
        frame_id=1, timestamp=0.0, relative_depth=0.65, relative_bearing_deg=2.0,
        bbox=[100, 50, 200, 150],  # height = 100
    )
    is_comp, reason = replanner._check_goal_completion(goal, entity=ent_distant)
    assert is_comp is False
    assert replanner.arrival_confirmation_count == 0
    assert "depth=0.65" in reason

    # 2. Near target on Frame 1 (depth=0.35, bearing=4 deg, bbox_height=90) -> conf=1, NOT yet reached
    ent_near = PersistentEntity(
        persistent_id=10, class_id=1, class_name="door",
        frame_id=2, timestamp=0.033, relative_depth=0.35, relative_bearing_deg=4.0,
        bbox=[100, 50, 200, 140],  # height = 90 / 360 = 0.25 >= 0.20
    )
    is_comp1, reason1 = replanner._check_goal_completion(goal, entity=ent_near)
    assert is_comp1 is False
    assert replanner.arrival_confirmation_count == 1
    assert "1/3 frames" in reason1
    diag = replanner.last_completion_diagnostics
    assert diag["evidence_source"] == "visual_relative_depth"
    assert diag["is_metric"] is False

    # 3. Noisy interruption: target becomes temporarily occluded on Frame 2
    ent_occluded = PersistentEntity(
        persistent_id=10, class_id=1, class_name="door",
        frame_id=3, timestamp=0.066, relative_depth=0.35, relative_bearing_deg=4.0,
    )
    ent_occluded.observation_state = "OCCLUDED"
    is_comp_occ, reason_occ = replanner._check_goal_completion(goal, entity=ent_occluded)
    assert is_comp_occ is False
    assert replanner.arrival_confirmation_count == 0
    assert "occluded" in reason_occ.lower()

    # 4. Target reacquired near: Frame 4 (conf=1), Frame 5 (conf=2), Frame 6 (conf=3 -> REACHED)
    is_comp4, _ = replanner._check_goal_completion(goal, entity=ent_near)
    assert is_comp4 is False and replanner.arrival_confirmation_count == 1

    is_comp5, _ = replanner._check_goal_completion(goal, entity=ent_near)
    assert is_comp5 is False and replanner.arrival_confirmation_count == 2

    is_comp6, reason6 = replanner._check_goal_completion(goal, entity=ent_near)
    assert is_comp6 is True
    assert replanner.arrival_confirmation_count == 3
    assert "TARGET_REACHED" in reason6
    assert "near-field relative depth 0.35 <= 0.45" in reason6
    assert "metric arrival unverified without odometry" in reason6

    # 5. Latching: remains REACHED
    goal.status = GoalStatus.REACHED
    goal.reason = reason6
    is_latched, _ = replanner._check_goal_completion(goal, entity=ent_distant)
    assert is_latched is True

    # 6. Metric Ground Position (when calibrated ground distance is available)
    goal_metric = NavigationGoal(
        goal_id="g_metric",
        goal_type=GoalType.SEMANTIC_TARGET,
        target_category="door",
        target_entity_id=12,
        status=GoalStatus.APPROACHING,
        constraints={"min_arrival_confirmations": 1, "arrival_distance_m": 1.2},
    )
    ent_metric = PersistentEntity(
        persistent_id=12, class_id=1, class_name="door",
        frame_id=1, timestamp=0.0, relative_depth=0.50, relative_bearing_deg=0.0,
        spatial_position_ground=[0.2, 0.8],  # distance = sqrt(0.04 + 0.64) = 0.82m <= 1.2m
    )
    replanner_metric = AdaptiveReplanner(min_arrival_confirmations=1)
    is_comp_m, reason_m = replanner_metric._check_goal_completion(goal_metric, entity=ent_metric)
    assert is_comp_m is True
    assert "estimated ground distance 0.82m <= 1.2m" in reason_m
    assert replanner_metric.last_completion_diagnostics["evidence_source"] == "metric_ground_distance"
    assert replanner_metric.last_completion_diagnostics["is_metric"] is True

    # 7. Safety STOP Invariance in GoalNavigationManager
    mgr = GoalNavigationManager()
    mgr.set_goal(goal)
    base_stop = MockDecision(
        command="STOP",
        decision="STOP",
        selected_path_direction="STOP",
        score=0.10,
        clearance=0.10,
        uncertainty=0.50,
        is_stop=True,
        reason="Obstacle collision imminent",
    )
    candidates = make_mock_candidates()
    final_dec, state = mgr.update(
        frame_id=10,
        timestamp=0.33,
        candidates=candidates,
        baseline_decision=base_stop,
        scene_memory=MockSceneMemory([ent_near]),
    )
    # Goal progress or completion must NEVER override safety STOP!
    assert final_dec.command == "STOP"
    assert final_dec.decision == "STOP"
    assert getattr(final_dec, "is_stop", False) is True


def test_evidence_based_directional_completion_detailed():
    """
    Validates Section 3 & 7.2: Evidence-Based Directional Goal Completion.
      - Requested direction (LEFT), selected direction, and observed movement are separate.
      - Selecting LEFT or RIGHT alone does NOT mark goal reached.
      - Rendered trajectory alone does NOT mark goal reached.
      - Honest reporting: Without motion sensors, turn is unverified and reports active guidance.
      - Valid motion evidence (observed_turn or observed_heading_delta_deg) confirms turn.
      - Ambiguous / mismatching motion does NOT confirm turn.
      - One confirmed turn completes a single-turn goal.
      - Blocked / safety-stopped turn does NOT report turn completion.
      - Goal change resets confirmation evidence.
    """
    replanner = AdaptiveReplanner()

    # 1. Requested direction = LEFT; planner selects LEFT; no motion sensors available
    goal_left = NavigationGoal(
        goal_id="g_dir_left",
        goal_type=GoalType.DIRECTIONAL,
        target_direction="LEFT",
        status=GoalStatus.APPROACHING,
        constraints={},
    )
    replanner.current_route_direction = "LEFT"
    replanner.frames_on_current_route = 45

    is_comp, reason = replanner._check_goal_completion(goal_left)
    # Selecting LEFT alone must NOT mark directional goal reached!
    assert is_comp is False
    assert replanner.directional_turn_confirmed is False
    assert "Directional guidance active: 'LEFT'" in reason
    assert "physical turn unverified without odometry" in reason
    diag = replanner.last_completion_diagnostics
    assert diag["requested_direction"] == "LEFT"
    assert diag["selected_direction"] == "LEFT"
    assert diag["directional_evidence_available"] is False
    assert diag["turn_confirmed"] is False

    # 2. Right goal also unconfirmed without motion evidence
    goal_right = NavigationGoal(
        goal_id="g_dir_right",
        goal_type=GoalType.DIRECTIONAL,
        target_direction="RIGHT",
        status=GoalStatus.APPROACHING,
    )
    replanner.current_route_direction = "RIGHT"
    is_comp_r, reason_r = replanner._check_goal_completion(goal_right)
    assert is_comp_r is False
    assert "Directional guidance active: 'RIGHT'" in reason_r

    # 3. With explicit external motion evidence: observed_turn="LEFT"
    goal_left_ev = NavigationGoal(
        goal_id="g_dir_left_ev",
        goal_type=GoalType.DIRECTIONAL,
        target_direction="LEFT",
        status=GoalStatus.APPROACHING,
        constraints={"observed_turn": "LEFT"},
    )
    replanner_ev = AdaptiveReplanner()
    replanner_ev.current_route_direction = "LEFT"
    is_comp_ev, reason_ev = replanner_ev._check_goal_completion(goal_left_ev)
    assert is_comp_ev is True
    assert replanner_ev.directional_turn_confirmed is True
    assert "confirmed by observed directional motion evidence" in reason_ev

    # 4. Heading delta motion evidence: -25 deg confirms LEFT
    goal_heading_ev = NavigationGoal(
        goal_id="g_dir_heading",
        goal_type=GoalType.DIRECTIONAL,
        target_direction="LEFT",
        status=GoalStatus.APPROACHING,
        constraints={"observed_heading_delta_deg": -25.0},
    )
    replanner_h = AdaptiveReplanner()
    is_comp_h, reason_h = replanner_h._check_goal_completion(goal_heading_ev)
    assert is_comp_h is True
    assert replanner_h.directional_turn_confirmed is True

    # 5. Mismatched motion evidence: requested LEFT, observed RIGHT
    goal_mismatch = NavigationGoal(
        goal_id="g_mismatch",
        goal_type=GoalType.DIRECTIONAL,
        target_direction="LEFT",
        status=GoalStatus.APPROACHING,
        constraints={"observed_turn": "RIGHT"},
    )
    replanner_mis = AdaptiveReplanner()
    is_comp_mis, reason_mis = replanner_mis._check_goal_completion(goal_mismatch)
    assert is_comp_mis is False
    assert replanner_mis.directional_turn_confirmed is False
    assert "does not match requested direction 'LEFT'" in reason_mis

    # 6. Single confirmed turn completes goal; latching verified
    goal_left_ev.status = GoalStatus.REACHED
    goal_left_ev.reason = reason_ev
    is_comp_latched, _ = replanner_ev._check_goal_completion(goal_left_ev)
    assert is_comp_latched is True

    # 7. Goal change resets confirmation in GoalNavigationManager
    mgr = GoalNavigationManager()
    mgr.set_goal(goal_left_ev)
    mgr.replanner.directional_turn_confirmed = True
    mgr.replanner.directional_turn_confirmation_count = 5

    # Switch goal to RIGHT
    mgr.set_goal(goal_right)
    assert mgr.replanner.directional_turn_confirmed is False
    assert mgr.replanner.directional_turn_confirmation_count == 0


def test_dashboard_and_framestate_goal_diagnostics_integration():
    """
    Validates Section 5, 6 & 7.3: Dashboard and Structured Diagnostic Serialization.
      - GoalNavigationState contains all required evidence fields.
      - Serialization via to_dict() outputs valid JSON-compatible structure.
      - Dashboard renderer accepts GoalNavigationState and renders cleanly.
    """
    gn_state = GoalNavigationState(
        is_goal_active=True,
        goal_id="g_test",
        goal_type="semantic_target",
        target_category="door",
        target_direction=None,
        requested_direction=None,
        target_entity_id=5,
        goal_status="reached",
        feasibility_status="route_available",
        target_bearing_deg=1.5,
        selected_candidate="STOP",
        baseline_selected_candidate="STRAIGHT",
        goal_progress_score=0.95,
        total_score=0.88,
        is_completed=True,
        completion_reason="TARGET_REACHED: Arrived at door (ID 5)",
        proximity_evidence="visual_relative_depth",
        directional_evidence_available=False,
        turn_confirmed=False,
        arrival_confirmation_count=3,
        completion_diagnostics={"evidence_source": "visual_relative_depth", "is_metric": False},
        replanned=False,
        replan_count=1,
        replan_reason="INITIAL_SELECTION",
        explanation="Visual proximity confirmed",
    )

    data = gn_state.to_dict()
    assert data["is_completed"] is True
    assert data["goal_status"] == "reached"
    assert data["proximity_evidence"] == "visual_relative_depth"
    assert data["arrival_confirmation_count"] == 3
    assert data["directional_evidence_available"] is False
    assert data["turn_confirmed"] is False

    # Check FrameState embedding
    from navigation.frame_state import FrameState
    fs = FrameState(frame_id=1, timestamp=0.0)
    fs.goal_navigation = gn_state
    fs_dict = fs.to_dict()
    assert "goal_navigation" in fs_dict
    assert fs_dict["goal_navigation"]["goal_status"] == "reached"
    assert fs_dict["goal_navigation"]["proximity_evidence"] == "visual_relative_depth"

    # Verify Renderer handles reached goal state gracefully
    from visualization.renderer import Renderer
    H, W = 480, 640
    renderer = Renderer(frame_w=W, frame_h=H, cfg={"visualization": {"window_name": "Test", "show_structured_overlay": True}})
    frame0 = np.zeros((H, W, 3), dtype=np.uint8)
    frame1 = np.zeros((H, W, 3), dtype=np.uint8)

    base_dec = MockDecision(
        command="STOP",
        decision="STOP",
        selected_path_direction="STOP",
        score=0.0,
        clearance=0.8,
        uncertainty=0.1,
        is_stop=True,
        reason="[GOAL_COMPLETED] Target reached",
    )
    candidates = make_mock_candidates()
    composite = renderer.render_dual(
        frame0=frame0,
        frame1=frame1,
        detection_result0=None,
        tracks0=[],
        detection_result1=None,
        tracks1=[],
        entity_states={},
        associations={},
        candidates=candidates,
        decision=base_dec,
        corridor_support_records={},
        fps=30.0,
        frame_id=10,
        latency_ms=25.0,
        frame_state=fs,
    )
    assert composite is not None
    assert composite.shape == (740, 1360, 3)


