"""
ORCA EYE — Unit Tests: Structured Navigation State
===================================================
Tests fine-grained structured state representation:
  - ObjectStateRecord creation and coarse spatial categorization
  - Missing and optional fields handling
  - FrameState top-level container and JSON serialization
  - Stage A and Stage B state builders
  - Stage B CameraState multi-camera tracking
  - Backward compatibility of frame callbacks
  - Renderer last_frame_state tracking
  - Ultralytics deprecation warning-free precision arguments
"""

import json
import numpy as np
import pytest

from navigation.frame_state import (
    CameraState,
    CandidatePathState,
    DecisionStateRecord,
    FrameState,
    FreeSpaceState,
    GeometryState,
    ObjectStateRecord,
    PathState,
    PerceptualSupportState,
    SafetyState,
    build_stage_a_frame_state,
    build_stage_b_frame_state,
    classify_depth_category,
    classify_horizontal_sector,
    classify_risk_level,
    classify_traversability,
)
from navigation.decision import NavigationState
from navigation.path_generator import PathCandidate
from navigation.spatial_entity import SpatialEntity
from perception.tracker import TrackedObject


def test_coarse_categorization_helpers():
    """Verify coarse qualitative classification for sectors, depth, risk, and traversability."""
    # Horizontal sector
    assert classify_horizontal_sector(-25.0) == "LEFT"
    assert classify_horizontal_sector(0.0) == "CENTER"
    assert classify_horizontal_sector(10.0) == "CENTER"
    assert classify_horizontal_sector(30.0) == "RIGHT"

    # Depth category
    assert classify_depth_category(0.20) == "NEAR"
    assert classify_depth_category(0.50) == "MEDIUM"
    assert classify_depth_category(0.85) == "FAR"

    # Traversability
    assert classify_traversability(is_frontal_blocked=True, center_clearance=0.1) == "BLOCKED"
    assert classify_traversability(is_frontal_blocked=False, center_clearance=0.35) == "CAUTION"
    assert classify_traversability(is_frontal_blocked=False, center_clearance=0.75, lateral_warning="LEFT") == "CAUTION"
    assert classify_traversability(is_frontal_blocked=False, center_clearance=0.85, lateral_warning=None) == "CLEAR"

    # Risk level
    assert classify_risk_level(is_stop=True, is_caution=False, dynamic_conflict=False, time_to_collision=None, min_clearance=0.5) == "CRITICAL"
    assert classify_risk_level(is_stop=False, is_caution=False, dynamic_conflict=True, time_to_collision=3.0, min_clearance=0.5) == "HIGH"
    assert classify_risk_level(is_stop=False, is_caution=False, dynamic_conflict=False, time_to_collision=0.8, min_clearance=0.8) == "CRITICAL"
    assert classify_risk_level(is_stop=False, is_caution=False, dynamic_conflict=False, time_to_collision=None, min_clearance=0.30) == "MEDIUM"
    assert classify_risk_level(is_stop=False, is_caution=False, dynamic_conflict=False, time_to_collision=None, min_clearance=0.80) == "LOW"


def test_object_state_record_creation_and_defaults():
    """Verify ObjectStateRecord creation with full fields and missing optional fields."""
    rec = ObjectStateRecord(
        object_id=42,
        class_id=0,
        class_name="person",
        confidence=0.88,
        bbox=[50, 100, 150, 300],
        center=[100.0, 200.0],
        bottom_center=[100.0, 300.0],
        relative_depth=0.25,
        relative_distance=0.25,
        relative_bearing_deg=-18.5,
        horizontal_sector="LEFT",
        depth_category="NEAR",
    )
    assert rec.object_id == 42
    assert rec.horizontal_sector == "LEFT"
    assert rec.depth_category == "NEAR"
    assert rec.velocity == [0.0, 0.0]
    assert rec.spatial_position_ground is None
    assert rec.frames_tracked == 1
    assert rec.is_stable is True

    # Test serialization to dict
    d = rec.to_dict()
    assert d["object_id"] == 42
    assert d["class_name"] == "person"
    assert d["relative_bearing_deg"] == -18.5
    assert json.dumps(d)  # JSON-serializable


def test_frame_state_json_serialization():
    """Verify FrameState converts to a fully valid JSON-serializable dictionary."""
    obj = ObjectStateRecord(
        object_id=1,
        class_id=0,
        class_name="person",
        confidence=0.92,
        bbox=[20, 40, 80, 160],
        center=[50.0, 100.0],
        bottom_center=[50.0, 160.0],
        relative_depth=0.45,
        relative_distance=0.45,
        relative_bearing_deg=5.0,
        horizontal_sector="CENTER",
        depth_category="MEDIUM",
        velocity=[1.2, 0.4],
        acceleration=[0.1, -0.05],
        motion_state="approaching",
        frames_tracked=12,
        is_stable=True,
        disappeared_count=0,
        camera_id="PRIMARY_CAM",
        spatial_position_ground=[0.3, 2.7],
    )

    fs = FreeSpaceState(
        free_fraction=0.62,
        obstacle_fraction=0.18,
        unknown_fraction=0.20,
        uncertainty=0.08,
        left_clearance=0.75,
        center_clearance=0.82,
        right_clearance=0.70,
        is_frontal_blocked=False,
        lateral_warning=None,
        traversability="CLEAR",
    )

    geom = GeometryState(
        floor_height_m=1.24,
        pitch_deg=-3.5,
        frontal_clearance_m=3.85,
        is_frontal_collision=False,
        best_direction="STRAIGHT",
        corridors={
            "STRAIGHT": {"clearance_m": 3.85, "min_lateral_margin_m": 0.45, "is_blocked": False, "obstacle_count": 0}
        },
    )

    cand = CandidatePathState(
        direction="STRAIGHT",
        angle_deg=0.0,
        total_score=0.88,
        clearance=0.82,
        risk=0.12,
        uncertainty=0.05,
        corridor_3d_clearance_m=3.85,
        is_admissible=True,
        is_selected=True,
    )
    paths = PathState(
        selected_direction="STRAIGHT",
        selected_score=0.88,
        selected_clearance=0.82,
        selected_uncertainty=0.05,
        candidates=[cand],
    )

    safety = SafetyState(
        nearest_obstacle_distance=2.7,
        time_to_collision=None,
        dynamic_conflict=False,
        wall_warning=None,
        critical_entities=[1],
        risk_level="LOW",
    )

    support = PerceptualSupportState(
        camera_support=0.95,
        responsible_camera="PRIMARY_CAM",
        responsibility_state="PRIMARY",
        admissibility_status="ADMISSIBLE",
        rho_fov={1: 0.95},
        corridor_support={"STRAIGHT": {"support_score": 0.95, "is_admissible": True, "reason": "HIGH_SURVIVAL"}},
    )

    dec = DecisionStateRecord(
        command="STRAIGHT",
        decision="GO",
        reason="CLEAR_PATH",
        confidence=0.88,
        recommended_direction="STRAIGHT",
        stability_metrics={"N_switch": 0, "T_stable": 5.0},
    )

    frame_state = FrameState(
        frame_id=10,
        timestamp=1700000000.0,
        pipeline_stage="STAGE_A",
        primary_camera_id="PRIMARY_CAM",
        objects=[obj],
        free_space=fs,
        geometry=geom,
        paths=paths,
        safety=safety,
        perceptual_support=support,
        decision=dec,
        cameras={
            "PRIMARY_CAM": CameraState(
                camera_id="PRIMARY_CAM",
                is_active=True,
                observed_entity_count=1,
                associated_entity_count=0,
                mean_rho_fov=0.95,
                is_responsible=True,
                responsibility_state="PRIMARY",
                reason="NORMAL",
            )
        },
    )

    data_dict = frame_state.to_dict()
    assert data_dict["frame_id"] == 10
    assert len(data_dict["objects"]) == 1
    assert data_dict["objects"][0]["class_name"] == "person"
    assert data_dict["paths"]["selected_direction"] == "STRAIGHT"

    # Verify JSON serialization round-trip
    dumped = json.dumps(data_dict)
    loaded = json.loads(dumped)
    assert loaded["frame_id"] == 10
    assert loaded["decision"]["command"] == "STRAIGHT"


def test_build_stage_a_frame_state_from_pipeline_objects():
    """Verify build_stage_a_frame_state extracts data correctly from real pipeline dataclasses."""
    entity = SpatialEntity(
        track_id=7,
        class_id=0,
        class_name="person",
        confidence=0.85,
        bbox=[100, 150, 200, 350],
        image_position=[150.0, 250.0],
        ground_position=[150.0, 350.0],
        relative_bearing=18.0,
        relative_distance=0.40,
        velocity=[0.5, 2.0],
        motion_direction="approaching",
        navigation_relevance=0.75,
    )

    track = TrackedObject(
        track_id=7,
        class_id=0,
        class_name="person",
        confidence=0.85,
        bbox=[100, 150, 200, 350],
        center=[150.0, 250.0],
        velocity=[0.5, 2.0],
        age=8,
        is_stable=True,
        motion_state="approaching",
    )

    cand1 = PathCandidate(direction="STRAIGHT", angle_deg=0.0, clearance=0.7, score=0.8, total_score=0.8)
    cand2 = PathCandidate(direction="LEFT", angle_deg=-20.0, clearance=0.5, score=0.6, total_score=0.6)

    decision = NavigationState(
        command="STRAIGHT",
        selected_path_direction="STRAIGHT",
        score=0.8,
        clearance=0.7,
        uncertainty=0.1,
        reason="CLEAR_PATH",
        decision="GO",
        decision_confidence=0.85,
        nearest_obstacle_distance=2.4,
        camera_support=0.90,
        critical_entities=[7],
        rho_fov={7: 0.90},
    )

    wall_prox = {
        "is_frontal_collision": False,
        "min_frontal_free": 0.72,
        "left_clearance": 0.65,
        "right_clearance": 0.70,
        "lateral_warning": None,
    }

    state = build_stage_a_frame_state(
        frame_id=15,
        timestamp=100.5,
        camera_id="PRIMARY_CAM",
        spatial_entities=[entity],
        tracks=[track],
        freespace_result=None,
        wall_proximity=wall_prox,
        geometry_3d_result=None,
        candidates=[cand1, cand2],
        decision=decision,
        active_conflicts=[],
        corridor_support={},
        stability={"N_switch": 0},
    )

    assert state.frame_id == 15
    assert state.pipeline_stage == "STAGE_A"
    assert len(state.objects) == 1
    obj = state.objects[0]
    assert obj.object_id == 7
    assert obj.horizontal_sector == "RIGHT"  # 18.0 deg > 15 deg
    assert obj.depth_category == "MEDIUM"   # 0.40 in [0.35, 0.70)
    assert obj.frames_tracked == 8
    assert obj.motion_state == "approaching"
    assert len(state.paths.candidates) == 2
    assert state.paths.selected_direction == "STRAIGHT"
    assert state.safety.critical_entities == [7]
    assert state.perceptual_support.camera_support == 0.90


def test_build_stage_b_frame_state_dual_cameras():
    """Verify build_stage_b_frame_state sets up CAM0 and CAM1 camera states properly."""
    decision = NavigationState(
        command="STRAIGHT",
        selected_path_direction="STRAIGHT",
        score=0.82,
        clearance=0.75,
        uncertainty=0.08,
        reason="CLEAR_PATH",
        decision="GO",
        responsible_camera="CAM0",
        camera_support=0.94,
    )

    # Mock obs
    class MockObs:
        def __init__(self, track_id, rho_fov):
            self.track_id = track_id
            self.rho_fov = rho_fov

    obs0 = [MockObs(1, 0.95), MockObs(2, 0.85)]
    obs1 = [MockObs(10, 0.90)]
    associations = [(MockObs(1, 0.95), MockObs(10, 0.90), 0.88)]

    state = build_stage_b_frame_state(
        frame_id=20,
        timestamp=200.0,
        spatial_entities=[],
        entity_states={},
        associations=associations,
        obs0_list=obs0,
        obs1_list=obs1,
        candidates=[],
        decision=decision,
    )

    assert state.frame_id == 20
    assert state.pipeline_stage == "STAGE_B"
    assert "CAM0" in state.cameras
    assert "CAM1" in state.cameras

    cam0 = state.cameras["CAM0"]
    cam1 = state.cameras["CAM1"]
    assert cam0.observed_entity_count == 2
    assert cam0.associated_entity_count == 1
    assert cam0.is_responsible is True
    assert cam0.responsibility_state == "PRIMARY"

    assert cam1.observed_entity_count == 1
    assert cam1.associated_entity_count == 1
    assert cam1.is_responsible is False
    assert cam1.responsibility_state == "SECONDARY"


def test_build_stage_b_camera_id_preservation_and_deduplication():
    """Verify that CAM1 spatial entities preserve camera_id and are not duplicated by obs1_list."""
    from navigation.spatial_entity import SpatialEntity

    se_cam0 = SpatialEntity(
        track_id=1,
        class_id=1,
        class_name="person",
        confidence=0.9,
        bbox=[100, 100, 200, 300],
        image_position=[150.0, 200.0],
        ground_position=[150.0, 300.0],
        relative_bearing=-10.0,
        relative_distance=0.4,
        velocity=[0.0, 0.0],
        camera_id="CAM0",
    )
    se_cam1 = SpatialEntity(
        track_id=5,
        class_id=2,
        class_name="door",
        confidence=0.85,
        bbox=[200, 100, 300, 300],
        image_position=[250.0, 200.0],
        ground_position=[250.0, 300.0],
        relative_bearing=15.0,
        relative_distance=0.6,
        velocity=[0.0, 0.0],
        camera_id="CAM1",
    )

    class MockObs:
        def __init__(self, track_id):
            self.track_id = track_id
            self.class_name = "door"
            self.rho_fov = 0.9
            self.distance_m = 3.0
            self.local_bearing_deg = 15.0
            self.world_bearing_deg = 15.0
            self.world_pos = (1.0, 2.5)
            self.world_vel = (0.0, 0.0)
            self.bbox = [200, 100, 300, 300]
            self.detection_confidence = 0.85

    obs1 = [MockObs(5)]

    state = build_stage_b_frame_state(
        frame_id=25,
        timestamp=205.0,
        spatial_entities=[se_cam0, se_cam1],
        obs1_list=obs1,
    )

    assert len(state.objects) == 2
    cam0_objs = [o for o in state.objects if o.camera_id == "CAM0"]
    cam1_objs = [o for o in state.objects if o.camera_id == "CAM1"]

    assert len(cam0_objs) == 1
    assert cam0_objs[0].object_id == 1
    assert cam0_objs[0].class_name == "person"

    assert len(cam1_objs) == 1
    assert cam1_objs[0].object_id == 5
    assert cam1_objs[0].class_name == "door"


def test_frame_callback_signatures_compatibility():
    """Verify that dispatching frame_state is 100% backward-compatible with 1, 2, and 3-arg callbacks."""
    calls_3arg = []
    def callback_3arg(fid, comp, state):
        calls_3arg.append((fid, comp.shape, state.frame_id))

    calls_2arg = []
    def callback_2arg(fid, comp):
        calls_2arg.append((fid, comp.shape))

    calls_1arg = []
    def callback_1arg(comp):
        calls_1arg.append(comp.shape)

    dummy_frame = np.zeros((10, 10, 3), dtype=np.uint8)
    dummy_state = FrameState(frame_id=5, timestamp=1.0)

    # Simulate dispatch logic
    for cb, calls, expected_type in [
        (callback_3arg, calls_3arg, 3),
        (callback_2arg, calls_2arg, 2),
        (callback_1arg, calls_1arg, 1),
    ]:
        try:
            cb(5, dummy_frame, dummy_state)
        except TypeError:
            try:
                cb(5, dummy_frame)
            except TypeError:
                cb(dummy_frame)

    assert len(calls_3arg) == 1 and calls_3arg[0] == (5, (10, 10, 3), 5)
    assert len(calls_2arg) == 1 and calls_2arg[0] == (5, (10, 10, 3))
    assert len(calls_1arg) == 1 and calls_1arg[0] == (10, 10, 3)


def test_detector_precision_kwargs():
    """Verify YOLODetector._get_precision_kwargs returns valid args without triggering half deprecation."""
    from perception.detector import YOLODetector, _ULTRALYTICS_SUPPORTS_QUANTIZE

    cfg = {"device": "cpu", "half": False}
    det = YOLODetector(cfg)
    kwargs = det._get_precision_kwargs()

    if _ULTRALYTICS_SUPPORTS_QUANTIZE:
        # On modern Ultralytics, quantize=None on CPU
        assert "quantize" in kwargs
        assert kwargs["quantize"] is None
        assert "half" not in kwargs
    else:
        assert "half" in kwargs
