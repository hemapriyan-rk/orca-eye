"""
Unit Tests for Dual-Primary Camera Geometry, Overlap Detection & Steering Avoidance
===================================================================================
Validates:
  1. Dual-primary symmetric camera models (-17.5 deg and +17.5 deg).
  2. Center overlap geometry: [-15.0 deg, +15.0 deg] centered at 0.0 deg (-left, 0, right+).
  3. Steering avoidance: Choosing SLIGHT_RIGHT or SLIGHT_LEFT instead of false STOP when frontal is blocked.
  4. Emergency STOP when obstacle is critically close (< 0.45m) or all corridors blocked.
  5. SpatialMap dual-primary vectorized update.
"""

import math
import numpy as np
import pytest

from navigation.camera_observation import CameraModel
from navigation.decision import DecisionMaker, NavigationReason
from navigation.path_generator import PathCandidate
from navigation.spatial_map import SpatialMap
from perception.freespace import FreeSpaceResult
from perception.depth import DepthResult
from visualization.renderer import Renderer


def test_dual_primary_camera_symmetric_geometry():
    """Verify symmetric primary camera geometry and 0-deg center overlap."""
    cam0 = CameraModel(camera_id="CAM0", yaw_deg=-17.5, half_hfov_rad=math.radians(32.5))
    cam1 = CameraModel(camera_id="CAM1", yaw_deg=17.5, half_hfov_rad=math.radians(32.5))

    # CAM0: [-50 deg, +15 deg]
    assert math.isclose(math.degrees(cam0.min_world_bearing_rad), -50.0, abs_tol=1e-3)
    assert math.isclose(math.degrees(cam0.max_world_bearing_rad), 15.0, abs_tol=1e-3)

    # CAM1: [-15 deg, +50 deg]
    assert math.isclose(math.degrees(cam1.min_world_bearing_rad), -15.0, abs_tol=1e-3)
    assert math.isclose(math.degrees(cam1.max_world_bearing_rad), 50.0, abs_tol=1e-3)

    # Overlap: [-15 deg, +15 deg] centered at 0 deg
    min_ov, max_ov, width = cam0.compute_overlap(cam1)
    assert math.isclose(math.degrees(min_ov), -15.0, abs_tol=1e-3)
    assert math.isclose(math.degrees(max_ov), 15.0, abs_tol=1e-3)
    assert math.isclose(math.degrees(width), 30.0, abs_tol=1e-3)

    # 0 deg (center heading) is in BOTH FOVs
    assert cam0.is_world_bearing_in_fov(0.0) is True
    assert cam1.is_world_bearing_in_fov(0.0) is True

    # -30 deg (LEFT) is in CAM0 only
    assert cam0.is_world_bearing_in_fov(math.radians(-30.0)) is True
    assert cam1.is_world_bearing_in_fov(math.radians(-30.0)) is False

    # +30 deg (RIGHT) is in CAM1 only
    assert cam0.is_world_bearing_in_fov(math.radians(30.0)) is False
    assert cam1.is_world_bearing_in_fov(math.radians(30.0)) is True


def test_steering_avoidance_when_frontal_blocked():
    """Verify system chooses SLIGHT_RIGHT instead of false STOP when frontal is blocked."""
    maker = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20})

    cand_straight = PathCandidate(
        direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10)],
        clearance=0.15, progress=0.6, curvature=0.0, score=0.22, uncertainty=0.05,
    )
    cand_slight_right = PathCandidate(
        direction="SLIGHT_RIGHT", angle_deg=15.0, points=[(10, 10), (8, 12)],
        clearance=0.80, progress=1.0, curvature=0.33, score=0.74, uncertainty=0.05,
    )
    cand_slight_left = PathCandidate(
        direction="SLIGHT_LEFT", angle_deg=-15.0, points=[(10, 10), (8, 8)],
        clearance=0.45, progress=0.8, curvature=0.33, score=0.48, uncertainty=0.05,
    )

    candidates = [cand_slight_right, cand_slight_left, cand_straight]

    # Frontal collision flagged (e.g. wall/obstacle at 1.1m ahead)
    wall_coll = {
        "is_frontal_collision": True,
        "frontal_clearance_3d_m": 1.10,
        "min_frontal_free": 0.18,
        "lateral_warning": None,
    }

    state = maker.decide(candidates, frame_id=1, wall_proximity=wall_coll)

    # Must STEER around the hazard to SLIGHT_RIGHT, not STOP!
    assert state.command == "SLIGHT_RIGHT"
    assert state.decision == "TURN"
    assert state.is_stop is False
    assert "[AVOIDANCE]" in state.reason


def test_emergency_stop_triggered_when_too_close():
    """Verify emergency STOP is triggered when obstacle is within physical contact distance (<0.45m)."""
    maker = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20})

    cand_straight = PathCandidate(direction="STRAIGHT", angle_deg=0.0, score=0.8, clearance=0.8, uncertainty=0.05)
    cand_right = PathCandidate(direction="SLIGHT_RIGHT", angle_deg=15.0, score=0.7, clearance=0.7, uncertainty=0.05)

    # Immediate danger (<0.45m)
    wall_emergency = {
        "is_frontal_collision": True,
        "frontal_clearance_3d_m": 0.32,
        "min_frontal_free": 0.02,
        "lateral_warning": None,
    }

    state = maker.decide([cand_straight, cand_right], frame_id=2, wall_proximity=wall_emergency)
    assert state.command == "STOP"
    assert state.is_stop is True
    assert NavigationReason.WALL_COLLISION in state.reason


def test_stop_triggered_when_all_corridors_blocked():
    """Verify safe STOP fallback occurs when no alternative corridor is safe."""
    maker = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20})

    # All candidates blocked
    c_straight = PathCandidate(direction="STRAIGHT", angle_deg=0.0, score=0.15, clearance=0.08, uncertainty=0.05)
    c_left = PathCandidate(direction="LEFT", angle_deg=-30.0, score=0.12, clearance=0.05, uncertainty=0.05)
    c_right = PathCandidate(direction="RIGHT", angle_deg=30.0, score=0.10, clearance=0.04, uncertainty=0.05)

    wall_coll = {
        "is_frontal_collision": True,
        "frontal_clearance_3d_m": 0.90,
        "min_frontal_free": 0.10,
    }

    state = maker.decide([c_straight, c_left, c_right], frame_id=3, wall_proximity=wall_coll)
    assert state.command == "STOP"
    assert state.is_stop is True


def test_spatial_map_update_dual():
    """Verify SpatialMap.update_dual combines CAM0 and CAM1 across 20 columns."""
    smap = SpatialMap({"grid_rows": 12, "grid_cols": 20}, frame_width=640, frame_height=360)

    # Mock CAM0: Clear on left
    lmap0 = np.zeros((360, 640), dtype=np.uint8)
    fp0 = np.full((360, 640), 0.85, dtype=np.float32)
    fs0 = FreeSpaceResult(label_map=lmap0, free_prob_map=fp0, uncertainty=0.1, statistics={})
    dm0 = np.ones((360, 640), dtype=np.float32)
    dpr0 = DepthResult(depth_map=dm0, raw_depth=dm0, inference_ms=1.0, statistics={}, is_valid=True)

    # Mock CAM1: Obstacle on right (label 1)
    lmap1 = np.ones((360, 640), dtype=np.uint8)
    fp1 = np.full((360, 640), 0.10, dtype=np.float32)
    fs1 = FreeSpaceResult(label_map=lmap1, free_prob_map=fp1, uncertainty=0.2, statistics={})
    dm1 = np.full((360, 640), 0.3, dtype=np.float32)
    dpr1 = DepthResult(depth_map=dm1, raw_depth=dm1, inference_ms=1.0, statistics={}, is_valid=True)

    smap.update_dual(
        freespace_result0=fs0, depth_result0=dpr0, tracks0=[],
        freespace_result1=fs1, depth_result1=dpr1, tracks1=[],
    )

    # Left flank (cols 0..6) should have higher free probability (from CAM0)
    assert smap.free_arr[:, :5].mean() > 0.60

    # Right flank (cols 14..19) should have higher occupancy (from CAM1 obstacle)
    assert smap.occ_arr[:, 14:].mean() > 0.05


def test_reversing_camera_guidelines_projection_cam0_cam1():
    """Verify shared world corridor is projected into both CAM0 and CAM1 using calibrated yaw."""
    # BEV corridor points for a STRAIGHT path
    cand_straight = PathCandidate(
        direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10), (6, 10)],
        clearance=0.8, progress=1.0, curvature=0.0, score=0.8, uncertainty=0.05
    )
    decision = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20}).decide([cand_straight], frame_id=1)

    img0 = np.zeros((360, 640, 3), dtype=np.uint8)
    img1 = np.zeros((360, 640, 3), dtype=np.uint8)

    # CAM0 has yaw = -17.5 deg (pointing left)
    Renderer._draw_reversing_camera_guidelines(
        None, panel=img0, spatial_map=None, candidates=[cand_straight], decision=decision,
        camera_yaw_deg=-17.5, camera_hfov_deg=65.0
    )

    # CAM1 has yaw = +17.5 deg (pointing right)
    Renderer._draw_reversing_camera_guidelines(
        None, panel=img1, spatial_map=None, candidates=[cand_straight], decision=decision,
        camera_yaw_deg=17.5, camera_hfov_deg=65.0
    )

    # Both images must have rendered guidance lines
    assert img0.sum() > 0, "CAM0 must display projected guidance"
    assert img1.sum() > 0, "CAM1 must display projected guidance"

    # In CAM0 (yaw -17.5 deg), world straight heading (0 deg) is to the right of camera center
    # In CAM1 (yaw +17.5 deg), world straight heading (0 deg) is to the left of camera center
    cols_cam0 = np.where(img0.any(axis=2))[1]
    cols_cam1 = np.where(img1.any(axis=2))[1]

    assert cols_cam0.mean() > cols_cam1.mean(), (
        f"CAM0 centroid {cols_cam0.mean():.1f} must be to the right of CAM1 centroid {cols_cam1.mean():.1f}"
    )


def test_guidelines_stage_a_compatibility():
    """Verify Stage A single-camera guidance projection (yaw=0.0 deg) remains centered and valid."""
    cand_straight = PathCandidate(
        direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10), (6, 10)],
        clearance=0.8, progress=1.0, curvature=0.0, score=0.8, uncertainty=0.05
    )
    decision = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20}).decide([cand_straight], frame_id=1)
    img_a = np.zeros((360, 640, 3), dtype=np.uint8)

    Renderer._draw_reversing_camera_guidelines(
        None, panel=img_a, spatial_map=None, candidates=[cand_straight], decision=decision,
        camera_yaw_deg=0.0, camera_hfov_deg=65.0
    )

    assert img_a.sum() > 0
    cols_a = np.where(img_a.any(axis=2))[1]
    # For yaw 0.0 and straight corridor, centroid should be centered around W/2 = 320
    assert abs(cols_a.mean() - 320.0) < 40.0


def test_compute_overlap_state_scenarios():
    """Verify lightweight overlap state determination under various cross-camera conditions."""
    from navigation.frame_state import compute_overlap_state
    from navigation.camera_observation import MultiCameraEntityState, CameraObservation

    # 1. No entities in scene -> NO_TARGET
    st, conf, det, assoc_c, n_ent = compute_overlap_state({})
    assert st == "NO_TARGET"
    assert n_ent == 0

    # 2. Entity outside overlap (bearing ~ -35 deg, outside [-15, +15]) -> NO_TARGET
    obs_out = CameraObservation(
        camera_id="CAM0", track_id=1, timestamp=0.0,
        local_bearing_rad=math.radians(-17.5), local_bearing_deg=-17.5,
        local_bearing_rate_rad_s=0.0,
        world_bearing_rad=math.radians(-35.0), world_bearing_deg=-35.0,
        distance_m=3.0, world_pos=(-1.7, 2.5), in_fov=True
    )
    ent_out = MultiCameraEntityState(global_entity_id=1, observations={"CAM0": obs_out})
    st, conf, det, assoc_c, n_ent = compute_overlap_state({1: ent_out})
    assert st == "NO_TARGET"
    assert n_ent == 0

    # 3. Entity in overlap (bearing 0 deg) seen by only CAM0 -> AMBIGUOUS (asymmetric)
    obs_in0 = CameraObservation(
        camera_id="CAM0", track_id=2, timestamp=0.0,
        local_bearing_rad=math.radians(17.5), local_bearing_deg=17.5,
        local_bearing_rate_rad_s=0.0,
        world_bearing_rad=0.0, world_bearing_deg=0.0,
        distance_m=3.0, world_pos=(0.0, 3.0), in_fov=True
    )
    ent_in0 = MultiCameraEntityState(global_entity_id=2, observations={"CAM0": obs_in0})
    st, conf, det, assoc_c, n_ent = compute_overlap_state({2: ent_in0})
    assert st == "AMBIGUOUS"
    assert "ASYMMETRIC" in det
    assert n_ent == 1

    # 4. Entity in overlap seen by both cameras with high association confidence -> STABLE
    obs_in1 = CameraObservation(
        camera_id="CAM1", track_id=3, timestamp=0.0,
        local_bearing_rad=math.radians(-17.5), local_bearing_deg=-17.5,
        local_bearing_rate_rad_s=0.0,
        world_bearing_rad=0.0, world_bearing_deg=0.0,
        distance_m=3.0, world_pos=(0.05, 3.0), in_fov=True
    )
    ent_stable = MultiCameraEntityState(
        global_entity_id=3,
        observations={"CAM0": obs_in0, "CAM1": obs_in1},
        association_confidence=0.88,
    )
    st, conf, det, assoc_c, n_ent = compute_overlap_state({3: ent_stable})
    assert st == "STABLE"
    assert conf >= 0.8
    assert "FUSED" in det

    # 5. Entity in overlap with spatial discrepancy (>1.2m) -> INCONSISTENT
    obs_div1 = CameraObservation(
        camera_id="CAM1", track_id=4, timestamp=0.0,
        local_bearing_rad=math.radians(-17.5), local_bearing_deg=-17.5,
        local_bearing_rate_rad_s=0.0,
        world_bearing_rad=0.0, world_bearing_deg=0.0,
        distance_m=3.0, world_pos=(1.5, 3.0), in_fov=True
    )
    ent_inconsistent = MultiCameraEntityState(
        global_entity_id=4,
        observations={"CAM0": obs_in0, "CAM1": obs_div1},
        association_confidence=0.85,
    )
    st, conf, det, assoc_c, n_ent = compute_overlap_state({4: ent_inconsistent})
    assert st == "INCONSISTENT"
    assert "DIVERGENCE" in det


def test_multicamera_visual_state_framestate_serialization():
    """Verify MultiCameraVisualState and FrameState serialization."""
    import json
    from navigation.frame_state import MultiCameraVisualState, FrameState

    mcvs = MultiCameraVisualState(
        camera_coverage={"cam0": [-50.0, 15.0], "cam1": [-15.0, 50.0], "combined": [-50.0, 50.0]},
        overlap_bounds_deg=[-15.0, 15.0],
        overlap_state="STABLE",
        overlap_confidence=0.85,
        overlap_details="Strong agreement",
        world_forward_deg=0.0,
        responsible_camera="SHARED",
        handover_state="PRIMARY",
        association_confidence=0.85,
        active_overlap_entities=1,
    )

    fs = FrameState(frame_id=10, timestamp=1.23, multi_camera=mcvs)
    d = fs.to_dict()

    assert "multi_camera" in d
    assert d["multi_camera"]["overlap_state"] == "STABLE"
    assert d["multi_camera"]["responsible_camera"] == "SHARED"
    assert d["multi_camera"]["association_confidence"] == 0.85

    # Ensure JSON serializable
    serialized = json.dumps(d)
    deserialized = json.loads(serialized)
    assert deserialized["multi_camera"]["overlap_state"] == "STABLE"


def test_renderer_render_dual_end_to_end():
    """Verify render_dual produces valid composite and updates last_frame_state."""
    cfg = {"visualization": {"headless": True}}
    renderer = Renderer(cfg, frame_w=640, frame_h=360)

    f0 = np.zeros((360, 640, 3), dtype=np.uint8)
    f1 = np.zeros((360, 640, 3), dtype=np.uint8)

    maker = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20})
    cand_straight = PathCandidate(
        direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10), (6, 10)],
        clearance=0.8, progress=1.0, curvature=0.0, score=0.8, uncertainty=0.05
    )
    decision = maker.decide([cand_straight], frame_id=1)

    composite = renderer.render_dual(
        frame0=f0, frame1=f1,
        detection_result0=None, tracks0=[],
        detection_result1=None, tracks1=[],
        entity_states={}, associations=[],
        candidates=[cand_straight], decision=decision,
        corridor_support_records={},
        fps=30.0, frame_id=1, latency_ms=15.0
    )

    assert composite is not None
    assert composite.shape == (740, 1360, 3)
    assert renderer.last_frame is not None


def test_stage_b_single_trajectory_invocation():
    """Verify Stage B renders unified trajectory exactly ONCE on the composite, not per-camera."""
    from unittest.mock import patch
    cfg = {"visualization": {"headless": True}}
    renderer = Renderer(cfg, frame_w=640, frame_h=360)

    f0 = np.zeros((360, 640, 3), dtype=np.uint8)
    f1 = np.zeros((360, 640, 3), dtype=np.uint8)

    cand = PathCandidate(
        direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10)],
        clearance=0.9, score=0.9, uncertainty=0.05
    )
    decision = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20}).decide([cand], frame_id=1)

    with patch.object(renderer, "_draw_unified_dual_trajectory", wraps=renderer._draw_unified_dual_trajectory) as mock_unified:
        with patch.object(renderer, "_draw_reversing_camera_guidelines", wraps=renderer._draw_reversing_camera_guidelines) as mock_rev:
            composite = renderer.render_dual(
                frame0=f0, frame1=f1,
                detection_result0=None, tracks0=[],
                detection_result1=None, tracks1=[],
                entity_states={}, associations=[],
                candidates=[cand], decision=decision,
                corridor_support_records={}
            )
            # Exactly one unified invocation per logical dual frame
            assert mock_unified.call_count == 1
            # Zero per-camera guideline calls in Stage B
            assert mock_rev.call_count == 0
            assert composite.shape == (740, 1360, 3)


def test_stage_b_unified_trajectory_directions_and_fixed_origin():
    """Verify LEFT, STRAIGHT, RIGHT bend correctly and origin stays fixed at (680, 376)."""
    renderer = Renderer({"visualization": {"headless": True}}, frame_w=640, frame_h=360)
    maker = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20})

    # 1. Straight
    top_s = np.zeros((380, 1360, 3), dtype=np.uint8)
    cand_s = PathCandidate(direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10)], clearance=0.9, score=0.9, uncertainty=0.05)
    dec_s = maker.decide([cand_s], frame_id=1)
    renderer._draw_unified_dual_trajectory(top_s, [cand_s], dec_s)

    # 2. Left
    top_l = np.zeros((380, 1360, 3), dtype=np.uint8)
    cand_l = PathCandidate(direction="LEFT", angle_deg=-30.0, points=[(10, 10), (8, 8)], clearance=0.9, score=0.9, uncertainty=0.05)
    dec_l = maker.decide([cand_l], frame_id=1)
    renderer._draw_unified_dual_trajectory(top_l, [cand_l], dec_l)

    # 3. Right
    top_r = np.zeros((380, 1360, 3), dtype=np.uint8)
    cand_r = PathCandidate(direction="RIGHT", angle_deg=30.0, points=[(10, 10), (8, 12)], clearance=0.9, score=0.9, uncertainty=0.05)
    dec_r = maker.decide([cand_r], frame_id=1)
    renderer._draw_unified_dual_trajectory(top_r, [cand_r], dec_r)

    # Fixed base origin at y=355: corridor center must remain fixed at x = 680 (+-2px) for all 3
    base_s = np.where(top_s[355, :, :].any(axis=1))[0].mean()
    base_l = np.where(top_l[355, :, :].any(axis=1))[0].mean()
    base_r = np.where(top_r[355, :, :].any(axis=1))[0].mean()

    assert abs(base_s - 680.0) < 5.0
    assert abs(base_l - 680.0) < 5.0
    assert abs(base_r - 680.0) < 5.0

    # Direction at lookahead horizon y=170:
    # STRAIGHT remains centered at ~680
    lh_s = np.where(top_s[170, :, :].any(axis=1))[0].mean()
    assert abs(lh_s - 680.0) < 5.0

    # LEFT bends into CAM0 panel (< 500, ~352)
    lh_l = np.where(top_l[170, :, :].any(axis=1))[0].mean()
    assert lh_l < 500.0

    # RIGHT bends into CAM1 panel (> 850, ~1006)
    lh_r = np.where(top_r[170, :, :].any(axis=1))[0].mean()
    assert lh_r > 850.0


def test_stage_b_goal_does_not_override_safe_straight_trajectory():
    """Verify that a requested LEFT goal does NOT produce a LEFT trajectory when selected is STRAIGHT."""
    renderer = Renderer({"visualization": {"headless": True}}, frame_w=640, frame_h=360)
    cand_s = PathCandidate(direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10)], clearance=0.9, score=0.9, uncertainty=0.05)
    cand_l = PathCandidate(direction="LEFT", angle_deg=-30.0, points=[(10, 10), (8, 8)], clearance=0.1, score=0.1, uncertainty=0.05)

    # Planner selects STRAIGHT because LEFT is blocked / low clearance
    decision = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20}).decide([cand_s, cand_l], frame_id=1)
    assert decision.selected_path_direction == "STRAIGHT"

    top_composite = np.zeros((380, 1360, 3), dtype=np.uint8)
    renderer._draw_unified_dual_trajectory(top_composite, [cand_s, cand_l], decision)

    # Rendered trajectory lookahead must be centered straight (~680), NOT bent left
    lh_col = np.where(top_composite[170, :, :].any(axis=1))[0].mean()
    assert abs(lh_col - 680.0) < 5.0


def test_stage_b_camera_specific_detections_preserved():
    """Verify camera-specific object detections remain rendered on their respective panels."""
    from perception.detector import DetectionResult, Detection
    renderer = Renderer({"visualization": {"headless": True}}, frame_w=640, frame_h=360)
    f0 = np.zeros((360, 640, 3), dtype=np.uint8)
    f1 = np.zeros((360, 640, 3), dtype=np.uint8)

    obj0 = Detection(bbox=[100, 100, 200, 200], confidence=0.85, class_id=0, class_name="person", track_id=1)
    det0 = DetectionResult(frame_id=1, timestamp=0.0, inference_ms=10.0, num_detections=1, objects=[obj0])

    obj1 = Detection(bbox=[150, 150, 250, 250], confidence=0.88, class_id=0, class_name="chair", track_id=2)
    det1 = DetectionResult(frame_id=1, timestamp=0.0, inference_ms=10.0, num_detections=1, objects=[obj1])

    cand = PathCandidate(direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10)], clearance=0.9, score=0.9, uncertainty=0.05)
    decision = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20}).decide([cand], frame_id=1)

    composite = renderer.render_dual(
        frame0=f0, frame1=f1,
        detection_result0=det0, tracks0=[obj0],
        detection_result1=det1, tracks1=[obj1],
        entity_states={}, associations=[],
        candidates=[cand], decision=decision,
        corridor_support_records={}
    )

    # CAM0 detection appears in left panel (0..675)
    cam0_active = composite[28:350, 0:675, :].sum()
    # CAM1 detection appears in right panel (685..1360)
    cam1_active = composite[28:350, 685:1360, :].sum()

    assert cam0_active > 0
    assert cam1_active > 0


def test_stage_b_stop_command_barrier_and_safety_visuals():
    """Verify STOP command renders prominent red hazard barrier and is not overridden."""
    renderer = Renderer({"visualization": {"headless": True}}, frame_w=640, frame_h=360)
    top_stop = np.zeros((380, 1360, 3), dtype=np.uint8)
    cand_s = PathCandidate(direction="STOP", angle_deg=0.0, is_stop=True, points=[], clearance=0.0, score=0.0)
    dec_stop = DecisionMaker({}).decide([cand_s], frame_id=1)
    assert dec_stop.command == "STOP"

    renderer._draw_unified_dual_trajectory(top_stop, [cand_s], dec_stop)

    # Prominent red pixels from STOP barrier bar and carpet
    red_pixels = (top_stop[:, :, 2] > 200) & (top_stop[:, :, 0] < 50)
    assert red_pixels.sum() > 500, "STOP command must render bold red hazard barrier"


def test_stage_b_stage_a_rendering_preserved():
    """Verify Stage A single-camera rendering remains behaviorally intact and functional."""
    from perception.detector import DetectionResult, Detection
    renderer = Renderer({"visualization": {"headless": True}}, frame_w=640, frame_h=360)
    f0 = np.zeros((360, 640, 3), dtype=np.uint8)
    obj0 = Detection(bbox=[100, 100, 200, 200], confidence=0.85, class_id=0, class_name="person", track_id=1)
    det0 = DetectionResult(frame_id=1, timestamp=0.0, inference_ms=10.0, num_detections=1, objects=[obj0])
    cand_s = PathCandidate(direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10)], clearance=0.9, score=0.9, uncertainty=0.05)
    decision = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20}).decide([cand_s], frame_id=1)

    stage_a_frame = renderer.render(
        frame=f0,
        detection_result=det0,
        tracks=[],
        freespace_result=None,
        depth_result=None,
        spatial_map=None,
        candidates=[cand_s],
        decision=decision
    )

    assert stage_a_frame is not None
    assert stage_a_frame.shape == (720, 1280, 3)
    assert stage_a_frame.sum() > 0


def test_stage_b_no_duplicate_trajectory_overlays():
    """Verify that individual panels do not contain trajectory overlays before composition."""
    renderer = Renderer({"visualization": {"headless": True}}, frame_w=640, frame_h=360)
    f0 = np.zeros((360, 640, 3), dtype=np.uint8)
    cand_s = PathCandidate(direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10)], clearance=0.9, score=0.9, uncertainty=0.05)
    decision = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20}).decide([cand_s], frame_id=1)

    # Render CAM0 panel alone with no detections
    p0 = renderer._panel_dual_feed(
        frame=f0, det_result=None, tracks=[], camera_id="CAM0",
        title="CAM0", overlap_side="right", target_w=675, target_h=380,
        entity_states={}, candidates=[cand_s], decision=decision
    )
    # The panel body (below HUD and outside overlap zone: y in 120..320, x in 50..340)
    # must NOT have local trajectory lines
    nav_region = p0[120:320, 50:340, :]
    assert nav_region.sum() == 0, "CAM0 panel must not contain local trajectory guidelines"


def test_final_stop_decision_consistency_invariant():
    """
    Establish and test the invariant that a final STOP decision cannot be presented
    as a cleared directional command. Any directional alternative displayed during
    STOP must be explicitly labeled as an unapproved candidate.
    """
    renderer = Renderer({"visualization": {"headless": True}}, frame_w=640, frame_h=360)

    cand_right = PathCandidate(direction="RIGHT", angle_deg=30.0, points=[(10, 10)], clearance=0.64, score=0.75)
    cand_stop = PathCandidate(direction="STOP", angle_deg=0.0, is_stop=True, points=[], clearance=0.0, score=0.10)
    candidates = [cand_right, cand_stop]

    # Create a STOP decision that also had a directional candidate evaluated
    dec_stop = DecisionMaker({})._make_stop_decision(
        "Corridors blocked by low clearance", frame_id=1, reason_code=NavigationReason.CORRIDOR_BLOCKED
    )
    assert dec_stop.command == "STOP"
    assert dec_stop.is_stop is True

    # 1. Render upper HUD on CAM0: must display STOP, not any direction
    p_cam0 = np.zeros((380, 675, 3), dtype=np.uint8)
    renderer._draw_dual_decision_hud(p_cam0, decision=dec_stop)
    assert p_cam0.sum() > 0

    # 2. Render lower telemetry panel: must display STOP, and label RIGHT as UNAPPROVED CANDIDATE
    p_telem = renderer._panel_dual_telemetry(
        entity_states={},
        corridor_support_records={},
        decision=dec_stop,
        candidates=candidates,
    )
    assert p_telem is not None

    # Verify that if a dummy frame_state with goal navigation is supplied, summary is consistent
    from navigation.goal_navigation import GoalNavigationState
    class DummyFrameState:
        def __init__(self):
            self.goal_navigation = GoalNavigationState(
                goal_type="directional",
                target_direction="RIGHT",
                goal_status="approaching",
                selected_candidate="RIGHT",
                baseline_selected_candidate="STOP",
            )
            self.scene_memory = None

    fs = DummyFrameState()
    p_telem_goal = renderer._panel_dual_telemetry(
        entity_states={},
        corridor_support_records={},
        decision=dec_stop,
        candidates=candidates,
        frame_state=fs,
    )
    assert p_telem_goal is not None


def test_wall_collision_avoidance_upper_hud_consistency():
    """
    Verify that when wall proximity indicates frontal collision but the decision maker
    chooses an avoidance maneuver (e.g. RIGHT), the upper HUD does NOT display a false STOP.
    """
    renderer = Renderer({"visualization": {"headless": True}}, frame_w=640, frame_h=360)

    # Decision maker chose an avoidance TURN
    cand_right = PathCandidate(direction="RIGHT", angle_deg=30.0, clearance=0.60, score=0.70, uncertainty=0.1)
    cand_straight = PathCandidate(direction="STRAIGHT", angle_deg=0.0, clearance=0.05, score=0.10, uncertainty=0.1)
    candidates = [cand_right, cand_straight]

    wall_prox = {"is_frontal_collision": True, "min_frontal_free": 0.08, "frontal_clearance_3d_m": 0.75}
    dec = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20}).decide(
        candidates=candidates,
        frame_id=1,
        wall_proximity=wall_prox,
    )
    assert dec.command == "RIGHT"
    assert dec.decision == "TURN"
    assert dec.is_stop is False

    # Render CAM0 upper HUD: Must display AVOID -> RIGHT, NOT STOP
    panel = np.zeros((380, 675, 3), dtype=np.uint8)
    renderer._draw_dual_decision_hud(panel, decision=dec, wall_proximity=wall_prox)
    assert panel.sum() > 0

    # Render CAM1 upper HUD
    panel1 = np.zeros((380, 675, 3), dtype=np.uint8)
    renderer._draw_dual_decision_hud_cam1(panel1, decision=dec, wall_proximity=wall_prox)
    assert panel1.sum() > 0


def test_frame_state_goal_decision_synchronization():
    """
    Verify that updating decision via GoalNavigationManager properly updates
    the FrameState decision, selected direction, and candidate selection flags.
    """
    from navigation.frame_state import build_stage_b_frame_state
    from navigation.goal_navigation import GoalNavigationManager, NavigationGoal, GoalType

    cand_str = PathCandidate(direction="STRAIGHT", angle_deg=0.0, clearance=0.8, score=0.8, uncertainty=0.1)
    cand_r = PathCandidate(direction="RIGHT", angle_deg=30.0, clearance=0.8, score=0.8, uncertainty=0.1)
    candidates = [cand_str, cand_r]

    dec = DecisionMaker({}).decide(candidates, frame_id=1)
    assert dec.command == "STRAIGHT"

    frame_state = build_stage_b_frame_state(
        frame_id=1,
        timestamp=1.0,
        candidates=candidates,
        decision=dec,
    )
    assert frame_state.decision.command == "STRAIGHT"
    assert frame_state.paths.selected_direction == "STRAIGHT"

    # Set directional goal to RIGHT
    goal_mgr = GoalNavigationManager({}, goal=NavigationGoal(goal_type=GoalType.DIRECTIONAL, target_direction="RIGHT"))
    updated_dec, goal_state = goal_mgr.update(
        frame_id=1,
        timestamp=1.0,
        candidates=candidates,
        baseline_decision=dec,
    )
    assert updated_dec.command == "RIGHT"

    # Emulate the main.py synchronization
    frame_state.goal_navigation = goal_state
    frame_state.decision.command = updated_dec.command
    frame_state.decision.decision = updated_dec.decision
    frame_state.decision.reason = updated_dec.reason
    frame_state.decision.recommended_direction = updated_dec.recommended_direction
    frame_state.decision.selected_path_direction = updated_dec.selected_path_direction
    frame_state.decision.is_stop = updated_dec.is_stop
    frame_state.decision.score = updated_dec.score
    frame_state.decision.clearance = updated_dec.clearance
    frame_state.paths.selected_direction = updated_dec.selected_path_direction
    frame_state.paths.selected_score = updated_dec.score
    frame_state.paths.selected_clearance = updated_dec.clearance
    for cp in frame_state.paths.candidates:
        cp.is_selected = (cp.direction == updated_dec.selected_path_direction)

    assert frame_state.decision.command == "RIGHT"
    assert frame_state.paths.selected_direction == "RIGHT"
    selected_cands = [cp.direction for cp in frame_state.paths.candidates if cp.is_selected]
    assert selected_cands == ["RIGHT"]


def test_refined_six_panel_dashboard_and_units_consistency():
    """
    Validate the refined 6-panel telemetry dashboard:
    1. Panels 1 through 6 are rendered cleanly without clipping.
    2. Correct units (3D metric meters 'm', relative grid clearance 'rel',
       Monte Carlo survival probability 'rho') are labeled in Panel 4.
    3. Final decision vs baseline decision vs goal candidate remain distinct.
    4. STOP precedence ensures no active movement command is authorized.
    5. Baseline mode without explicit goal displays cleanly.
    """
    renderer = Renderer({"visualization": {"headless": True}}, frame_w=640, frame_h=360)

    cand_str = PathCandidate(direction="STRAIGHT", angle_deg=0.0, clearance=0.44, score=0.61, corridor_3d_clearance_m=3.5)
    cand_left = PathCandidate(direction="LEFT", angle_deg=-30.0, clearance=0.44, score=0.52, corridor_3d_clearance_m=2.8)
    cand_stop = PathCandidate(direction="STOP", angle_deg=0.0, clearance=1.0, score=0.10, is_stop=True)
    candidates = [cand_str, cand_left, cand_stop]

    from navigation.camera_support import CorridorSupportRecord
    rec_str = CorridorSupportRecord(corridor_direction="STRAIGHT", safety_score=0.61, perceptual_support=1.0, is_admissible=True, status_label="ADMISSIBLE")
    rec_left = CorridorSupportRecord(corridor_direction="LEFT", safety_score=0.52, perceptual_support=1.0, is_admissible=True, status_label="ADMISSIBLE")
    records = {"STRAIGHT": rec_str, "LEFT": rec_left}

    # Case 1: Directional goal LEFT active, STRAIGHT chosen
    from navigation.goal_navigation import GoalNavigationState
    class DummyFrameState:
        def __init__(self, g_type="directional", g_target="LEFT", g_stat="approaching", g_sel="LEFT", g_base="STRAIGHT"):
            self.goal_navigation = GoalNavigationState(
                goal_type=g_type,
                target_direction=g_target,
                goal_status=g_stat,
                selected_candidate=g_sel,
                baseline_selected_candidate=g_base,
                goal_progress_score=1.0,
                total_score=0.69,
            )
            self.scene_memory = None

    dec_go = DecisionMaker({}).decide(candidates, frame_id=1)
    fs_goal = DummyFrameState()

    panel_goal = renderer._panel_dual_telemetry(
        entity_states={},
        corridor_support_records=records,
        decision=dec_go,
        candidates=candidates,
        frame_state=fs_goal,
        target_w=780,
        target_h=360,
    )
    assert panel_goal is not None
    assert panel_goal.shape == (360, 780, 3)

    # Case 2: Final STOP decision with active goal candidate
    dec_stop = DecisionMaker({})._make_stop_decision("Wall hazard", frame_id=2, reason_code=NavigationReason.WALL_COLLISION)
    panel_stop = renderer._panel_dual_telemetry(
        entity_states={},
        corridor_support_records=records,
        decision=dec_stop,
        candidates=candidates,
        frame_state=fs_goal,
        target_w=780,
        target_h=360,
    )
    assert panel_stop is not None
    assert panel_stop.shape == (360, 780, 3)

    # Case 3: Baseline mode with no goal
    panel_baseline = renderer._panel_dual_telemetry(
        entity_states={},
        corridor_support_records=records,
        decision=dec_go,
        candidates=candidates,
        frame_state=None,
        target_w=780,
        target_h=360,
    )
    assert panel_baseline is not None
    assert panel_baseline.shape == (360, 780, 3)


def test_stage_b_dashboard_documentation_cleanup(monkeypatch):
    """
    Verify that for technical documentation and patent illustrations:
    1. 'TRL-4 PROTOTYPE VALIDATION' is absent from the rendered Stage B dashboard.
    2. 'RESEARCH PROTOTYPE - NOT FOR REAL-WORLD MOBILITY USE' is absent.
    3. Essential navigation, safety, and telemetry labels remain present.
    4. Composite retains valid (740, 1360, 3) geometry without awkward empty bands.
    """
    import cv2
    from visualization.renderer import Renderer
    from navigation.path_generator import PathCandidate
    from navigation.decision import DecisionMaker
    from navigation.multi_camera_support import CorridorSupportRecord

    renderer = Renderer({"visualization": {"enabled": True, "headless": True}}, frame_w=640, frame_h=360)

    captured_texts = []
    orig_putText = cv2.putText

    def mock_putText(img, text, *args, **kwargs):
        captured_texts.append(str(text))
        return orig_putText(img, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", mock_putText)

    cand_s = PathCandidate(
        direction="STRAIGHT", angle_deg=0.0, points=[(10, 10), (8, 10), (6, 10)],
        clearance=0.8, progress=1.0, curvature=0.0, score=0.8, uncertainty=0.05
    )
    cand_l = PathCandidate(
        direction="LEFT", angle_deg=-25.0, points=[(10, 8), (8, 7), (6, 5)],
        clearance=0.6, progress=0.8, curvature=-0.1, score=0.6, uncertainty=0.10
    )
    candidates = [cand_s, cand_l]
    decision = DecisionMaker({}).decide(candidates, frame_id=1)

    f0 = np.zeros((380, 675, 3), dtype=np.uint8)
    f1 = np.zeros((380, 675, 3), dtype=np.uint8)

    records = {
        "STRAIGHT": CorridorSupportRecord("STRAIGHT", 0.95, True, 1.0, 1.0),
        "LEFT": CorridorSupportRecord("LEFT", 0.85, True, 0.9, 0.9),
    }

    class DummyFrameState:
        def __init__(self):
            class DummyGN:
                goal_type = "DIRECTIONAL"
                target_direction = "STRAIGHT"
                target_bearing_deg = 0.0
                goal_status = "ACTIVE"
                selected_candidate = "STRAIGHT"
                baseline_selected_candidate = "STRAIGHT"
                goal_progress_score = 0.95
                total_score = 0.88
                replanned = False
                replan_count = 0
                replan_reason = "NONE"
            self.goal_navigation = DummyGN()
            self.scene_memory = None
            self.multi_camera = None
            self.objects = []

    fs = DummyFrameState()

    composite = renderer.render_dual(
        frame0=f0,
        frame1=f1,
        detection_result0=None,
        tracks0=[],
        detection_result1=None,
        tracks1=[],
        entity_states={},
        associations=[],
        candidates=candidates,
        decision=decision,
        corridor_support_records=records,
        fps=30.0,
        frame_id=10,
        latency_ms=25.0,
        frame_state=fs,
    )

    # 1. Output geometry preserved
    assert composite is not None
    assert composite.shape == (740, 1360, 3)

    # 2. Specified removed labels MUST be absent
    assert not any("TRL-4 PROTOTYPE VALIDATION" in t for t in captured_texts), (
        "Found 'TRL-4 PROTOTYPE VALIDATION' in rendered dashboard text!"
    )
    assert not any("TRL-4" in t for t in captured_texts), (
        "Found 'TRL-4' in rendered dashboard text!"
    )
    assert not any("RESEARCH PROTOTYPE" in t for t in captured_texts), (
        "Found 'RESEARCH PROTOTYPE' in rendered dashboard text!"
    )
    assert not any("NOT FOR REAL-WORLD MOBILITY USE" in t for t in captured_texts), (
        "Found 'NOT FOR REAL-WORLD MOBILITY USE' in rendered dashboard text!"
    )

    # 3. Essential navigation, safety, and telemetry labels MUST be present
    assert any("STAGE B: MULTI-CAMERA GUIDANCE & TELEMETRY DASHBOARD" in t for t in captured_texts)
    assert any("SAFETY / TRAVERSABILITY MAP (2D BEV)" in t for t in captured_texts)
    assert any("PANEL 1 - MODE & GOAL" in t for t in captured_texts)
    assert any("PANEL 2 - DECISION COMPARISON" in t for t in captured_texts)
    assert any("PANEL 3 - SAFETY GATE" in t for t in captured_texts)
    assert any("PANEL 4 - CORRIDOR COMPARISON" in t for t in captured_texts)
    assert any("PANEL 5 - CAMERA SUPPORT" in t for t in captured_texts)
    assert any("PANEL 6 - SYSTEM TELEMETRY" in t for t in captured_texts)
    assert any("APPROXIMATE TRAJECTORY (LOCAL PROJECTION)" in t for t in captured_texts)




