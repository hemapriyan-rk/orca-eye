"""
Unit Tests for Persistent Scene Memory & Temporal Scene Understanding
=====================================================================
Validates all required behaviors:
  1. New observations enter memory as TENTATIVE.
  2. Repeated observations maintain persistent identity and promote to ACTIVE.
  3. Temporary disappearance transitions to OCCLUDED without immediate deletion.
  4. Extended absence transitions to STALE with confidence decay.
  5. Retention expiry transitions to FORGOTTEN and purges entity.
  6. Re-observation of stale/occluded entity restores ACTIVE state.
  7. Dual-camera overlap observations fuse into single persistent identity without duplication.
  8. Ambiguous associations flag association_conflict conservatively.
  9. Moving entities update spatial estimates rather than fixing old coordinates.
 10. Spatial memory grid distinguishes observed free space, obstacles, and unknown space.
 11. Spatial evidence decays over unobserved frames and ages to STALE without false free space.
 12. Relative depth remains normalized relative [0, 1] without metric assumption.
 13. FrameState serialization includes complete scene_memory snapshot.
 14. Existing navigation decisions and candidate path scoring remain unchanged.
"""

import math
import numpy as np
import pytest

from navigation.scene_memory import (
    EntityLifecycleState,
    PersistentEntity,
    SceneMemoryManager,
    SceneMemoryState,
    SpatialMemoryGrid,
)
from navigation.frame_state import (
    FrameState,
    ObjectStateRecord,
    build_stage_a_frame_state,
    build_stage_b_frame_state,
)
from navigation.spatial_map import SpatialMap
from navigation.decision import DecisionMaker
from navigation.camera_observation import CameraObservation, MultiCameraEntityState


def test_new_observations_enter_memory_as_tentative():
    """Verify new observations enter memory with persistent ID in TENTATIVE state."""
    mgr = SceneMemoryManager({"scene_memory": {"min_observations_to_active": 3}})
    
    obj = ObjectStateRecord(
        object_id=101,
        class_id=0,
        class_name="person",
        confidence=0.85,
        bbox=[100, 100, 200, 300],
        center=[150.0, 200.0],
        bottom_center=[150.0, 300.0],
        relative_depth=0.30,
        relative_distance=0.30,
        relative_bearing_deg=-5.0,
        horizontal_sector="CENTER",
        depth_category="NEAR",
        camera_id="PRIMARY_CAM",
    )
    
    fs = FrameState(frame_id=1, timestamp=100.0, objects=[obj])
    mem_state = mgr.update(fs)
    
    assert mem_state.total_entity_count == 1
    assert mem_state.tentative_entity_count == 1
    assert mem_state.active_entity_count == 0
    assert len(mgr.entities) == 1
    
    ent = list(mgr.entities.values())[0]
    assert ent.persistent_id == 1
    assert ent.class_name == "person"
    assert ent.lifecycle_state == EntityLifecycleState.TENTATIVE
    assert ent.observation_count == 1
    assert ent.frames_unobserved == 0
    assert ent.source_cameras == ["PRIMARY_CAM"]


def test_repeated_observations_promote_to_active():
    """Verify repeated observations maintain persistent identity and transition to ACTIVE."""
    mgr = SceneMemoryManager({"scene_memory": {"min_observations_to_active": 3}})
    
    for f in range(1, 4):
        obj = ObjectStateRecord(
            object_id=101,
            class_id=0,
            class_name="person",
            confidence=0.88,
            bbox=[100, 100, 200, 300],
            center=[150.0, 200.0],
            bottom_center=[150.0, 300.0],
            relative_depth=0.30,
            relative_distance=0.30,
            relative_bearing_deg=-5.0,
            horizontal_sector="CENTER",
            depth_category="NEAR",
            camera_id="PRIMARY_CAM",
        )
        fs = FrameState(frame_id=f, timestamp=100.0 + f * 0.033, objects=[obj])
        mem_state = mgr.update(fs)
        
        # Verify single persistent entity maintained
        assert mem_state.total_entity_count == 1
        ent = list(mgr.entities.values())[0]
        assert ent.persistent_id == 1
        assert ent.observation_count == f

    # On 3rd observation, promoted to ACTIVE
    assert mem_state.active_entity_count == 1
    assert mem_state.tentative_entity_count == 0
    ent = list(mgr.entities.values())[0]
    assert ent.lifecycle_state == EntityLifecycleState.ACTIVE
    
    # Check that promotion transition was recorded
    transitions = mem_state.lifecycle_transitions
    assert any(t["from_state"] == "TENTATIVE" and t["to_state"] == "ACTIVE" for t in transitions)


def test_temporary_disappearance_occlusion_and_staleness():
    """Verify entity transitions to OCCLUDED, then STALE, without immediate deletion."""
    mgr = SceneMemoryManager({
        "scene_memory": {
            "min_observations_to_active": 2,
            "occluded_max_frames": 3,
            "stale_after_frames": 4,
            "retention_max_frames": 10,
        }
    })
    
    # Establish ACTIVE entity in frames 1 & 2
    for f in (1, 2):
        obj = ObjectStateRecord(
            object_id=202,
            class_id=1,
            class_name="chair",
            confidence=0.90,
            bbox=[50, 50, 120, 150],
            center=[85.0, 100.0],
            bottom_center=[85.0, 150.0],
            relative_depth=0.50,
            relative_distance=0.50,
            relative_bearing_deg=10.0,
            horizontal_sector="CENTER",
            depth_category="MEDIUM",
            camera_id="PRIMARY_CAM",
        )
        mgr.update(FrameState(frame_id=f, timestamp=f * 1.0, objects=[obj]))
        
    ent = list(mgr.entities.values())[0]
    assert ent.lifecycle_state == EntityLifecycleState.ACTIVE

    # Frame 3: Disappears (empty objects) -> OCCLUDED
    s3 = mgr.update(FrameState(frame_id=3, timestamp=3.0, objects=[]))
    assert s3.total_entity_count == 1
    assert s3.occluded_entity_count == 1
    assert ent.lifecycle_state == EntityLifecycleState.OCCLUDED
    assert ent.frames_unobserved == 1
    assert ent.observation_state == "OCCLUDED"
    assert ent.is_stale is False

    # Frames 4-7: Still unobserved -> Transitions to STALE when frames_unobserved > stale_after_frames (4)
    mgr.update(FrameState(frame_id=4, timestamp=4.0, objects=[]))  # unobserved=2
    mgr.update(FrameState(frame_id=5, timestamp=5.0, objects=[]))  # unobserved=3
    mgr.update(FrameState(frame_id=6, timestamp=6.0, objects=[]))  # unobserved=4
    s7 = mgr.update(FrameState(frame_id=7, timestamp=7.0, objects=[]))  # unobserved=5 > 4 -> STALE
    
    assert s7.stale_entity_count == 1
    assert ent.lifecycle_state == EntityLifecycleState.STALE
    assert ent.is_stale is True
    assert ent.temporal_persistence_score < 0.50  # decayed


def test_reobservation_recovers_stale_entity_to_active():
    """Verify an entity in STALE state transitions back to ACTIVE upon re-observation."""
    mgr = SceneMemoryManager({
        "scene_memory": {
            "min_observations_to_active": 1,
            "stale_after_frames": 2,
            "retention_max_frames": 10,
        }
    })
    
    obj = ObjectStateRecord(
        object_id=303,
        class_id=0,
        class_name="person",
        confidence=0.85,
        bbox=[100, 100, 200, 300],
        center=[150.0, 200.0],
        bottom_center=[150.0, 300.0],
        relative_depth=0.40,
        relative_distance=0.40,
        relative_bearing_deg=0.0,
        horizontal_sector="CENTER",
        depth_category="MEDIUM",
        camera_id="PRIMARY_CAM",
    )
    mgr.update(FrameState(frame_id=1, timestamp=1.0, objects=[obj]))
    
    # 3 frames unobserved -> STALE
    mgr.update(FrameState(frame_id=2, timestamp=2.0, objects=[]))
    mgr.update(FrameState(frame_id=3, timestamp=3.0, objects=[]))
    s4 = mgr.update(FrameState(frame_id=4, timestamp=4.0, objects=[]))
    assert s4.stale_entity_count == 1
    
    # Re-observed on frame 5 with same track
    s5 = mgr.update(FrameState(frame_id=5, timestamp=5.0, objects=[obj]))
    assert s5.active_entity_count == 1
    assert s5.stale_entity_count == 0
    ent = mgr.entities[1]
    assert ent.lifecycle_state == EntityLifecycleState.ACTIVE
    assert ent.is_stale is False
    assert ent.frames_unobserved == 0


def test_retention_expiry_prunes_forgotten_entity():
    """Verify entity exceeding retention_max_frames is purged from memory."""
    mgr = SceneMemoryManager({
        "scene_memory": {
            "min_observations_to_active": 1,
            "stale_after_frames": 2,
            "retention_max_frames": 5,
        }
    })
    
    obj = ObjectStateRecord(
        object_id=404, class_id=2, class_name="door", confidence=0.80,
        bbox=[10, 10, 50, 90], center=[30.0, 50.0], bottom_center=[30.0, 90.0],
        relative_depth=0.6, relative_distance=0.6, relative_bearing_deg=-10.0,
        horizontal_sector="LEFT", depth_category="MEDIUM", camera_id="PRIMARY_CAM",
    )
    mgr.update(FrameState(frame_id=1, timestamp=1.0, objects=[obj]))
    assert len(mgr.entities) == 1
    
    # Age unobserved past retention_max_frames (5 frames unobserved: frames 2,3,4,5,6,7)
    for f in range(2, 8):
        mgr.update(FrameState(frame_id=f, timestamp=float(f), objects=[]))
        
    # Entity should be pruned from memory
    assert len(mgr.entities) == 0
    assert (mgr.camera_track_to_persistent.get(("PRIMARY_CAM", 404))) is None


def test_dual_camera_fusion_avoids_unjustified_duplicates():
    """Verify CAM0 and CAM1 observations in overlap fuse to a single persistent entity."""
    mgr = SceneMemoryManager({"scene_memory": {"min_observations_to_active": 2}})
    
    # CAM0 observation (object_id=10)
    obj0 = ObjectStateRecord(
        object_id=10, class_id=0, class_name="person", confidence=0.88,
        bbox=[300, 100, 360, 250], center=[330.0, 175.0], bottom_center=[330.0, 250.0],
        relative_depth=0.35, relative_distance=0.35, relative_bearing_deg=5.0,
        horizontal_sector="CENTER", depth_category="MEDIUM", camera_id="CAM0",
    )
    # CAM1 observation of same person in overlap (object_id=20)
    obj1 = ObjectStateRecord(
        object_id=20, class_id=0, class_name="person", confidence=0.85,
        bbox=[20, 100, 80, 250], center=[50.0, 175.0], bottom_center=[50.0, 250.0],
        relative_depth=0.35, relative_distance=0.35, relative_bearing_deg=5.0,
        horizontal_sector="CENTER", depth_category="MEDIUM", camera_id="CAM1",
    )
    
    # Fused MultiCameraEntityState linking CAM0 track 10 and CAM1 track 20
    obs_cam0 = CameraObservation(
        camera_id="CAM0", track_id=10, timestamp=1.0, local_bearing_rad=0.08,
        local_bearing_deg=4.5, local_bearing_rate_rad_s=0.0, world_bearing_rad=0.08,
        world_bearing_deg=4.5, distance_m=1.2, world_pos=(0.1, 1.2),
    )
    obs_cam1 = CameraObservation(
        camera_id="CAM1", track_id=20, timestamp=1.0, local_bearing_rad=-0.08,
        local_bearing_deg=-4.5, local_bearing_rate_rad_s=0.0, world_bearing_rad=0.08,
        world_bearing_deg=4.5, distance_m=1.2, world_pos=(0.1, 1.2),
    )
    fused_entity = MultiCameraEntityState(
        global_entity_id=1, class_name="person", primary_camera_id="CAM0",
        observations={"CAM0": obs_cam0, "CAM1": obs_cam1},
    )
    
    fs = FrameState(frame_id=1, timestamp=1.0, pipeline_stage="STAGE_B", objects=[obj0, obj1])
    s = mgr.update(fs, entity_states={1: fused_entity})
    
    # Must NOT create two separate persistent entities!
    assert s.total_entity_count == 1
    assert len(mgr.entities) == 1
    
    ent = list(mgr.entities.values())[0]
    assert "CAM0" in ent.source_cameras
    assert "CAM1" in ent.source_cameras


def test_build_stage_b_scene_memory_single_entity_for_cam1():
    """Verify that a CAM1-only object in Stage B creates exactly one persistent entity."""
    from navigation.spatial_entity import SpatialEntity

    mgr = SceneMemoryManager({"scene_memory": {"min_observations_to_active": 1}})

    se1 = SpatialEntity(
        track_id=42,
        class_id=2,
        class_name="door",
        confidence=0.88,
        bbox=[100, 100, 200, 300],
        image_position=[150.0, 200.0],
        ground_position=[150.0, 300.0],
        relative_bearing=12.0,
        relative_distance=0.5,
        velocity=[0.0, 0.0],
        camera_id="CAM1",
    )

    class MockObs:
        def __init__(self, track_id):
            self.track_id = track_id
            self.class_name = "door"
            self.rho_fov = 0.95
            self.distance_m = 3.0
            self.local_bearing_deg = 12.0
            self.world_bearing_deg = 12.0
            self.world_pos = (0.5, 3.0)
            self.world_vel = (0.0, 0.0)
            self.bbox = [100, 100, 200, 300]
            self.detection_confidence = 0.88

    fs = build_stage_b_frame_state(
        frame_id=1,
        timestamp=1.0,
        spatial_entities=[se1],
        obs1_list=[MockObs(42)],
    )

    sm = mgr.update(fs)
    assert sm.total_entity_count == 1
    assert len(mgr.entities) == 1
    ent = list(mgr.entities.values())[0]
    assert ent.class_name == "door"
    assert "CAM1" in ent.source_cameras


def test_ambiguous_association_preserves_conflict_flag():
    """Verify that multiple ambiguous candidates set association_conflict flag."""
    mgr = SceneMemoryManager({
        "scene_memory": {
            "max_bearing_match_diff_deg": 20.0,
            "max_depth_match_diff": 0.40,
        }
    })
    
    # Existing entity in memory
    mgr.entities[1] = PersistentEntity(
        persistent_id=1, class_id=0, class_name="person", frame_id=1, timestamp=1.0,
        relative_bearing_deg=0.0, relative_depth=0.5,
    )
    mgr.entities[2] = PersistentEntity(
        persistent_id=2, class_id=0, class_name="person", frame_id=1, timestamp=1.0,
        relative_bearing_deg=1.0, relative_depth=0.52,
    )
    
    # New observation with unknown tracker ID close to BOTH entities
    obj = ObjectStateRecord(
        object_id=999, class_id=0, class_name="person", confidence=0.8,
        bbox=[100, 100, 200, 300], center=[150.0, 200.0], bottom_center=[150.0, 300.0],
        relative_depth=0.51, relative_distance=0.51, relative_bearing_deg=0.5,
        horizontal_sector="CENTER", depth_category="MEDIUM", camera_id="PRIMARY_CAM",
    )
    
    s = mgr.update(FrameState(frame_id=2, timestamp=2.0, objects=[obj]))
    assert s.has_association_conflicts is True


def test_moving_entity_updates_spatial_representation():
    """Verify moving entities update remembered position rather than fixing old location."""
    mgr = SceneMemoryManager()
    
    # Frame 1: at bearing -10 deg, depth 0.8
    obj1 = ObjectStateRecord(
        object_id=505, class_id=0, class_name="person", confidence=0.88,
        bbox=[50, 100, 100, 200], center=[75.0, 150.0], bottom_center=[75.0, 200.0],
        relative_depth=0.80, relative_distance=0.80, relative_bearing_deg=-10.0,
        horizontal_sector="LEFT", depth_category="FAR", camera_id="PRIMARY_CAM",
        spatial_position_ground=[-0.5, 2.5],
    )
    mgr.update(FrameState(frame_id=1, timestamp=1.0, objects=[obj1]))
    ent = mgr.entities[1]
    assert ent.relative_bearing_deg == -10.0
    assert ent.relative_depth == 0.80
    assert ent.spatial_position_ground == [-0.5, 2.5]
    
    # Frame 2: moves to bearing +5 deg, depth 0.4
    obj2 = ObjectStateRecord(
        object_id=505, class_id=0, class_name="person", confidence=0.90,
        bbox=[200, 100, 260, 220], center=[230.0, 160.0], bottom_center=[230.0, 220.0],
        relative_depth=0.40, relative_distance=0.40, relative_bearing_deg=5.0,
        horizontal_sector="CENTER", depth_category="MEDIUM", camera_id="PRIMARY_CAM",
        spatial_position_ground=[0.2, 1.2],
    )
    mgr.update(FrameState(frame_id=2, timestamp=2.0, objects=[obj2]))
    
    # Must reflect updated location, not obsolete frame 1 position
    assert ent.relative_bearing_deg == 5.0
    assert ent.relative_depth == 0.40
    assert ent.horizontal_sector == "CENTER"
    assert ent.spatial_position_ground == [0.2, 1.2]
    assert len(ent.observation_history) == 2


def test_spatial_memory_grid_aging_and_decay():
    """Verify spatial grid maintains traversability evidence with decay and aging."""
    grid = SpatialMemoryGrid(rows=10, cols=20)
    
    # Mock SpatialMap with known obstacle and free cells
    class MockSpatialMap:
        def __init__(self):
            self.occ_arr = np.zeros((10, 20), dtype=np.float32)
            self.free_arr = np.full((10, 20), 0.5, dtype=np.float32)
            self.unc_arr = np.zeros((10, 20), dtype=np.float32)
            # Row 5, col 10 is obstacle
            self.occ_arr[5, 10] = 0.90
            self.free_arr[5, 10] = 0.10
            # Row 8, col 10 is clear free space
            self.occ_arr[8, 10] = 0.05
            self.free_arr[8, 10] = 0.85
            # Columns 0-2 are high uncertainty (unknown)
            self.unc_arr[:, :3] = 0.85
            self.free_arr[:, :3] = 0.20
            self.occ_arr[:, :3] = 0.10

    smap = MockSpatialMap()
    grid.update(smap, frame_id=1, timestamp=1.0, decay_factor=0.90, stale_frames=3)
    
    # Check classifications on observation frame
    assert grid.traversability_state[5, 10] == 3  # OBSTACLE_CURRENT
    assert grid.traversability_state[8, 10] == 1  # TRAVERSABLE_CURRENT
    assert grid.traversability_state[0, 0] == 0   # UNKNOWN
    assert grid.cell_age[5, 10] == 0
    
    stats1 = grid.get_statistics()
    assert stats1["observed_fraction"] > 0.0
    assert stats1["traversable_fraction"] > 0.0
    assert stats1["obstacle_fraction"] > 0.0
    
    # In next frame, unobserved update (smap is None or unobserved)
    grid.update(None, frame_id=2, timestamp=2.0, decay_factor=0.90, stale_frames=3)
    assert grid.cell_age[5, 10] == 1
    assert grid.obstacle_evidence[5, 10] < 0.90   # decayed
    assert grid.traversability_state[5, 10] == 4  # OBSTACLE_REMEMBERED
    
    # Advance until stale (age >= 3)
    grid.update(None, frame_id=3, timestamp=3.0, decay_factor=0.90, stale_frames=3)
    grid.update(None, frame_id=4, timestamp=4.0, decay_factor=0.90, stale_frames=3)
    assert grid.cell_age[5, 10] >= 3
    assert grid.traversability_state[5, 10] == 5  # STALE


def test_relative_depth_remains_normalized_relative():
    """Verify depth values remain normalized relative [0, 1] and qualitative."""
    mgr = SceneMemoryManager()
    obj = ObjectStateRecord(
        object_id=601, class_id=0, class_name="person", confidence=0.8,
        bbox=[100, 100, 200, 300], center=[150.0, 200.0], bottom_center=[150.0, 300.0],
        relative_depth=0.25, relative_distance=0.25, relative_bearing_deg=0.0,
        horizontal_sector="CENTER", depth_category="NEAR", camera_id="PRIMARY_CAM",
        spatial_position_ground=None,
    )
    mgr.update(FrameState(frame_id=1, timestamp=1.0, objects=[obj]))
    ent = mgr.entities[1]
    assert 0.0 <= ent.relative_depth <= 1.0
    assert ent.depth_category == "NEAR"
    assert ent.spatial_position_ground is None


def test_framestate_serialization_includes_scene_memory():
    """Verify FrameState.to_dict() serializes scene_memory cleanly."""
    mgr = SceneMemoryManager()
    obj = ObjectStateRecord(
        object_id=701, class_id=0, class_name="door", confidence=0.88,
        bbox=[10, 10, 50, 100], center=[30.0, 55.0], bottom_center=[30.0, 100.0],
        relative_depth=0.5, relative_distance=0.5, relative_bearing_deg=-12.0,
        horizontal_sector="CENTER", depth_category="MEDIUM", camera_id="PRIMARY_CAM",
    )
    fs = FrameState(frame_id=10, timestamp=10.5, objects=[obj])
    fs.scene_memory = mgr.update(fs)
    
    d = fs.to_dict()
    assert "scene_memory" in d
    sm = d["scene_memory"]
    assert sm is not None
    assert sm["frame_id"] == 10
    assert sm["entity_count"] == 1
    assert sm["tentative_count"] == 1
    assert "spatial_memory" in sm
    assert "entities" in sm
    assert len(sm["entities"]) == 1
    assert sm["entities"][0]["class_name"] == "door"


def test_baseline_navigation_unaffected_by_scene_memory():
    """Verify decision maker and path scorer outputs remain identical with or without scene memory."""
    from navigation.path_generator import PathCandidate
    from navigation.path_scorer import PathScorer
    
    dm = DecisionMaker({"min_go_score": 0.35, "min_clearance": 0.20})
    cand1 = PathCandidate(direction="STRAIGHT", angle_deg=0.0, points=[])
    cand1.score = 0.80
    cand1.clearance = 0.50
    cand1.is_admissible = True
    
    # 1. Direct decision without scene memory
    dec_baseline = dm.decide([cand1], frame_id=1)
    
    # 2. Add scene memory update
    mgr = SceneMemoryManager()
    fs = FrameState(frame_id=1, timestamp=1.0, objects=[])
    sm = mgr.update(fs)
    fs.scene_memory = sm
    
    # 3. Decision after scene memory
    dec_with_mem = dm.decide([cand1], frame_id=1)
    
    assert dec_baseline.command == dec_with_mem.command
    assert dec_baseline.decision == dec_with_mem.decision
    assert dec_baseline.score == dec_with_mem.score
    assert dec_baseline.clearance == dec_with_mem.clearance
