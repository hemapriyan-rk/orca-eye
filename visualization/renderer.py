"""
ORCA EYE — Stage 9: Visualization Renderer
============================================
4-panel composite debug window:

  Panel 1 (top-left)   : Live camera feed + YOLO bboxes + Projected Safe Path Corridor Lines
  Panel 2 (top-right)  : Free-space colour overlay on camera
  Panel 3 (bottom-left): B&W camera background + 2D Nav Grid + Candidate & Selected Path Lines
  Panel 4 (bottom-right): Decision recommendation + Path Calculation Scoring & Metrics

All panels are the same resolution as the configured camera frame (640x480).
Disclaimer banner runs across the bottom.
Optional pyttsx3 TTS.
"""

import logging
import math
import os
import sys
import time
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from navigation.frame_state import compute_overlap_state

logger = logging.getLogger(__name__)


class Renderer:
    """
    Multi-panel OpenCV visualization for ORCA EYE.

    Configuration keys (from cfg['visualization']):
      window_name, show_freespace, show_grid, show_paths,
      show_metrics, colors (dict), freespace_alpha, grid_alpha,
      font_scale, fps_display, tts_enabled, headless
    """

    _CMD_COLORS = {
        "STRAIGHT":     (50, 220, 50),
        "SLIGHT_LEFT":  (50, 200, 130),
        "SLIGHT_RIGHT": (50, 200, 130),
        "LEFT":         (30, 140, 255),
        "RIGHT":        (30, 140, 255),
        "STOP":         (50, 50, 220),
        "CAUTION":      (30, 165, 255),
    }

    def __init__(self, cfg: dict, frame_w: int, frame_h: int) -> None:
        vis = cfg.get("visualization", {})
        raw_name = vis.get("window_name", "ORCA EYE - Research Prototype")
        self.window_name: str = raw_name.replace("—", "-").replace("\u2014", "-").replace("\\u2014", "-")
        self.layout_mode: str = vis.get("layout", "auto")
        self.show_freespace: bool = vis.get("show_freespace", True)
        self.show_grid: bool = vis.get("show_grid", True)
        self.show_paths: bool = vis.get("show_paths", True)
        self.show_metrics: bool = vis.get("show_metrics", True)
        self.tts_enabled: bool = vis.get("tts_enabled", False)

        # Headless detection:
        # Automatically enabled when:
        # 1. visualization.headless is explicitly True, OR
        # 2. HEADLESS=1 (or 'true'/'yes'), OR
        # 3. ORCA_HEADLESS=1 (or 'true'/'yes'), OR
        # 4. Platform is Linux and DISPLAY is not set (e.g. headless Kaggle / server environments).
        env_headless = os.environ.get("HEADLESS", "").strip().lower() in ("1", "true", "yes") or \
                       os.environ.get("ORCA_HEADLESS", "").strip().lower() in ("1", "true", "yes")
        is_linux_no_display = sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
        self.headless: bool = bool(vis.get("headless", False)) or env_headless or is_linux_no_display

        colors = vis.get("colors", {})
        self.color_free     = tuple(colors.get("free",          [0, 200, 0]))
        self.color_obstacle = tuple(colors.get("obstacle",      [0, 0, 220]))
        self.color_unknown  = tuple(colors.get("unknown",       [0, 165, 255]))
        self.color_selected = tuple(colors.get("selected_path", [0, 255, 255]))
        self.color_cand     = tuple(colors.get("candidate_path",[120, 120, 120]))
        self.color_bbox     = tuple(colors.get("bbox",          [0, 255, 0]))
        self.color_track    = tuple(colors.get("track_id",      [255, 165, 0]))

        self.fs_alpha   : float = vis.get("freespace_alpha", 0.45)
        self.grid_alpha : float = vis.get("grid_alpha", 0.30)
        self.font_scale : float = vis.get("font_scale", 0.55)

        # Panel resolution
        self.panel_w = frame_w
        self.panel_h = frame_h

        # Screen dimension detection for auto-fitting and centering
        self.screen_w = 1920
        self.screen_h = 1080
        if not self.headless and sys.platform == "win32":
            try:
                import ctypes
                user32 = ctypes.windll.user32
                user32.SetProcessDPIAware()
                self.screen_w = int(user32.GetSystemMetrics(0))
                self.screen_h = int(user32.GetSystemMetrics(1))
            except Exception:
                pass

        self._window_initialized = False
        if not self.headless:
            try:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            except Exception as exc:
                logger.warning("OpenCV namedWindow failed (%s) — enabling headless mode.", exc)
                self.headless = True

        # TTS
        self._tts_engine = None
        self._last_tts_cmd: str = ""
        if self.tts_enabled:
            self._init_tts()

        self.last_frame: Optional[np.ndarray] = None
        self.last_frame_state: Optional[Any] = None
        self.show_structured_overlay: bool = bool(vis.get("show_structured_overlay", False))

        logger.info("Renderer initialized: %dx%d panels (screen: %dx%d, layout: %s)",
                    frame_w, frame_h, self.screen_w, self.screen_h, self.layout_mode)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(
        self,
        frame: np.ndarray,
        detection_result,
        tracks: List,
        freespace_result,
        depth_result,
        spatial_map,
        candidates: List,
        decision,
        fps: float = 0.0,
        frame_id: int = 0,
        latency_ms: float = 0.0,
        spatial_entities: Optional[List] = None,
        dynamic_conflicts: Optional[List] = None,
        wall_proximity: Optional[dict] = None,
        geometry_3d_result: Optional[Any] = None,
        frame_state: Optional[Any] = None,
    ) -> np.ndarray:
        """
        Compose all four panels into a single BGR image.
        """
        p1 = self._panel_camera(frame, detection_result, tracks, spatial_map,
                                 candidates, decision, dynamic_conflicts,
                                 wall_proximity=wall_proximity, fps=fps, frame_id=frame_id)
        p2 = self._panel_freespace(frame, freespace_result)
        p3 = self._panel_navigation_bw(frame, spatial_map, candidates, decision,
                                       geometry_3d_result=geometry_3d_result)
        p4 = self._panel_decision(decision, fps, frame_id, latency_ms,
                                  detection_result, freespace_result, candidates,
                                  wall_proximity=wall_proximity,
                                  geometry_3d_result=geometry_3d_result)

        # Resize all panels to identical size before stacking
        p1 = self._ensure_size(p1)
        p2 = self._ensure_size(p2)
        p3 = self._ensure_size(p3)
        p4 = self._ensure_size(p4)

        # Adaptive layout:
        # If portrait (H > W, e.g. 360x640 phone video): arrange 1x4 horizontal to fit widescreen
        # If landscape (W >= H, e.g. 640x480 webcam): arrange 2x2 grid
        is_portrait = (self.panel_h > self.panel_w)
        use_horizontal = (self.layout_mode == "horizontal") or (self.layout_mode == "auto" and is_portrait)

        if use_horizontal:
            composite = np.hstack([p1, p2, p3, p4])
        else:
            top = np.hstack([p1, p2])
            bot = np.hstack([p3, p4])
            composite = np.vstack([top, bot])

        self._draw_disclaimer(composite)

        if self.show_structured_overlay and frame_state is not None:
            self._draw_structured_overlay(composite, frame_state)

        if self.tts_enabled and decision.command != self._last_tts_cmd:
            self._speak(decision.command)
            self._last_tts_cmd = decision.command

        self.last_frame = composite
        if frame_state is not None:
            self.last_frame_state = frame_state
        return composite

    def show(self, composite: np.ndarray) -> int:
        if self.headless:
            return -1

        try:
            if not self._window_initialized:
                comp_h, comp_w = composite.shape[:2]
                max_w = max(640, self.screen_w - 40)
                max_h = max(480, self.screen_h - 100) # reserve room for title bar and Windows taskbar

                scale = min(1.0, max_w / float(comp_w), max_h / float(comp_h))
                target_w = int(comp_w * scale)
                target_h = int(comp_h * scale)

                cv2.resizeWindow(self.window_name, target_w, target_h)
                pos_x = max(0, (self.screen_w - target_w) // 2)
                pos_y = max(0, (self.screen_h - target_h - 60) // 2)
                cv2.moveWindow(self.window_name, pos_x, pos_y)
                self._window_initialized = True

            cv2.imshow(self.window_name, composite)
            return cv2.waitKey(1)
        except Exception as exc:
            logger.warning("OpenCV show failed (%s) — switching to headless mode.", exc)
            self.headless = True
            return -1

    def destroy(self) -> None:
        if not self.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    def get_last_frame(self) -> Optional[np.ndarray]:
        """Return the most recently rendered composite visualization frame."""
        return self.last_frame

    @property
    def last_composite(self) -> Optional[np.ndarray]:
        """Alias property for the most recently rendered composite frame."""
        return self.last_frame

    # ------------------------------------------------------------------
    # Panel 1 — Live Camera + Detections + AR Path Corridor Lines
    # ------------------------------------------------------------------

    def _panel_camera(
        self,
        frame: np.ndarray,
        detection_result,
        tracks: List,
        spatial_map=None,
        candidates: Optional[List] = None,
        decision=None,
        dynamic_conflicts: Optional[List] = None,
        wall_proximity: Optional[dict] = None,
        fps: float = 0.0,
        frame_id: int = 0,
    ) -> np.ndarray:
        panel = self._resize_panel(frame.copy())
        H, W = panel.shape[:2]
        oh, ow = frame.shape[:2]
        sx, sy = W / max(ow, 1), H / max(oh, 1)

        conflict_track_ids = set()
        if dynamic_conflicts:
            conflict_track_ids = {
                getattr(c, "track_id", -1) for c in dynamic_conflicts
                if getattr(c, "has_conflict", False)
            }

        # --- 1. Dynamic Automotive Reversing Camera Guidelines (on camera feed)
        if self.show_paths and candidates and decision:
            self._draw_reversing_camera_guidelines(panel, spatial_map, candidates, decision, wall_proximity)

        # --- 2. YOLO bounding boxes
        for obj in detection_result.objects:
            box = getattr(obj, "bbox", getattr(obj, "box", None))
            if box is None or len(box) < 4:
                continue
            x1 = int(box[0] * sx); y1 = int(box[1] * sy)
            x2 = int(box[2] * sx); y2 = int(box[3] * sy)
            tid = getattr(obj, "track_id", None)
            is_conflict = tid in conflict_track_ids if tid is not None else False
            box_col = (0, 0, 255) if is_conflict else self.color_bbox

            # Filled semi-transparent box
            overlay = panel.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), box_col, -1)
            cv2.addWeighted(overlay, 0.15, panel, 0.85, 0, panel)
            # Solid border
            cv2.rectangle(panel, (x1, y1), (x2, y2), box_col, 2)

            # Ground contact point
            if hasattr(obj, "bottom_center"):
                bc_x = int(obj.bottom_center[0] * sx)
                bc_y = int(obj.bottom_center[1] * sy)
                cv2.circle(panel, (bc_x, bc_y), 4, (255, 200, 0), -1)

            # Label pill background
            label = f"{obj.class_name} {obj.confidence:.0%}"
            if tid is not None:
                label = f"#{tid} {label}"
            if is_conflict:
                label = f"⚠️ {label}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            lx1, ly1 = x1, max(0, y1 - th - 6)
            cv2.rectangle(panel, (lx1, ly1), (lx1 + tw + 6, ly1 + th + 6), box_col, -1)
            cv2.putText(panel, label, (lx1 + 3, ly1 + th + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

        # --- 3. Track velocity arrows & semantic motion
        for t in tracks:
            cx = int(t.center[0] * sx); cy = int(t.center[1] * sy)
            vx, vy = t.velocity
            tid = getattr(t, "track_id", -1)
            t_col = (0, 0, 255) if tid in conflict_track_ids else self.color_track

            if abs(vx) + abs(vy) > 1.0:
                ax = int(cx + vx * 6); ay = int(cy + vy * 6)
                cv2.arrowedLine(panel, (cx, cy), (ax, ay),
                                t_col, 2, tipLength=0.35)
            cv2.circle(panel, (cx, cy), 5, t_col, -1)
            cv2.circle(panel, (cx, cy), 5, (0, 0, 0), 1)

            motion = getattr(t, "motion_state", "")
            if motion and motion != "stationary":
                cv2.putText(panel, motion[:4].upper(), (cx + 6, cy - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 200, 255), 1)

        self._draw_panel_title(panel, "Live Camera")
        # Statistics label moved to bottom-left to give full prominence to top-right HUD
        self._bottom_left_label(panel, f"{detection_result.num_detections} obj  {len(tracks)} tracks")

        # --- 4. Prominent Top-Right Decision HUD
        if decision:
            self._draw_top_right_decision_hud(panel, decision, fps=fps, frame_id=frame_id, wall_proximity=wall_proximity)

        return panel

    def _draw_reversing_camera_guidelines(
        self,
        panel: np.ndarray,
        spatial_map,
        candidates: Optional[List],
        decision,
        wall_proximity: Optional[dict] = None,
        camera_yaw_deg: float = 0.0,
        camera_hfov_deg: float = 65.0,
    ) -> None:
        """
        Draw dynamic automotive reversing camera-style guidelines on the camera feed.
        Projects the shared world-space corridor into this camera view using calibrated
        camera yaw and horizontal FOV.
        Features:
          - Continuous curved guide rails responding to steering angle
          - 3-zone color grading: Red (<1.0m danger), Amber (1.0-2.5m caution), Neon Green (>2.5m safe)
          - Automotive transverse distance rungs with distance markers
          - Shaded perspective ground carpet
          - Obstacle / wall collision stop barrier bar
        """
        if not candidates or decision is None:
            return

        H, W = panel.shape[:2]

        # Selected candidate (or fallback to straight / first candidate)
        sel = next((c for c in candidates if c.direction == decision.selected_path_direction and not c.is_stop), None)
        if sel is None:
            sel = next((c for c in candidates if not c.is_stop), candidates[0])

        angle_deg = getattr(sel, "angle_deg", 0.0)
        theta = math.radians(angle_deg)

        # Generate parametric curve samples from camera bottom to horizon lookahead
        N = 36
        y_bottom = H - 2
        y_top = int(H * 0.44)
        total_dy = y_bottom - y_top

        left_pts = []
        right_pts = []
        center_pts = []
        s_vals = []

        is_stop = (decision.command == "STOP")
        is_wall_coll = bool(wall_proximity and wall_proximity.get("is_frontal_collision"))
        is_caution = (decision.command == "CAUTION")

        # Pinhole projection parameters
        theta_c = math.radians(camera_hfov_deg / 2.0)
        fx = (W / 2.0) / math.tan(theta_c)
        cx_img = W / 2.0
        yaw_rad = math.radians(camera_yaw_deg)

        for i in range(N):
            s = i / float(N - 1)
            s_vals.append(s)
            y = int(y_bottom - s * total_dy)

            # World metric ground distance (meters)
            y_m = 0.60 + s * 3.40

            # Dynamic lateral deflection in world ground plane
            x_m = y_m * math.tan(theta) + 0.35 * math.sin(theta) * (s ** 2) * 2.0

            # Perspective corridor half-width: ~0.35m
            half_w_m = 0.35

            def _proj(xm: float, ym: float) -> int:
                phi_w = math.atan2(xm, max(ym, 0.1))
                phi_cam = phi_w - yaw_rad
                u = cx_img + fx * math.tan(phi_cam)
                return int(np.clip(u, -1000, W + 1000))

            cx_proj = _proj(x_m, y_m)
            lx_proj = _proj(x_m - half_w_m, y_m)
            rx_proj = _proj(x_m + half_w_m, y_m)

            left_pts.append((lx_proj, y))
            right_pts.append((rx_proj, y))
            center_pts.append((cx_proj, y))

        # 1. Subtle semi-transparent ground carpet
        carpet_pts_l = [(int(np.clip(p[0], -50, W + 50)), p[1]) for p in left_pts]
        carpet_pts_r = [(int(np.clip(p[0], -50, W + 50)), p[1]) for p in right_pts[::-1]]
        carpet_poly = np.array(carpet_pts_l + carpet_pts_r, dtype=np.int32)
        carpet_overlay = panel.copy()
        if is_stop or is_wall_coll:
            carpet_color = (0, 30, 220)    # Red tint
        elif is_caution:
            carpet_color = (0, 140, 220)   # Amber tint
        else:
            carpet_color = (0, 210, 130)   # Green tint
        cv2.fillPoly(carpet_overlay, [carpet_poly], carpet_color)
        cv2.addWeighted(carpet_overlay, 0.16, panel, 0.84, 0, panel)

        # 2. Draw curved guide rails segment by segment with 3-zone color grading
        for i in range(N - 1):
            s_mid = (s_vals[i] + s_vals[i + 1]) / 2.0
            if is_stop or is_wall_coll:
                seg_color = (0, 0, 240)    # STOP: All Red
            elif is_caution:
                seg_color = (0, 0, 240) if s_mid <= 0.22 else (0, 200, 255)
            else:
                if s_mid <= 0.22:
                    seg_color = (0, 0, 240)    # Zone 1 (Close/Danger): Red
                elif s_mid <= 0.52:
                    seg_color = (0, 215, 255)  # Zone 2 (Caution): Amber/Yellow
                else:
                    seg_color = (50, 240, 50)  # Zone 3 (Safe): Neon Green

            # Left rail
            if not (left_pts[i][0] < -50 and left_pts[i + 1][0] < -50) and not (left_pts[i][0] > W + 50 and left_pts[i + 1][0] > W + 50):
                cv2.line(panel, left_pts[i], left_pts[i + 1], seg_color, 3, cv2.LINE_AA)
            # Right rail
            if not (right_pts[i][0] < -50 and right_pts[i + 1][0] < -50) and not (right_pts[i][0] > W + 50 and right_pts[i + 1][0] > W + 50):
                cv2.line(panel, right_pts[i], right_pts[i + 1], seg_color, 3, cv2.LINE_AA)

        # 3. Transverse distance rungs (automotive parking lines)
        rung_indices = [
            (int(0.06 * (N - 1)), (0, 0, 240), "0.5m"),
            (int(0.22 * (N - 1)), (0, 180, 255), "1.0m"),
            (int(0.52 * (N - 1)), (0, 230, 255), "2.0m"),
            (int(0.80 * (N - 1)), (50, 240, 50), "3.0m"),
            (N - 1, (50, 240, 50), ""),
        ]
        for idx, r_col, label in rung_indices:
            idx = min(idx, N - 1)
            lp, rp = left_pts[idx], right_pts[idx]
            if (rp[0] < -20) or (lp[0] > W + 20):
                continue
            color = (0, 0, 240) if (is_stop or is_wall_coll) else r_col
            # Main crossbar
            cv2.line(panel, lp, rp, color, 2, cv2.LINE_AA)
            # Outer tick marks
            if 0 <= lp[0] <= W:
                cv2.line(panel, (max(0, lp[0] - 8), lp[1]), lp, color, 2, cv2.LINE_AA)
            if 0 <= rp[0] <= W:
                cv2.line(panel, rp, (min(W - 1, rp[0] + 8), rp[1]), color, 2, cv2.LINE_AA)
            if label and (2 <= lp[0] - 32 <= W - 35):
                cv2.putText(panel, label, (max(2, lp[0] - 32), lp[1] + 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (220, 220, 220), 1, cv2.LINE_AA)

        # 4. Center trajectory line with forward chevrons
        center_col = (0, 0, 240) if (is_stop or is_wall_coll) else (0, 255, 255)
        for i in range(N - 1):
            if i % 3 != 0:  # dashed center guide
                if -20 <= center_pts[i][0] <= W + 20 or -20 <= center_pts[i + 1][0] <= W + 20:
                    cv2.line(panel, center_pts[i], center_pts[i + 1], center_col, 2, cv2.LINE_AA)

        # Forward chevrons at 1/3 and 2/3 distance
        for k in (int(0.35 * (N - 1)), int(0.70 * (N - 1))):
            cx, cy = center_pts[k]
            if 10 <= cx <= W - 10:
                chev_left = (cx - 7, cy + 6)
                chev_right = (cx + 7, cy + 6)
                cv2.line(panel, chev_left, (cx, cy), center_col, 2, cv2.LINE_AA)
                cv2.line(panel, chev_right, (cx, cy), center_col, 2, cv2.LINE_AA)

        # 5. Obstacle / Wall Collision Stop Barrier Bar
        clr = getattr(decision, "clearance", 1.0)
        has_barrier = is_stop or is_wall_coll or (clr < 0.80)
        if has_barrier:
            if is_stop or is_wall_coll:
                bar_s = min(0.25, max(0.08, clr * 0.4))
            else:
                bar_s = max(0.15, min(0.92, clr))
            bar_idx = min(N - 1, max(0, int(bar_s * (N - 1))))
            blp = left_pts[bar_idx]
            brp = right_pts[bar_idx]

            if not (brp[0] < 0 or blp[0] > W - 1):
                # Bold red barrier bar
                cv2.line(panel, blp, brp, (0, 0, 255), 5, cv2.LINE_AA)
                cv2.line(panel, blp, brp, (255, 255, 255), 2, cv2.LINE_AA)

                # Warning text pill at the barrier center
                mid_x = (blp[0] + brp[0]) // 2
                mid_y = (blp[1] + brp[1]) // 2
                if 20 <= mid_x <= W - 20:
                    if is_wall_coll:
                        bar_txt = "WALL HAZARD"
                    elif is_stop:
                        bar_txt = "STOP"
                    else:
                        bar_txt = f"OBSTACLE ({clr * 3.5:.1f}m)"

                    (tw, th), _ = cv2.getTextSize(bar_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                    cv2.rectangle(panel, (mid_x - tw // 2 - 6, mid_y - th - 5),
                                  (mid_x + tw // 2 + 6, mid_y + 4), (0, 0, 220), -1)
                    cv2.rectangle(panel, (mid_x - tw // 2 - 6, mid_y - th - 5),
                                  (mid_x + tw // 2 + 6, mid_y + 4), (255, 255, 255), 1)
                    cv2.putText(panel, bar_txt, (mid_x - tw // 2, mid_y - 1),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_top_right_decision_hud(
        self,
        panel: np.ndarray,
        decision,
        fps: float = 0.0,
        frame_id: int = 0,
        wall_proximity: Optional[dict] = None,
    ) -> None:
        """
        Render a high-contrast automotive navigation HUD badge in the top-right corner of Panel 1.
        """
        if decision is None:
            return

        H, W = panel.shape[:2]

        is_wall_coll = bool(wall_proximity and wall_proximity.get("is_frontal_collision"))
        lat_warn = (wall_proximity.get("lateral_warning") if wall_proximity else None) or getattr(decision, "wall_warning", None)
        has_wall_alert = is_wall_coll or bool(lat_warn)

        hud_w = 230
        hud_h = 92 if has_wall_alert else 76
        x2 = W - 10
        x1 = x2 - hud_w
        y1 = 10
        y2 = y1 + hud_h

        # Command color mapping
        cmd = decision.command
        if cmd == "STOP":
            border_col = (0, 0, 240)    # Red
            txt_col    = (50, 50, 255)
            cmd_display = "STOP"
        elif is_wall_coll:
            border_col = (0, 165, 255)  # Amber
            txt_col    = (0, 220, 255)
            if getattr(decision, "decision", "") == "TURN":
                cmd_display = f"AVOID -> {cmd}"
            else:
                cmd_display = f"HAZARD: {cmd}"
        elif cmd == "CAUTION":
            border_col = (0, 165, 255)  # Amber
            txt_col    = (0, 200, 255)
            cmd_display = "CAUTION"
        elif cmd == "STRAIGHT":
            border_col = (50, 220, 50)  # Green
            txt_col    = (70, 255, 70)
            cmd_display = "GO STRAIGHT"
        elif cmd in ("SLIGHT_LEFT", "LEFT"):
            border_col = (255, 180, 30)  # Cyan
            txt_col    = (255, 210, 50)
            cmd_display = "SLIGHT LEFT" if cmd == "SLIGHT_LEFT" else "TURN LEFT"
        elif cmd in ("SLIGHT_RIGHT", "RIGHT"):
            border_col = (255, 180, 30)  # Cyan
            txt_col    = (255, 210, 50)
            cmd_display = "SLIGHT RIGHT" if cmd == "SLIGHT_RIGHT" else "TURN RIGHT"
        else:
            border_col = (180, 180, 180)
            txt_col    = (220, 220, 220)
            cmd_display = cmd

        # Semi-transparent dark background
        overlay = panel.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 15, 25), -1)
        cv2.addWeighted(overlay, 0.85, panel, 0.15, 0, panel)

        # High-contrast border
        cv2.rectangle(panel, (x1, y1), (x2, y2), border_col, 2)
        cv2.rectangle(panel, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), (0, 0, 0), 1)

        # Line 1: Header + FPS
        cv2.putText(panel, "NAVIGATION DECISION", (x1 + 8, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (160, 160, 190), 1, cv2.LINE_AA)
        fps_text = f"{fps:.0f} FPS"
        (fw, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        cv2.putText(panel, fps_text, (x2 - fw - 8, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (120, 220, 140), 1, cv2.LINE_AA)

        # Line 2: Large Bold Command Display
        cv2.putText(panel, cmd_display, (x1 + 8, y1 + 42),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, txt_col, 2, cv2.LINE_AA)

        # Line 3: Clearance and Score metrics
        clr_pct = int(getattr(decision, "clearance", 0.0) * 100)
        score_val = getattr(decision, "score", 0.0)
        metric_txt = f"Clearance: {clr_pct}%  |  Score: {score_val:.2f}"
        cv2.putText(panel, metric_txt, (x1 + 8, y1 + 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 220), 1, cv2.LINE_AA)

        # Line 4 (if wall alert):
        if is_wall_coll:
            alert_txt = "WALL COLLISION HAZARD!"
            cv2.putText(panel, alert_txt, (x1 + 8, y1 + 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (50, 50, 255), 1, cv2.LINE_AA)
        elif lat_warn:
            alert_txt = f"WALL PROXIMITY: {lat_warn}"
            cv2.putText(panel, alert_txt, (x1 + 8, y1 + 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 165, 255), 1, cv2.LINE_AA)

    def _bottom_left_label(self, panel: np.ndarray, text: str) -> None:
        """Draw small statistics pill in bottom-left corner."""
        H, _ = panel.shape[:2]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.rectangle(panel, (6, H - th - 10), (14 + tw, H - 4), (0, 0, 0), -1)
        cv2.putText(panel, text, (10, H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 200), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Panel 2 — Free-Space Colour Overlay
    # ------------------------------------------------------------------

    def _panel_freespace(
        self,
        frame: np.ndarray,
        freespace_result,
    ) -> np.ndarray:
        panel = self._resize_panel(frame.copy())

        if freespace_result is not None and self.show_freespace:
            lm = cv2.resize(
                freespace_result.label_map,
                (self.panel_w, self.panel_h),
                interpolation=cv2.INTER_NEAREST,
            )
            overlay = np.zeros_like(panel)
            overlay[lm == 0] = self.color_free      # FREE   → green
            overlay[lm == 1] = self.color_obstacle  # OBS    → red
            overlay[lm == 2] = self.color_unknown   # UNKNOWN→ amber

            cv2.addWeighted(overlay, self.fs_alpha, panel, 1 - self.fs_alpha, 0, panel)

            # Legend
            legends = [("FREE",    self.color_free),
                       ("OBSTACLE",self.color_obstacle),
                       ("UNKNOWN", self.color_unknown)]
            lx = 10
            for name, col in legends:
                cv2.rectangle(panel, (lx, self.panel_h - 22),
                              (lx + 14, self.panel_h - 8), col, -1)
                cv2.putText(panel, name, (lx + 17, self.panel_h - 9),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
                lx += 90

            stats = freespace_result.statistics
            self._corner_label(
                panel,
                f"Free {stats['free_fraction']*100:.0f}%  "
                f"Obs {stats['obstacle_fraction']*100:.0f}%  "
                f"Unk {stats['unknown_fraction']*100:.0f}%",
            )

        self._draw_panel_title(panel, "Free-Space Overlay")
        return panel

    # ------------------------------------------------------------------
    # Panel 3 — B&W Camera Background + 2D Nav Grid + Path Calculation Lines
    # ------------------------------------------------------------------

    def _panel_navigation_bw(
        self,
        frame: np.ndarray,
        spatial_map,
        candidates: List,
        decision,
        geometry_3d_result: Optional[Any] = None,
    ) -> np.ndarray:
        """
        Background: greyscale camera frame with edge-enhanced detection cues.
        Foreground: semi-transparent coloured grid + candidate corridors and obstacle conflict lines.
        """
        H, W = self.panel_h, self.panel_w
        panel_base = self._resize_panel(frame.copy())

        # --- 1. Convert to B&W with boosted contrast
        grey = cv2.cvtColor(panel_base, cv2.COLOR_BGR2GRAY)
        grey = cv2.equalizeHist(grey)
        edges = cv2.Canny(grey, 40, 120)
        edges_col = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        edges_col[:, :, 0] = 0; edges_col[:, :, 2] = 0  # faint green edge accents
        panel = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
        cv2.addWeighted(edges_col, 0.35, panel, 1.0, 0, panel)

        if spatial_map is None:
            self._draw_panel_title(panel, "B&W + Navigation Grid")
            return panel

        rows = spatial_map.rows
        cols = spatial_map.cols
        cw = W // cols
        ch = H // rows

        # --- 2. Grid overlay (cells coloured by occupancy and free probability)
        grid_overlay = panel.copy()
        for r in range(rows):
            for c in range(cols):
                cell = spatial_map.get_cell(r, c)
                if cell is None:
                    continue
                fp   = cell.free_prob
                occ  = cell.occupancy
                unc  = cell.uncertainty
                x1, y1 = c * cw, r * ch
                x2, y2 = x1 + cw - 1, y1 + ch - 1

                # Cell colour: green=free, red=occupied, amber=uncertain
                g = int(fp  * 160)
                b = int(occ * 160)
                a = int(unc * 80)
                color = (b, g, a)
                cv2.rectangle(grid_overlay, (x1, y1), (x2, y2), color, -1)
                cv2.rectangle(grid_overlay, (x1, y1), (x2, y2), (50, 50, 50), 1)

        cv2.addWeighted(grid_overlay, self.grid_alpha + 0.15, panel, 1 - self.grid_alpha - 0.15, 0, panel)

        # --- 3. Path Calculation Lines: Candidate Corridors & Conflict Detection
        if self.show_paths and candidates:
            # First pass: Non-selected candidates (draw trajectory lines + obstacle conflict marks)
            for cand in candidates:
                if cand.is_stop or not cand.points:
                    continue
                if cand.direction == decision.selected_path_direction:
                    continue  # selected path drawn prominently in pass 2

                pts_px = [(c * cw + cw // 2, r * ch + ch // 2) for r, c in cand.points]
                # Subtle line for unselected candidate
                for i in range(len(pts_px) - 1):
                    cv2.line(panel, pts_px[i], pts_px[i + 1], (90, 90, 110), 1, cv2.LINE_AA)

                # End tag with angle and 3D metric clearance
                end_x, end_y = pts_px[-1]
                c3d_val = getattr(cand, "corridor_3d_clearance_m", 0.0)
                tag_txt = f"{cand.angle_deg:+.0f}d ({c3d_val:.1f}m)" if c3d_val > 0.0 else f"{cand.angle_deg:+.0f}d"
                cv2.putText(panel, tag_txt, (end_x - 14, end_y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (150, 180, 220), 1)

                # If this path had high risk or collided with an obstacle, draw a red collision cross
                if cand.risk > 0.30 or cand.clearance < 0.25:
                    # Find first high-risk cell along the trajectory
                    for r, c in cand.points:
                        cell = spatial_map.get_cell(r, c)
                        if cell and cell.occupancy > 0.40:
                            ox, oy = c * cw + cw // 2, r * ch + ch // 2
                            # Red 'X' conflict marker
                            cv2.line(panel, (ox - 4, oy - 4), (ox + 4, oy + 4), (0, 0, 220), 2)
                            cv2.line(panel, (ox + 4, oy - 4), (ox - 4, oy + 4), (0, 0, 220), 2)
                            break

            # Second pass: SELECTED Candidate (Full walking corridor with boundaries and rungs)
            sel_cand = next((c for c in candidates if c.direction == decision.selected_path_direction and not c.is_stop), None)
            if sel_cand and len(sel_cand.points) >= 2:
                half_w = max(int((sel_cand.width * cw) / 2.0), 10)
                left_pts = [(c * cw + cw // 2 - half_w, r * ch + ch // 2) for r, c in sel_cand.points]
                right_pts = [(c * cw + cw // 2 + half_w, r * ch + ch // 2) for r, c in sel_cand.points]
                center_pts = [(c * cw + cw // 2, r * ch + ch // 2) for r, c in sel_cand.points]

                # Corridor polygon fill
                poly = np.array(left_pts + right_pts[::-1], dtype=np.int32)
                overlay = panel.copy()
                corridor_color = (0, 255, 255)  # Vibrant Neon Yellow
                cv2.fillPoly(overlay, [poly], (0, 180, 220))
                cv2.addWeighted(overlay, 0.25, panel, 0.75, 0, panel)

                # Corridor Left & Right boundary lines
                cv2.polylines(panel, [np.array(left_pts, dtype=np.int32)], False, corridor_color, 2, cv2.LINE_AA)
                cv2.polylines(panel, [np.array(right_pts, dtype=np.int32)], False, corridor_color, 2, cv2.LINE_AA)

                # Centerline with forward chevrons
                for i in range(len(center_pts) - 1):
                    cv2.line(panel, center_pts[i], center_pts[i + 1], corridor_color, 2, cv2.LINE_AA)
                for px, py in center_pts:
                    cv2.circle(panel, (px, py), 3, (0, 255, 0), -1)

                # Distance rungs across the corridor
                for i in range(0, len(left_pts), 2):
                    cv2.line(panel, left_pts[i], right_pts[i], (0, 200, 255), 1, cv2.LINE_AA)

                # Score pill at midpoint
                mid = center_pts[len(center_pts) // 2]
                c3d_sel = getattr(sel_cand, "corridor_3d_clearance_m", 0.0)
                c3d_str = f" | 3D: {c3d_sel:.1f}m" if c3d_sel > 0.0 else ""
                score_txt = f"{sel_cand.direction} ({sel_cand.score:.2f}{c3d_str})"
                (tw, th), _ = cv2.getTextSize(score_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                cv2.rectangle(panel, (mid[0] + 6, mid[1] - th - 6), (mid[0] + tw + 14, mid[1] + 4), (0, 0, 0), -1)
                cv2.putText(panel, score_txt, (mid[0] + 10, mid[1] - 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.44, corridor_color, 1, cv2.LINE_AA)

        # --- 4. User position dot (bottom-centre)
        ux = (cols // 2) * cw + cw // 2
        uy = (rows - 1) * ch + ch // 2
        cv2.circle(panel, (ux, uy), 10, (0, 255, 255), -1)
        cv2.circle(panel, (ux, uy), 10, (0, 0, 0),     2)
        cv2.putText(panel, "YOU", (ux - 14, uy + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)

        # --- 5. Direction arrow overlay (large, centred)
        self._draw_direction_arrow(panel, decision.command)

        self._draw_panel_title(panel, "3D Geometry & Corridor Lines")
        return panel

    # ------------------------------------------------------------------
    # Panel 4 — Decision Recommendation + Path Scoring Calculation Breakdown
    # ------------------------------------------------------------------

    def _panel_decision(
        self,
        decision,
        fps: float,
        frame_id: int,
        latency_ms: float,
        detection_result,
        freespace_result,
        candidates: Optional[List] = None,
        wall_proximity: Optional[dict] = None,
        geometry_3d_result: Optional[Any] = None,
    ) -> np.ndarray:
        panel = np.zeros((self.panel_h, self.panel_w, 3), dtype=np.uint8)
        panel[:] = (12, 12, 28)  # very dark navy

        cmd   = decision.command
        color = self._CMD_COLORS.get(cmd, (200, 200, 200))
        font  = cv2.FONT_HERSHEY_DUPLEX

        # Glow effect: draw command in slightly larger blurred text first
        glow = panel.copy()
        cv2.putText(glow, cmd, (16, 52), font, 1.4, color, 6)
        cv2.GaussianBlur(glow, (11, 11), 0, glow)
        cv2.addWeighted(glow, 0.5, panel, 1.0, 0, panel)

        # Solid command text
        cv2.putText(panel, cmd, (16, 52), font, 1.4, color, 2)

        # Recommendation header pill
        cv2.putText(panel, "ACTION COMMAND", (16, 22), font, 0.46, (150, 150, 190), 1)

        # Score & Clearance bars
        bar_x0, bar_x1 = 16, self.panel_w - 16
        bar_y0, bar_y1 = 66, 78
        sf = max(0.0, min(1.0, decision.score))
        cv2.rectangle(panel, (bar_x0, bar_y0), (bar_x1, bar_y1), (35, 35, 55), -1)
        cv2.rectangle(panel, (bar_x0, bar_y0),
                      (bar_x0 + int((bar_x1 - bar_x0) * sf), bar_y1),
                      color, -1)
        cv2.putText(panel, f"Selected Score: {decision.score:.3f} | Clearance: {decision.clearance:.2f}",
                    (bar_x0, bar_y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 190, 220), 1)

        # State and Dynamic Conflict Banner
        y = 112
        dec_type = getattr(decision, "decision", "GO")
        conflict_txt = ""
        if getattr(decision, "dynamic_conflict", False):
            ttc = getattr(decision, "time_to_possible_conflict", None)
            conflict_txt = f" | [CONFLICT] TTC {ttc:.1f}s" if ttc is not None else " | [CONFLICT]"
        reason_txt = getattr(decision, "reason", "")
        cv2.putText(panel, f"STATE: {dec_type}{conflict_txt} | {reason_txt[:38]}",
                    (bar_x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1)

        # Wall proximity indicator + 3D metric clearance
        if wall_proximity:
            lat_w = wall_proximity.get("lateral_warning")
            front_coll = wall_proximity.get("is_frontal_collision", False)
            min_free = wall_proximity.get("min_frontal_free", 1.0)
            f3d = wall_proximity.get("frontal_clearance_3d_m")
            f3d_str = f" | 3D: {f3d:.1f}m" if f3d is not None else ""
            wall_str = f"WALL MONITOR: Front Free {min_free*100:.0f}%{f3d_str}"
            if front_coll:
                wall_str += " | [HAZARD] COLLISION"
                w_col = (50, 50, 255)
            elif lat_w:
                wall_str += f" | [CLOSE] {lat_w}"
                w_col = (0, 165, 255)
            else:
                wall_str += " | CLEAR"
                w_col = (100, 220, 100)
            y += 16
            cv2.putText(panel, wall_str, (bar_x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, w_col, 1)

        # 3D Physical Geometry Pose & Recommendation
        if geometry_3d_result is not None:
            y += 16
            g_str = f"3D POSE: Floor ~{geometry_3d_result.floor_height_m:.1f}m | Pitch: {geometry_3d_result.pitch_deg:+.1f}d | 3D Rec: {geometry_3d_result.best_direction}"
            cv2.putText(panel, g_str, (bar_x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 220, 255), 1)

        # Performance & Stats row
        y += 18
        stats_str = f"FPS: {fps:.1f}  |  Latency: {latency_ms:.0f}ms  |  Detections: {detection_result.num_detections}"
        cv2.putText(panel, stats_str, (bar_x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 200, 140), 1)

        # Divider
        y += 10
        cv2.line(panel, (bar_x0, y), (bar_x1, y), (50, 50, 80), 1)

        # Stage A: Perceptual Support & Observation Validity Diagnostics
        crit_ids = getattr(decision, "critical_entities", [])
        cam_sup = getattr(decision, "camera_support", 1.0)
        admiss = getattr(decision, "admissibility_status", "ADMISSIBLE")
        crit_str = f"Ek:{crit_ids}" if crit_ids else "Ek:None"
        cam_col = (100, 255, 100) if admiss == "ADMISSIBLE" else (50, 150, 255)
        y += 16
        sup_str = f"CAM SUPPORT: {cam_sup:.2f} | {crit_str} | {admiss}"
        cv2.putText(panel, sup_str, (bar_x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, cam_col, 1)

        # Table Header
        y += 16
        cv2.putText(panel, "CANDIDATE CORRIDOR RANKING:", (bar_x0, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1)
        y += 16
        col_hdr = f"{'DIR':10s} {'SCORE':5s} {'3D(m)':5s} {'CLEAR':5s} {'STATUS'}"
        cv2.putText(panel, col_hdr, (bar_x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (120, 120, 160), 1)
        y += 16

        # Candidate table entries
        cand_dict = {c.direction: c for c in candidates} if candidates else {}
        corridor_records = getattr(decision, "corridor_support_records", {})

        for s in decision.all_scores:
            d_name = s["direction"]
            score_val = s["score"]
            is_sel = (d_name == decision.selected_path_direction)

            cand_obj = cand_dict.get(d_name)
            clr_val = cand_obj.clearance if cand_obj else 0.0
            risk_val = cand_obj.risk if cand_obj else 0.0
            c3d_val = getattr(cand_obj, "corridor_3d_clearance_m", 0.0) if cand_obj else 0.0
            sup_meta = corridor_records.get(d_name, {})
            rho_val = sup_meta.get("support", 1.0)

            is_final_stop = (cmd == "STOP") or bool(getattr(decision, "is_stop", False))

            if is_final_stop:
                if d_name == "STOP":
                    status = "FINAL (STOP)"
                    row_col = (50, 50, 240)
                    prefix = "> "
                elif sup_meta.get("status") == "INADMISSIBLE_LOW_SUPPORT":
                    status = "LOW_RHO (INADM)"
                    row_col = (50, 150, 255)
                    prefix = "  "
                elif risk_val > 0.35 or clr_val < 0.20:
                    status = "BLOCKED (OBS)"
                    row_col = (70, 70, 220)
                    prefix = "  "
                else:
                    status = "UNAPPROVED CANDIDATE"
                    row_col = (110, 115, 145)
                    prefix = "  "
            elif is_sel:
                status = "BEST (SELECTED)"
                row_col = (0, 255, 255)
                prefix = "> "
            elif sup_meta.get("status") == "INADMISSIBLE_LOW_SUPPORT":
                status = "LOW_RHO (INADM)"
                row_col = (50, 150, 255)
                prefix = "  "
            elif risk_val > 0.35 or clr_val < 0.20:
                status = "BLOCKED (OBS)"
                row_col = (70, 70, 220)
                prefix = "  "
            else:
                status = "AVAILABLE"
                row_col = (140, 140, 170)
                prefix = "  "

            row_str = f"{prefix}{d_name:8s} {score_val:5.2f} {c3d_val:4.1f}m {clr_val:5.2f} {status}"
            y += 15
            cv2.putText(panel, row_str, (bar_x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, row_col, 1)
            y += 16
            if y > self.panel_h - 20:
                break

        self._draw_panel_title(panel, "Decision & Path Calculation Metrics")
        return panel

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _draw_direction_arrow(self, panel: np.ndarray, command: str) -> None:
        """Draw a large faint direction arrow in the centre of the panel."""
        H, W = panel.shape[:2]
        cx, cy = W // 2, H // 2
        color = self._CMD_COLORS.get(command, (200, 200, 200))
        overlay = panel.copy()
        size = min(W, H) // 5

        if command == "STRAIGHT":
            cv2.arrowedLine(overlay, (cx, cy + size), (cx, cy - size),
                            color, 6, tipLength=0.35)
        elif command in ("SLIGHT_LEFT", "LEFT"):
            ang = 0.5 if "SLIGHT" in command else 1.0
            ex = int(cx - size * ang); ey = cy - size // 2
            cv2.arrowedLine(overlay, (cx + size // 2, cy + size // 2),
                            (ex, ey), color, 6, tipLength=0.35)
        elif command in ("SLIGHT_RIGHT", "RIGHT"):
            ang = 0.5 if "SLIGHT" in command else 1.0
            ex = int(cx + size * ang); ey = cy - size // 2
            cv2.arrowedLine(overlay, (cx - size // 2, cy + size // 2),
                            (ex, ey), color, 6, tipLength=0.35)
        elif command in ("STOP", "CAUTION"):
            # X marker
            cv2.line(overlay, (cx - size, cy - size), (cx + size, cy + size), color, 7)
            cv2.line(overlay, (cx + size, cy - size), (cx - size, cy + size), color, 7)

        cv2.addWeighted(overlay, 0.22, panel, 0.78, 0, panel)

    def _draw_panel_title(self, panel: np.ndarray, title: str) -> None:
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(panel, title, (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 230), 1)
        cv2.line(panel, (0, 28), (panel.shape[1], 28), (50, 50, 70), 1)

    def _corner_label(self, panel: np.ndarray, text: str) -> None:
        """Small label in top-right corner."""
        H, W = panel.shape[:2]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.rectangle(panel, (W - tw - 10, 2), (W - 2, th + 8), (0, 0, 0), -1)
        cv2.putText(panel, text, (W - tw - 6, th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 200), 1)

    def _draw_disclaimer(self, composite: np.ndarray) -> None:
        """Deprecated: disclaimer removed for technical documentation dashboards."""
        pass

    def _resize_panel(self, img: np.ndarray) -> np.ndarray:
        if img.shape[1] != self.panel_w or img.shape[0] != self.panel_h:
            img = cv2.resize(img, (self.panel_w, self.panel_h))
        return img

    def _ensure_size(self, img: np.ndarray) -> np.ndarray:
        return self._resize_panel(img)

    def _init_tts(self) -> None:
        try:
            import pyttsx3
            self._tts_engine = pyttsx3.init()
            self._tts_engine.setProperty("rate", 150)
            logger.info("TTS engine initialized.")
        except Exception as exc:
            logger.warning("TTS init failed (%s) — disabling.", exc)
            self.tts_enabled = False

    def _speak(self, text: str) -> None:
        if self._tts_engine:
            try:
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
            except Exception as exc:
                logger.warning("TTS speak error: %s", exc)

    # =========================================================================
    # STAGE B: DUAL-CAMERA MERGED DASHBOARD
    # =========================================================================

    def render_dual(
        self,
        frame0: np.ndarray,
        frame1: np.ndarray,
        detection_result0,
        tracks0: List,
        detection_result1,
        tracks1: List,
        entity_states: dict,
        associations: List,
        candidates: List,
        decision,
        corridor_support_records: dict,
        fps: float = 0.0,
        frame_id: int = 0,
        latency_ms: float = 0.0,
        freespace_result0: Optional[Any] = None,
        freespace_result1: Optional[Any] = None,
        spatial_map: Optional[Any] = None,
        geometry_3d_result: Optional[Any] = None,
        wall_proximity: Optional[dict] = None,
        frame_state: Optional[Any] = None,
    ) -> np.ndarray:
        """
        Renders the Stage B Dual-Camera Merged Dashboard:
          Top: CAM0 (Primary Left, -17.5 deg) and CAM1 (Primary Right, +17.5 deg) feeds side-by-side
               with free-space segmentation, automotive reversing corridor guidelines projected
               into both camera views, calibrated overlap seam shading, and cross-camera track links.
          Bottom-Left: Safety / Traversability Map (2D BEV) with dominant selected corridor and dual FOV rays.
          Bottom-Right: Multi-Camera Guidance & Predictive Telemetry with semantic values (no 0.00 / -- artifacts).
        """
        top_w = 675
        top_h = 380

        # Determine overlap uncertainty state
        if frame_state is not None and getattr(frame_state, "multi_camera", None) is not None:
            ov_state = frame_state.multi_camera.overlap_state
            ov_details = frame_state.multi_camera.overlap_details
            assoc_conf_val = frame_state.multi_camera.association_confidence
        else:
            ov_state, _, ov_details, assoc_conf_val, _ = compute_overlap_state(
                entity_states=entity_states,
                associations=associations,
            )

        # 1. Render Camera 0 & Camera 1 panels with shared world guidance projected into both
        p_cam0 = self._panel_dual_feed(
            frame0, detection_result0, tracks0,
            camera_id="CAM0", title="CAM0: PRIMARY LEFT (Yaw -17.5 deg, FOV [-50 to +15 deg])",
            overlap_side="right", target_w=top_w, target_h=top_h,
            entity_states=entity_states,
            freespace_result=freespace_result0,
            candidates=candidates,
            decision=decision,
            wall_proximity=wall_proximity,
            fps=fps,
            frame_id=frame_id,
            spatial_map=spatial_map,
            overlap_state=ov_state,
            overlap_details=ov_details,
        )
        p_cam1 = self._panel_dual_feed(
            frame1, detection_result1, tracks1,
            camera_id="CAM1", title="CAM1: PRIMARY RIGHT (Yaw +17.5 deg, FOV [-15 to +50 deg])",
            overlap_side="left", target_w=top_w, target_h=top_h,
            entity_states=entity_states,
            freespace_result=freespace_result1,
            candidates=candidates,
            decision=decision,
            wall_proximity=wall_proximity,
            fps=fps,
            frame_id=frame_id,
            spatial_map=spatial_map,
            overlap_state=ov_state,
            overlap_details=ov_details,
        )

        # Center separator bar
        sep = np.zeros((top_h, 10, 3), dtype=np.uint8)
        sep[:] = (40, 40, 45)
        top_composite = np.hstack([p_cam0, sep, p_cam1])

        # Draw cross-camera association lines connecting matching boxes
        self._draw_cross_camera_links(
            top_composite, top_w, 10, tracks0, tracks1, associations, detection_result0, detection_result1
        )

        # Unified Shared Navigation Trajectory: Rendered ONCE on the combined composite
        if self.show_paths and candidates and decision:
            self._draw_unified_dual_trajectory(
                top_composite,
                candidates=candidates,
                decision=decision,
                wall_proximity=wall_proximity,
                spatial_map=spatial_map,
            )

        # 2. Render Bottom Panels
        bot_bev_w = 580
        bot_telem_w = 1360 - bot_bev_w
        bot_h = 360

        p_bev = self._panel_dual_bev(
            entity_states=entity_states,
            candidates=candidates,
            decision=decision,
            target_w=bot_bev_w,
            target_h=bot_h,
            spatial_map=spatial_map,
            overlap_state=ov_state,
        )
        p_telem = self._panel_dual_telemetry(
            entity_states=entity_states,
            corridor_support_records=corridor_support_records,
            decision=decision,
            candidates=candidates,
            wall_proximity=wall_proximity,
            geometry_3d_result=geometry_3d_result,
            fps=fps,
            frame_id=frame_id,
            latency_ms=latency_ms,
            target_w=bot_telem_w,
            target_h=bot_h,
            overlap_state=ov_state,
            assoc_conf=assoc_conf_val,
            frame_state=frame_state,
        )

        bot_composite = np.hstack([p_bev, p_telem])

        # Stack into full 1360x768 composite
        composite = np.vstack([top_composite, bot_composite])

        if self.show_structured_overlay and frame_state is not None:
            self._draw_structured_overlay(composite, frame_state)

        if self.tts_enabled and decision and decision.command != self._last_tts_cmd:
            self._speak(decision.command)
            self._last_tts_cmd = decision.command

        self.last_frame = composite
        if frame_state is not None:
            self.last_frame_state = frame_state
        return composite

    def _panel_dual_feed(
        self,
        frame: np.ndarray,
        det_result,
        tracks: List,
        camera_id: str,
        title: str,
        overlap_side: str,
        target_w: int,
        target_h: int,
        entity_states: dict,
        freespace_result: Optional[Any] = None,
        candidates: Optional[List] = None,
        decision: Optional[Any] = None,
        wall_proximity: Optional[dict] = None,
        fps: float = 0.0,
        frame_id: int = 0,
        spatial_map: Optional[Any] = None,
        overlap_state: str = "NO_TARGET",
        overlap_details: str = "",
    ) -> np.ndarray:
        p = cv2.resize(frame, (target_w, target_h))
        orig_h, orig_w = frame.shape[:2]
        sx = target_w / float(orig_w)
        sy = target_h / float(orig_h)

        # 1. Free-space colour overlay (translucent green on navigable floor)
        if freespace_result is not None and self.show_freespace and hasattr(freespace_result, "label_map"):
            lm = cv2.resize(
                freespace_result.label_map,
                (target_w, target_h),
                interpolation=cv2.INTER_NEAREST,
            )
            fs_overlay = np.zeros_like(p)
            fs_overlay[lm == 0] = self.color_free      # FREE -> green
            fs_overlay[lm == 1] = self.color_obstacle  # OBS -> red
            cv2.addWeighted(fs_overlay, self.fs_alpha, p, 1.0 - self.fs_alpha, 0, p)

        # 2. Geometric Overlap Seam & Calibrated World-Forward (0 deg) Reference
        # CAM0: yaw -17.5 deg, overlap [-15 deg, +15 deg] -> local [+2.5 deg, +32.5 deg]
        # CAM1: yaw +17.5 deg, overlap [-15 deg, +15 deg] -> local [-32.5 deg, -2.5 deg]
        # Pinhole FOV calculation (HFOV = 65 deg, half-angle = 32.5 deg)
        tan_hfov = math.tan(math.radians(32.5))
        tan_wf = math.tan(math.radians(17.5))
        tan_ov_edge = math.tan(math.radians(2.5))

        # World Forward pixel column (0 deg heading)
        if camera_id == "CAM0":
            u_wf = int((target_w / 2.0) * (1.0 + tan_wf / tan_hfov))       # ~0.748 W
            u_ov_boundary = int((target_w / 2.0) * (1.0 + tan_ov_edge / tan_hfov))  # ~0.534 W
        else:
            u_wf = int((target_w / 2.0) * (1.0 - tan_wf / tan_hfov))       # ~0.252 W
            u_ov_boundary = int((target_w / 2.0) * (1.0 - tan_ov_edge / tan_hfov))  # ~0.466 W

        # Overlap region shading
        overlay = p.copy()
        if overlap_state == "STABLE":
            ov_col = (0, 200, 220)
            ov_alpha = 0.10
        elif overlap_state == "AMBIGUOUS":
            ov_col = (0, 150, 240)
            ov_alpha = 0.12
        elif overlap_state == "INCONSISTENT":
            ov_col = (0, 60, 240)
            ov_alpha = 0.14
        else:
            ov_col = (70, 100, 130)
            ov_alpha = 0.06

        if overlap_side == "right":
            # CAM0 overlap zone: u_ov_boundary to target_w
            cv2.rectangle(overlay, (u_ov_boundary, 28), (target_w, target_h - 22), ov_col, -1)
            cv2.line(p, (u_ov_boundary, 28), (u_ov_boundary, target_h - 22), ov_col, 1, cv2.LINE_AA)
            cv2.putText(p, f"OVERLAP [-15°..+15°] -> [{overlap_state}]", (u_ov_boundary + 6, target_h - 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, ov_col, 1, cv2.LINE_AA)
        else:
            # CAM1 overlap zone: 0 to u_ov_boundary
            cv2.rectangle(overlay, (0, 28), (u_ov_boundary, target_h - 22), ov_col, -1)
            cv2.line(p, (u_ov_boundary, 28), (u_ov_boundary, target_h - 22), ov_col, 1, cv2.LINE_AA)
            cv2.putText(p, f"<- OVERLAP [{overlap_state}]", (6, target_h - 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, ov_col, 1, cv2.LINE_AA)

        cv2.addWeighted(overlay, ov_alpha, p, 1.0 - ov_alpha, 0, p)

        # Subtle Calibrated World-Forward (0 deg) Indicator
        if 0 <= u_wf < target_w:
            cv2.line(p, (u_wf, 28), (u_wf, 45), (0, 220, 255), 1, cv2.LINE_AA)
            cv2.line(p, (u_wf, target_h - 45), (u_wf, target_h - 22), (0, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(p, "0° FWD", (u_wf - 18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 220, 255), 1, cv2.LINE_AA)

        # Navigation Decision HUD
        if camera_id == "CAM0":
            self._draw_dual_decision_hud(
                p, decision=decision, fps=fps, frame_id=frame_id, wall_proximity=wall_proximity
            )
        else:
            self._draw_dual_decision_hud_cam1(
                p, decision=decision, wall_proximity=wall_proximity
            )

        # 4. De-Cluttered Object Overlay (Section 8: Safety vs Ambient Object Perception)
        crit_ids = list(getattr(decision, "critical_entities", [])) if decision else []
        has_conflict = bool(getattr(decision, "dynamic_conflict", False))
        clr_val = getattr(decision, "clearance", 1.0) if decision else 1.0

        if det_result and hasattr(det_result, "objects"):
            for obj in det_result.objects:
                box = getattr(obj, "bbox", getattr(obj, "box", None))
                if box is None or len(box) < 4:
                    continue
                x1 = int(box[0] * sx)
                y1 = int(box[1] * sy)
                x2 = int(box[2] * sx)
                y2 = int(box[3] * sy)

                tid = getattr(obj, "track_id", None)
                is_crit = (tid is not None and tid in crit_ids)

                # Check entity handover & overlap status from entity_states
                is_handover_crit = False
                handover_badge = ""
                box_color = (0, 230, 0)
                if tid is not None and entity_states:
                    for ent in entity_states.values():
                        obs = ent.observations.get(camera_id)
                        if obs and obs.track_id == tid:
                            st = getattr(ent, "responsibility_state", "PRIMARY")
                            if st in ("PRE_ARM", "TRANSFER", "SECONDARY") and (is_crit or clr_val < 0.6):
                                is_handover_crit = True
                                handover_badge = f" [{st}]"
                                box_color = (255, 50, 255) if st == "TRANSFER" else (0, 215, 255)
                            break

                # Immediate navigation hazard vs ambient entity
                is_hazard = is_crit or has_conflict or is_handover_crit

                if is_hazard:
                    h_color = (0, 0, 240) if (is_crit or has_conflict) else box_color
                    badge = " [CRITICAL]" if is_crit else (" [CONFLICT]" if has_conflict else handover_badge)
                    cv2.rectangle(p, (x1, y1), (x2, y2), h_color, 2)
                    lbl = f"{obj.class_name.upper()}:{obj.confidence:.2f}{badge}"
                    cv2.rectangle(p, (x1, max(28, y1 - 20)), (x1 + len(lbl) * 8 + 6, max(48, y1)), (0, 0, 0), -1)
                    cv2.putText(p, lbl, (x1 + 4, max(42, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.40, h_color, 1, cv2.LINE_AA)
                else:
                    # Ambient perceived entity: subtle, thin corner brackets (non-distracting)
                    bracket_col = (110, 115, 125)
                    b_len = min(10, max(4, (x2 - x1) // 4), max(4, (y2 - y1) // 4))
                    # Corners
                    cv2.line(p, (x1, y1), (x1 + b_len, y1), bracket_col, 1, cv2.LINE_AA)
                    cv2.line(p, (x1, y1), (x1, y1 + b_len), bracket_col, 1, cv2.LINE_AA)
                    cv2.line(p, (x2, y1), (x2 - b_len, y1), bracket_col, 1, cv2.LINE_AA)
                    cv2.line(p, (x2, y1), (x2, y1 + b_len), bracket_col, 1, cv2.LINE_AA)
                    cv2.line(p, (x1, y2), (x1 + b_len, y2), bracket_col, 1, cv2.LINE_AA)
                    cv2.line(p, (x1, y2), (x1, y2 - b_len), bracket_col, 1, cv2.LINE_AA)
                    cv2.line(p, (x2, y2), (x2 - b_len, y2), bracket_col, 1, cv2.LINE_AA)
                    cv2.line(p, (x2, y2), (x2, y2 - b_len), bracket_col, 1, cv2.LINE_AA)
                    cv2.putText(p, obj.class_name, (x1 + 3, y1 + 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (130, 135, 145), 1, cv2.LINE_AA)

        # Title bar
        cv2.rectangle(p, (0, 0), (target_w, 28), (20, 20, 25), -1)
        cv2.putText(p, title, (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 240), 1, cv2.LINE_AA)

        # Bottom Sub-banner (Camera FOV specs)
        cv2.rectangle(p, (0, target_h - 22), (target_w, target_h), (15, 15, 20), -1)
        if camera_id == "CAM0":
            spec_txt = "CAM0 | PRIMARY LEFT | Yaw: -17.5 deg | FOV: [-50 deg, +15 deg]"
            cv2.putText(p, spec_txt, (10, target_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (220, 200, 0), 1)
        else:
            spec_txt = "CAM1 | PRIMARY RIGHT | Yaw: +17.5 deg | FOV: [-15 deg, +50 deg]"
            cv2.putText(p, spec_txt, (10, target_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 80, 200), 1)

        return p

    def _draw_unified_dual_trajectory(
        self,
        top_composite: np.ndarray,
        candidates: Optional[List],
        decision,
        wall_proximity: Optional[dict] = None,
        spatial_map: Optional[Any] = None,
    ) -> None:
        """
        Render a single unified automotive reversing-style trajectory corridor across
        the combined Stage B dual-camera composite canvas (CAM0 + Seam + CAM1).

        Coordinate system and geometry:
          - Canvas dimensions: W=1360, H=380.
          - Shared visual reference point / trajectory origin: centered at the vertical
            center seam (cx = W/2 = 680, y_bottom = H - 4 = 376).
          - Fixed origin: regardless of steering angle (LEFT, RIGHT, STRAIGHT), the
            corridor base is anchored symmetrically at the center of the observer/rig.
          - Effective dual horizontal FOV: 100 degrees (spanning -50 deg on CAM0's left
            edge to +50 deg on CAM1's right edge), with 0 deg (world forward) aligning
            precisely with the central vertical seam.
          - Trajectory deflection: curves progressively into the left half (CAM0) for
            LEFT/SLIGHT_LEFT, into the right half (CAM1) for RIGHT/SLIGHT_RIGHT, and straight
            up along the seam for STRAIGHT.
          - Rendered exactly ONCE per logical dual-camera frame to eliminate duplicate lines.
        """
        if not candidates or decision is None:
            return

        H, W = top_composite.shape[:2]

        # Selected candidate (or fallback to straight / first candidate)
        sel = next((c for c in candidates if c.direction == decision.selected_path_direction and not c.is_stop), None)
        if sel is None:
            sel = next((c for c in candidates if not c.is_stop), candidates[0] if candidates else None)

        angle_deg = getattr(sel, "angle_deg", 0.0) if sel is not None else 0.0
        theta = math.radians(angle_deg)

        N = 36
        cx = W / 2.0             # 680.0 px (center seam)
        y_bottom = H - 24        # 356 px (anchored cleanly above bottom camera FOV specs banner)
        y_top = int(H * 0.44)    # 167 px (horizon lookahead)
        total_dy = y_bottom - y_top

        is_stop = (decision.command == "STOP") or getattr(decision, "is_stop", False)
        is_wall_coll = bool(wall_proximity and wall_proximity.get("is_frontal_collision"))
        is_caution = (decision.command == "CAUTION")

        # Dual array effective HFOV = 100 deg (half-HFOV = 50.0 deg)
        theta_hfov = math.radians(50.0)
        fx = (W / 2.0) / math.tan(theta_hfov)

        left_pts = []
        right_pts = []
        center_pts = []
        s_vals = []

        half_w_m = 0.35
        y_m_min = 1.10
        y_m_max = 4.00

        for i in range(N):
            s = i / float(N - 1)
            s_vals.append(s)
            y = int(y_bottom - s * total_dy)

            # Metric ground lookahead
            y_m = y_m_min + s * (y_m_max - y_m_min)

            # Progressive lateral deflection in world ground plane
            # dy_m starts strictly at 0.0 at s=0, keeping trajectory origin anchored at cx=680
            dy_m = y_m - y_m_min
            x_m = dy_m * math.tan(theta) + 0.35 * math.sin(theta) * (s ** 2) * 2.0

            def _proj(xm: float, ym: float) -> int:
                phi = math.atan2(xm, max(ym, 0.1))
                u = cx + fx * math.tan(phi)
                return int(np.clip(u, -1000, W + 1000))

            cx_proj = _proj(x_m, y_m)
            lx_proj = _proj(x_m - half_w_m, y_m)
            rx_proj = _proj(x_m + half_w_m, y_m)

            left_pts.append((lx_proj, y))
            right_pts.append((rx_proj, y))
            center_pts.append((cx_proj, y))

        # 1. Semi-transparent perspective ground carpet
        carpet_pts_l = [(int(np.clip(p[0], -50, W + 50)), p[1]) for p in left_pts]
        carpet_pts_r = [(int(np.clip(p[0], -50, W + 50)), p[1]) for p in right_pts[::-1]]
        carpet_poly = np.array(carpet_pts_l + carpet_pts_r, dtype=np.int32)
        carpet_overlay = top_composite.copy()
        if is_stop or is_wall_coll:
            carpet_color = (0, 30, 220)    # Red tint
        elif is_caution:
            carpet_color = (0, 140, 220)   # Amber tint
        else:
            carpet_color = (0, 210, 130)   # Emerald green tint
        cv2.fillPoly(carpet_overlay, [carpet_poly], carpet_color)
        cv2.addWeighted(carpet_overlay, 0.16, top_composite, 0.84, 0, top_composite)

        # 2. Curved guide rails with 3-zone color grading
        for i in range(N - 1):
            s_mid = (s_vals[i] + s_vals[i + 1]) / 2.0
            if is_stop or is_wall_coll:
                seg_color = (0, 0, 240)    # STOP: All Red
            elif is_caution:
                seg_color = (0, 0, 240) if s_mid <= 0.22 else (0, 200, 255)
            else:
                if s_mid <= 0.22:
                    seg_color = (0, 0, 240)    # Zone 1 (Close/Danger): Red
                elif s_mid <= 0.52:
                    seg_color = (0, 215, 255)  # Zone 2 (Caution): Amber/Yellow
                else:
                    seg_color = (50, 240, 50)  # Zone 3 (Safe): Neon Green

            # Left rail
            if not (left_pts[i][0] < -50 and left_pts[i + 1][0] < -50) and not (left_pts[i][0] > W + 50 and left_pts[i + 1][0] > W + 50):
                cv2.line(top_composite, left_pts[i], left_pts[i + 1], seg_color, 3, cv2.LINE_AA)
            # Right rail
            if not (right_pts[i][0] < -50 and right_pts[i + 1][0] < -50) and not (right_pts[i][0] > W + 50 and right_pts[i + 1][0] > W + 50):
                cv2.line(top_composite, right_pts[i], right_pts[i + 1], seg_color, 3, cv2.LINE_AA)

        # 3. Transverse distance rungs
        rung_indices = [
            (int(0.14 * (N - 1)), (0, 0, 240), "1.5m"),
            (int(0.31 * (N - 1)), (0, 180, 255), "2.0m"),
            (int(0.66 * (N - 1)), (50, 240, 50), "3.0m"),
            (N - 1, (50, 240, 50), ""),
        ]
        for idx, r_col, label in rung_indices:
            idx = min(idx, N - 1)
            lp, rp = left_pts[idx], right_pts[idx]
            if (rp[0] < -20) or (lp[0] > W + 20):
                continue
            color = (0, 0, 240) if (is_stop or is_wall_coll) else r_col
            # Main crossbar
            cv2.line(top_composite, lp, rp, color, 2, cv2.LINE_AA)
            # Outer tick marks
            if 0 <= lp[0] <= W:
                cv2.line(top_composite, (max(0, lp[0] - 8), lp[1]), lp, color, 2, cv2.LINE_AA)
            if 0 <= rp[0] <= W:
                cv2.line(top_composite, rp, (min(W - 1, rp[0] + 8), rp[1]), color, 2, cv2.LINE_AA)
            if label and (2 <= lp[0] - 32 <= W - 35):
                cv2.putText(top_composite, label, (max(2, lp[0] - 32), lp[1] + 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (220, 220, 220), 1, cv2.LINE_AA)

        # 4. Center dashed trajectory line with forward chevrons
        center_col = (0, 0, 240) if (is_stop or is_wall_coll) else (0, 255, 255)
        for i in range(N - 1):
            if i % 3 != 0:
                if -20 <= center_pts[i][0] <= W + 20 or -20 <= center_pts[i + 1][0] <= W + 20:
                    cv2.line(top_composite, center_pts[i], center_pts[i + 1], center_col, 2, cv2.LINE_AA)

        # Forward chevrons at 1/3 and 2/3 distance
        for k in (int(0.35 * (N - 1)), int(0.70 * (N - 1))):
            cx_k, cy_k = center_pts[k]
            if 10 <= cx_k <= W - 10:
                chev_left = (cx_k - 7, cy_k + 6)
                chev_right = (cx_k + 7, cy_k + 6)
                cv2.line(top_composite, chev_left, (cx_k, cy_k), center_col, 2, cv2.LINE_AA)
                cv2.line(top_composite, chev_right, (cx_k, cy_k), center_col, 2, cv2.LINE_AA)

        # 5. Obstacle / Wall Collision / STOP barrier bar
        clr = getattr(decision, "clearance", 1.0)
        has_barrier = is_stop or is_wall_coll or (clr < 0.80)
        if has_barrier:
            if is_stop or is_wall_coll:
                bar_s = min(0.25, max(0.08, clr * 0.4))
            else:
                bar_s = max(0.15, min(0.92, clr))
            bar_idx = min(N - 1, max(0, int(bar_s * (N - 1))))
            blp = left_pts[bar_idx]
            brp = right_pts[bar_idx]

            if not (brp[0] < 0 or blp[0] > W - 1):
                cv2.line(top_composite, blp, brp, (0, 0, 255), 5, cv2.LINE_AA)
                cv2.line(top_composite, blp, brp, (255, 255, 255), 2, cv2.LINE_AA)

                mid_x = (blp[0] + brp[0]) // 2
                mid_y = (blp[1] + brp[1]) // 2
                if 20 <= mid_x <= W - 20:
                    if is_wall_coll:
                        bar_txt = "WALL HAZARD"
                    elif is_stop:
                        bar_txt = "STOP"
                    else:
                        bar_txt = f"OBSTACLE ({clr * 3.5:.1f}m)"

                    (tw, th), _ = cv2.getTextSize(bar_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                    cv2.rectangle(top_composite, (mid_x - tw // 2 - 6, mid_y - th - 5),
                                  (mid_x + tw // 2 + 6, mid_y + 4), (0, 0, 220), -1)
                    cv2.rectangle(top_composite, (mid_x - tw // 2 - 6, mid_y - th - 5),
                                  (mid_x + tw // 2 + 6, mid_y + 4), (255, 255, 255), 1)
                    cv2.putText(top_composite, bar_txt, (mid_x - tw // 2, mid_y - 1),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # Label approximate local projection trajectory clearly
        lbl_proj = "APPROXIMATE TRAJECTORY (LOCAL PROJECTION)"
        (lw, lh), _ = cv2.getTextSize(lbl_proj, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        px1, py1 = int(cx - lw // 2) - 6, y_bottom - 36
        px2, py2 = int(cx + lw // 2) + 6, y_bottom - 20
        cv2.rectangle(top_composite, (px1, py1), (px2, py2), (18, 20, 26), -1)
        cv2.rectangle(top_composite, (px1, py1), (px2, py2), (55, 60, 75), 1)
        cv2.putText(top_composite, lbl_proj, (int(cx - lw // 2), y_bottom - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (190, 200, 215), 1, cv2.LINE_AA)

    def _draw_dual_decision_hud_cam1(
        self,
        panel: np.ndarray,
        decision,
        wall_proximity: Optional[dict] = None,
    ) -> None:
        """Render synchronized shared guidance pill on CAM1 feed."""
        if decision is None:
            return

        cmd = getattr(decision, "command", "STOP")
        is_wall_coll = bool(wall_proximity and wall_proximity.get("is_frontal_collision"))

        if cmd == "STOP":
            border_col = (0, 0, 240)
            txt_col    = (50, 50, 255)
            cmd_display = "STOP"
        elif is_wall_coll:
            border_col = (0, 165, 255)
            txt_col    = (0, 220, 255)
            if getattr(decision, "decision", "") == "TURN":
                cmd_display = f"AVOID -> {cmd}"
            else:
                cmd_display = f"HAZARD: {cmd}"
        elif cmd == "CAUTION":
            border_col = (0, 165, 255)
            txt_col    = (0, 200, 255)
            cmd_display = "CAUTION"
        elif cmd == "STRAIGHT":
            border_col = (50, 220, 50)
            txt_col    = (70, 255, 70)
            cmd_display = "GO STRAIGHT"
        elif cmd in ("SLIGHT_LEFT", "LEFT"):
            border_col = (255, 180, 30)
            txt_col    = (255, 210, 50)
            cmd_display = "SLIGHT LEFT" if cmd == "SLIGHT_LEFT" else "TURN LEFT"
        elif cmd in ("SLIGHT_RIGHT", "RIGHT"):
            border_col = (255, 180, 30)
            txt_col    = (255, 210, 50)
            cmd_display = "SLIGHT RIGHT" if cmd == "SLIGHT_RIGHT" else "TURN RIGHT"
        else:
            border_col = (180, 180, 180)
            txt_col    = (220, 220, 220)
            cmd_display = cmd

        hud_w = 265
        hud_h = 40
        x1, y1 = 12, 34
        x2, y2 = x1 + hud_w, y1 + hud_h

        overlay = panel.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 15, 25), -1)
        cv2.addWeighted(overlay, 0.85, panel, 0.15, 0, panel)

        cv2.rectangle(panel, (x1, y1), (x2, y2), border_col, 2)
        cv2.rectangle(panel, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), (0, 0, 0), 1)

        cv2.putText(panel, "SHARED GUIDANCE", (x1 + 8, y1 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (170, 170, 200), 1, cv2.LINE_AA)
        cv2.putText(panel, f"-> {cmd_display}", (x1 + 8, y1 + 32),
                    cv2.FONT_HERSHEY_DUPLEX, 0.50, txt_col, 1, cv2.LINE_AA)

    def _draw_dual_decision_hud(
        self,
        panel: np.ndarray,
        decision,
        fps: float = 0.0,
        frame_id: int = 0,
        wall_proximity: Optional[dict] = None,
    ) -> None:
        """Render navigation decision pill on top-left of CAM0 feed."""
        if decision is None:
            return

        cmd = getattr(decision, "command", "STOP")
        is_wall_coll = bool(wall_proximity and wall_proximity.get("is_frontal_collision"))
        lat_warn = (wall_proximity.get("lateral_warning") if wall_proximity else None) or getattr(decision, "wall_warning", None)
        has_wall_alert = is_wall_coll or bool(lat_warn)

        hud_w = 235
        hud_h = 76 if not has_wall_alert else 92
        x1, y1 = 12, 34
        x2, y2 = x1 + hud_w, y1 + hud_h

        if cmd == "STOP":
            border_col = (0, 0, 240)    # Red
            txt_col    = (50, 50, 255)
            cmd_display = "STOP"
        elif is_wall_coll:
            border_col = (0, 165, 255)  # Amber
            txt_col    = (0, 220, 255)
            if getattr(decision, "decision", "") == "TURN":
                cmd_display = f"AVOID -> {cmd}"
            else:
                cmd_display = f"HAZARD: {cmd}"
        elif cmd == "CAUTION":
            border_col = (0, 165, 255)  # Amber
            txt_col    = (0, 200, 255)
            cmd_display = "CAUTION"
        elif cmd == "STRAIGHT":
            border_col = (50, 220, 50)  # Green
            txt_col    = (70, 255, 70)
            cmd_display = "GO STRAIGHT"
        elif cmd in ("SLIGHT_LEFT", "LEFT"):
            border_col = (255, 180, 30)  # Cyan
            txt_col    = (255, 210, 50)
            cmd_display = "SLIGHT LEFT" if cmd == "SLIGHT_LEFT" else "TURN LEFT"
        elif cmd in ("SLIGHT_RIGHT", "RIGHT"):
            border_col = (255, 180, 30)  # Cyan
            txt_col    = (255, 210, 50)
            cmd_display = "SLIGHT RIGHT" if cmd == "SLIGHT_RIGHT" else "TURN RIGHT"
        else:
            border_col = (180, 180, 180)
            txt_col    = (220, 220, 220)
            cmd_display = cmd

        overlay = panel.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 15, 25), -1)
        cv2.addWeighted(overlay, 0.85, panel, 0.15, 0, panel)

        cv2.rectangle(panel, (x1, y1), (x2, y2), border_col, 2)
        cv2.rectangle(panel, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), (0, 0, 0), 1)

        # Line 1: Header + FPS
        cv2.putText(panel, "NAVIGATION DECISION", (x1 + 8, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (160, 160, 190), 1, cv2.LINE_AA)
        fps_text = f"{fps:.0f} FPS"
        (fw, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        cv2.putText(panel, fps_text, (x2 - fw - 8, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (120, 220, 140), 1, cv2.LINE_AA)

        # Line 2: Large Bold Command Display
        cv2.putText(panel, cmd_display, (x1 + 8, y1 + 42),
                    cv2.FONT_HERSHEY_DUPLEX, 0.62, txt_col, 2, cv2.LINE_AA)

        # Line 3: Clearance and Score metrics
        clr_pct = int(getattr(decision, "clearance", 0.0) * 100)
        score_val = getattr(decision, "score", 0.0)
        metrics_text = f"Clearance: {clr_pct}% | Score: {score_val:.2f}"
        cv2.putText(panel, metrics_text, (x1 + 8, y1 + 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (190, 190, 210), 1, cv2.LINE_AA)

        # Line 4: Optional Wall alert
        if is_wall_coll:
            if getattr(decision, "decision", "") == "TURN":
                alert_txt = f"STEERING AROUND HAZARD -> {cmd}"
                cv2.putText(panel, alert_txt, (x1 + 8, y1 + 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 240, 255), 1, cv2.LINE_AA)
            else:
                alert_txt = "HAZARD: WALL COLLISION"
                cv2.putText(panel, alert_txt, (x1 + 8, y1 + 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (50, 50, 255), 1, cv2.LINE_AA)
        elif lat_warn:
            alert_txt = f"WALL PROXIMITY: {lat_warn}"
            cv2.putText(panel, alert_txt, (x1 + 8, y1 + 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 165, 255), 1, cv2.LINE_AA)

    def _draw_cross_camera_links(
        self,
        top_composite: np.ndarray,
        cam_w: int,
        sep_w: int,
        tracks0: List,
        tracks1: List,
        associations: List,
        det0,
        det1,
    ) -> None:
        """Draws association lines connecting corresponding objects across CAM0 and CAM1."""
        if not associations:
            return

        for m in associations:
            o0, o1, conf = m
            if conf < 0.50:
                continue

            # Find matching bboxes
            b0_center = None
            b1_center = None

            if det0 and hasattr(det0, "objects"):
                for obj in det0.objects:
                    if getattr(obj, "track_id", None) == o0.track_id:
                        box0 = getattr(obj, "bbox", getattr(obj, "box", None))
                        if box0 is not None and len(box0) >= 4:
                            b0_center = (
                                int(((box0[0] + box0[2]) / 2.0) * (cam_w / 640.0)),
                                int(((box0[1] + box0[3]) / 2.0) * (380.0 / 480.0)),
                            )
                        break

            if det1 and hasattr(det1, "objects"):
                for obj in det1.objects:
                    if getattr(obj, "track_id", None) == o1.track_id:
                        box1 = getattr(obj, "bbox", getattr(obj, "box", None))
                        if box1 is not None and len(box1) >= 4:
                            b1_center = (
                                cam_w + sep_w + int(((box1[0] + box1[2]) / 2.0) * (cam_w / 640.0)),
                                int(((box1[1] + box1[3]) / 2.0) * (380.0 / 480.0)),
                            )
                        break

            if b0_center and b1_center:
                cv2.line(top_composite, b0_center, b1_center, (0, 255, 255), 2, cv2.LINE_AA)
                mx = (b0_center[0] + b1_center[0]) // 2
                my = (b0_center[1] + b1_center[1]) // 2
                tag = f"MATCH A01: {conf*100:.0f}%"
                cv2.rectangle(top_composite, (mx - 48, my - 12), (mx + 48, my + 10), (0, 0, 0), -1)
                cv2.rectangle(top_composite, (mx - 48, my - 12), (mx + 48, my + 10), (0, 255, 255), 1)
                cv2.putText(top_composite, tag, (mx - 44, my + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1, cv2.LINE_AA)

    def _panel_dual_bev(
        self,
        entity_states: dict,
        candidates: List,
        decision,
        target_w: int,
        target_h: int,
        spatial_map: Optional[Any] = None,
        overlap_state: str = "NO_TARGET",
    ) -> np.ndarray:
        p = np.full((target_h, target_w, 3), 15, dtype=np.uint8)

        # Title bar
        cv2.rectangle(p, (0, 0), (target_w, 28), (25, 25, 30), -1)
        cv2.putText(p, "SAFETY / TRAVERSABILITY MAP (2D BEV)", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 230), 1, cv2.LINE_AA)
        cv2.line(p, (0, 28), (target_w, 28), (60, 60, 70), 1)

        # Compact Legend in Top Right
        leg_x = target_w - 200
        leg_y = 6
        cv2.rectangle(p, (leg_x, leg_y), (target_w - 8, leg_y + 16), (15, 15, 20), -1)
        cv2.rectangle(p, (leg_x, leg_y), (target_w - 8, leg_y + 16), (50, 50, 60), 1)
        # Safe (Green)
        cv2.rectangle(p, (leg_x + 6, leg_y + 3), (leg_x + 13, leg_y + 13), (30, 200, 60), -1)
        cv2.putText(p, "SAFE", (leg_x + 16, leg_y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 220, 180), 1)
        # Uncertain (Amber)
        cv2.rectangle(p, (leg_x + 50, leg_y + 3), (leg_x + 57, leg_y + 13), (0, 165, 255), -1)
        cv2.putText(p, "UNCERTAIN", (leg_x + 60, leg_y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (220, 200, 160), 1)
        # Hazard (Red)
        cv2.rectangle(p, (leg_x + 128, leg_y + 3), (leg_x + 135, leg_y + 13), (35, 35, 230), -1)
        cv2.putText(p, "HAZARD", (leg_x + 138, leg_y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (230, 160, 160), 1)

        ox = target_w // 2
        oy = target_h - 25
        scale = 55.0  # pixels per meter

        # 1. Draw 2D Occupancy Grid cells from SpatialMap
        if spatial_map is not None:
            rows = spatial_map.rows
            cols = spatial_map.cols
            grid_layer = p.copy()

            for r in range(rows):
                y_m = ((rows - 1 - r) + 0.5) * (5.0 / float(rows))
                cy_px = int(oy - y_m * scale)
                hh = max(2, int(0.5 * (5.0 / float(rows)) * scale))

                for c in range(cols):
                    x_m = (c - (cols - 1) / 2.0) * (3.2 / float(cols))
                    cx_px = int(ox + x_m * scale)
                    hw = max(2, int(0.5 * (3.2 / float(cols)) * scale))

                    cell = spatial_map.get_cell(r, c)
                    if cell is None:
                        continue
                    fp = cell.free_prob
                    occ = cell.occupancy
                    unc = cell.uncertainty

                    if occ > 0.35:
                        c_col = (30, 30, int(min(255, occ * 200 + 55)))  # Red obstacle
                    elif fp > 0.45:
                        c_col = (20, int(min(255, fp * 190 + 50)), 35)   # Green free space
                    elif unc > 0.40:
                        c_col = (10, int(unc * 80), int(unc * 140))       # Amber uncertain
                    else:
                        c_col = (25, 27, 35)                              # Unknown / dark slate

                    x1, y1 = cx_px - hw, cy_px - hh
                    x2, y2 = cx_px + hw, cy_px + hh
                    cv2.rectangle(grid_layer, (x1, y1), (x2, y2), c_col, -1)
                    cv2.rectangle(grid_layer, (x1, y1), (x2, y2), (35, 35, 45), 1)

            cv2.addWeighted(grid_layer, 0.45, p, 0.55, 0, p)

        # 2. Concentric distance arcs (1m to 5m)
        for dist_m in range(1, 6):
            r_px = int(dist_m * scale)
            cv2.ellipse(p, (ox, oy), (r_px, r_px), 0, 180, 360, (50, 50, 65), 1)
            cv2.putText(p, f"{dist_m}m", (ox + 4, oy - r_px + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (90, 90, 110), 1)

        # 3. FOV Cones: Max distance 5.2m
        max_r = int(5.2 * scale)

        # CAM0: [-50.0 deg, +15.0 deg] (Yellow/Cyan / Left Primary yaw = -17.5 deg)
        ang_c0_l = math.radians(-50.0)
        ang_c0_r = math.radians(+15.0)
        pt_c0_l = (int(ox + max_r * math.sin(ang_c0_l)), int(oy - max_r * math.cos(ang_c0_l)))
        pt_c0_r = (int(ox + max_r * math.sin(ang_c0_r)), int(oy - max_r * math.cos(ang_c0_r)))
        cv2.line(p, (ox, oy), pt_c0_l, (220, 200, 0), 1, cv2.LINE_AA)
        cv2.line(p, (ox, oy), pt_c0_r, (220, 200, 0), 1, cv2.LINE_AA)
        cv2.putText(p, "CAM0 [-50°..+15°]", (pt_c0_l[0] - 25, pt_c0_l[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 200, 0), 1)

        # CAM1: [-15.0 deg, +50.0 deg] (Magenta / Right Primary yaw = +17.5 deg)
        ang_c1_l = math.radians(-15.0)
        ang_c1_r = math.radians(+50.0)
        pt_c1_l = (int(ox + max_r * math.sin(ang_c1_l)), int(oy - max_r * math.cos(ang_c1_l)))
        pt_c1_r = (int(ox + max_r * math.sin(ang_c1_r)), int(oy - max_r * math.cos(ang_c1_r)))
        cv2.line(p, (ox, oy), pt_c1_l, (200, 80, 200), 1, cv2.LINE_AA)
        cv2.line(p, (ox, oy), pt_c1_r, (200, 80, 200), 1, cv2.LINE_AA)
        cv2.putText(p, "CAM1 [-15°..+50°]", (pt_c1_r[0] - 20, pt_c1_r[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 80, 200), 1)

        # Dynamic Overlap Wedge: [-15.0 deg, +15.0 deg] centered at 0.0 deg
        ov_poly = np.array([
            (ox, oy),
            pt_c1_l,
            (int(ox + max_r * math.sin(0.0)), int(oy - max_r * math.cos(0.0))),
            pt_c0_r,
        ], dtype=np.int32)
        ov_overlay = p.copy()
        if overlap_state == "STABLE":
            ov_col = (0, 200, 220)
            ov_alpha = 0.22
        elif overlap_state == "AMBIGUOUS":
            ov_col = (0, 140, 240)
            ov_alpha = 0.22
        elif overlap_state == "INCONSISTENT":
            ov_col = (0, 60, 240)
            ov_alpha = 0.25
        else:
            ov_col = (60, 100, 140)
            ov_alpha = 0.12

        cv2.fillConvexPoly(ov_overlay, ov_poly, ov_col)
        cv2.addWeighted(ov_overlay, ov_alpha, p, 1.0 - ov_alpha, 0, p)

        # Optical center forward axis (0 deg)
        cv2.line(p, (ox, oy), (int(ox), int(oy - max_r)), (0, 220, 255), 1, cv2.LINE_AA)
        ov_banner = f"OVERLAP [-15°..+15°]: {overlap_state}"
        cv2.putText(p, ov_banner, (ox - 90, oy - max_r - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 220, 255), 1)

        # 4. Draw Candidate Path Trajectories
        cmd_name = decision.command if decision else "STOP"
        sel_dir = getattr(decision, "selected_path_direction", cmd_name)
        rows = spatial_map.rows if spatial_map else 12
        cols = spatial_map.cols if spatial_map else 20

        if candidates:
            # Pass 1: Draw unselected paths (secondary muted slate)
            for cand in candidates:
                if cand.is_stop or not cand.points:
                    continue
                if cand.direction == sel_dir:
                    continue
                pts_screen = [(ox, oy)]
                for r, c in cand.points:
                    y_m = ((rows - 1 - r) + 0.5) * (5.0 / float(rows))
                    x_m = (c - (cols - 1) / 2.0) * (3.2 / float(cols))
                    pts_screen.append((int(ox + x_m * scale), int(oy - y_m * scale)))

                if len(pts_screen) > 1:
                    cv2.polylines(p, [np.array(pts_screen, dtype=np.int32)], False, (75, 80, 95), 1, cv2.LINE_AA)
                    end_pt = pts_screen[-1]
                    c3d = getattr(cand, "corridor_3d_clearance_m", 0.0)
                    tag = f"{cand.direction[:2]} ({c3d:.1f}m)" if c3d > 0 else cand.direction[:2]
                    cv2.putText(p, tag, (end_pt[0] - 14, end_pt[1] - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.28, (100, 105, 120), 1, cv2.LINE_AA)

            # Pass 2: Draw selected path prominently (VISUALLY DOMINANT)
            for cand in candidates:
                if cand.direction != sel_dir or cand.is_stop or not cand.points:
                    continue
                pts_screen = [(ox, oy)]
                for r, c in cand.points:
                    y_m = ((rows - 1 - r) + 0.5) * (5.0 / float(rows))
                    x_m = (c - (cols - 1) / 2.0) * (3.2 / float(cols))
                    pts_screen.append((int(ox + x_m * scale), int(oy - y_m * scale)))

                if len(pts_screen) > 1:
                    if decision and decision.command == "STOP":
                        path_col = (0, 0, 240)
                    elif decision and decision.decision == "TURN":
                        path_col = (0, 240, 255)
                    elif decision and decision.command == "CAUTION":
                        path_col = (0, 180, 255)
                    else:
                        path_col = (50, 255, 120)

                    cv2.polylines(p, [np.array(pts_screen, dtype=np.int32)], False, path_col, 4, cv2.LINE_AA)
                    for pt in pts_screen[1:]:
                        cv2.circle(p, pt, 3, (255, 255, 255), -1)
                    end_pt = pts_screen[-1]
                    clr_val = getattr(cand, "clearance", 0.0)
                    c3d = getattr(cand, "corridor_3d_clearance_m", 0.0)
                    dist_lbl = f"{c3d:.1f}m" if c3d > 0 else f"{clr_val*100:.0f}%"
                    tag = f">> SELECTED: {cand.direction} ({dist_lbl} CLEAR) <<"
                    (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
                    cv2.putText(p, tag, (max(10, end_pt[0] - tw // 2), end_pt[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, path_col, 1, cv2.LINE_AA)

        # 5. Draw Wearer Reference Position
        cv2.circle(p, (ox, oy), 7, (0, 255, 255), -1)
        cv2.circle(p, (ox, oy), 11, (180, 180, 200), 1)
        cv2.putText(p, "YOU / WEARER", (ox - 35, oy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 255), 1)

        # 6. Draw Relevant Hazards / Entities on BEV
        crit_ids = list(getattr(decision, "critical_entities", [])) if decision else []
        for ent in entity_states.values():
            w_pos = None
            for obs in ent.observations.values():
                if obs and obs.in_fov and obs.world_pos:
                    w_pos = obs.world_pos
                    break

            if w_pos is not None:
                gx, gy = w_pos
                ex = int(ox + gx * scale)
                ey = int(oy - gy * scale)

                is_real_overlap = (
                    "CAM0" in ent.observations and "CAM1" in ent.observations
                    and getattr(ent.observations["CAM0"], "in_fov", False)
                    and getattr(ent.observations["CAM1"], "in_fov", False)
                )
                is_crit = (ent.global_entity_id in crit_ids)
                st = getattr(ent, "responsibility_state", "PRIMARY")

                # Color coding based on hazard level
                if is_crit:
                    ecol = (0, 0, 240)
                    lbl = f"#{ent.global_entity_id} [HAZARD]"
                elif is_real_overlap:
                    cv2.line(p, (ox - 15, oy), (ex, ey), (220, 200, 0), 1, cv2.LINE_AA)
                    cv2.line(p, (ox + 15, oy), (ex, ey), (200, 80, 200), 1, cv2.LINE_AA)
                    ecol = (0, 235, 255)
                    lbl = f"#{ent.global_entity_id} [FUSED]"
                elif st in ("PRE_ARM", "TRANSFER"):
                    ecol = (255, 50, 255) if st == "TRANSFER" else (0, 215, 255)
                    lbl = f"#{ent.global_entity_id} [{st}]"
                else:
                    ecol = (120, 130, 140)
                    lbl = f"#{ent.global_entity_id}"

                cv2.circle(p, (ex, ey), 6, ecol, -1)
                cv2.circle(p, (ex, ey), 8, (255, 255, 255), 1)
                cv2.putText(p, lbl, (ex + 10, ey + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, ecol, 1, cv2.LINE_AA)

        return p

    def _panel_dual_telemetry(
        self,
        entity_states: dict,
        corridor_support_records: dict,
        decision,
        candidates: Optional[List] = None,
        wall_proximity: Optional[dict] = None,
        geometry_3d_result: Optional[Any] = None,
        fps: float = 0.0,
        frame_id: int = 0,
        latency_ms: float = 0.0,
        target_w: int = 780,
        target_h: int = 360,
        overlap_state: str = "NO_TARGET",
        assoc_conf: Optional[float] = None,
        frame_state: Optional[Any] = None,
    ) -> np.ndarray:
        p = np.full((target_h, target_w, 3), 16, dtype=np.uint8)

        # ── Global Title Bar ──────────────────────────────────────────
        cv2.rectangle(p, (0, 0), (target_w, 24), (24, 25, 32), -1)
        cv2.putText(p, "STAGE B: MULTI-CAMERA GUIDANCE & TELEMETRY DASHBOARD", (10, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 225, 240), 1, cv2.LINE_AA)
        cv2.line(p, (0, 24), (target_w, 24), (55, 60, 72), 1)

        # Helper to draw a sleek bordered sub-panel
        def _draw_subpanel(x1: int, y1: int, x2: int, y2: int, title: str) -> None:
            cv2.rectangle(p, (x1, y1), (x2, y2), (22, 24, 30), -1)
            cv2.rectangle(p, (x1, y1), (x2, y2), (48, 52, 64), 1)
            cv2.rectangle(p, (x1, y1), (x2, y1 + 17), (30, 33, 42), -1)
            cv2.line(p, (x1, y1 + 17), (x2, y1 + 17), (55, 60, 72), 1)
            cv2.putText(p, title, (x1 + 7, y1 + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 220, 255), 1, cv2.LINE_AA)

        # ── Parse States & Goals ──────────────────────────────────────
        cmd = getattr(decision, "command", "STOP") if decision else "STOP"
        is_final_stop = (cmd == "STOP") or bool(getattr(decision, "is_stop", False))
        final_decision = "STOP" if is_final_stop else cmd
        sel_dir = final_decision
        cmd_col = self._CMD_COLORS.get(final_decision, (0, 255, 255))

        score_val = getattr(decision, "score", 0.0)
        clr_val = getattr(decision, "clearance", 0.0)
        unc_val = getattr(decision, "uncertainty", 0.0)
        ttc_val = getattr(decision, "time_to_possible_conflict", None)
        has_dyn_conf = bool(getattr(decision, "dynamic_conflict", False))
        reason_txt = getattr(decision, "reason", "")

        gn = getattr(frame_state, "goal_navigation", None) if frame_state else None
        has_goal = gn is not None and getattr(gn, "goal_type", "none") not in ("none", "", None)
        g_type = getattr(gn, "goal_type", "NONE").upper() if has_goal else "NONE (BASELINE)"
        g_stat = getattr(gn, "goal_status", "NO_GOAL").upper() if has_goal else "NO_GOAL"
        is_goal_reached = (g_stat == "REACHED") or bool(getattr(gn, "is_completed", False)) if has_goal else False
        g_target = (getattr(gn, "target_category", None) or getattr(gn, "target_direction", None) or "N/A") if has_goal else "N/A"
        g_bearing = getattr(gn, "target_bearing_deg", None) if has_goal else None
        target_display = f"{g_target} ({g_bearing:+.1f} deg)" if g_bearing is not None else str(g_target)

        base_dir = getattr(gn, "baseline_selected_candidate", getattr(decision, "recommended_direction", cmd)) if gn else getattr(decision, "recommended_direction", cmd)
        base_cand = next((c for c in candidates if c.direction == base_dir), None) if candidates else None
        base_score = getattr(base_cand, "score", score_val) if base_cand else score_val
        base_clr = getattr(base_cand, "clearance", clr_val) if base_cand else clr_val

        goal_cand_dir = getattr(gn, "selected_candidate", "N/A") if has_goal else "N/A"
        goal_prog = getattr(gn, "goal_progress_score", None) if has_goal else None
        goal_tot = getattr(gn, "total_score", None) if has_goal else None

        replan_occurred = (getattr(gn, "replanned", False) or (getattr(gn, "replanning", {}).get("occurred", False) if isinstance(getattr(gn, "replanning", {}), dict) else False)) if has_goal else False
        replan_cnt = getattr(gn, "replan_count", 0) if has_goal else 0
        replan_rsn = getattr(gn, "replan_reason", "NO_REPLAN") if has_goal else "NONE"
        prox_ev = getattr(gn, "proximity_evidence", None) if has_goal else None
        conf_count = getattr(gn, "arrival_confirmation_count", 0) if has_goal else 0

        # ── PANEL 1: MODE AND GOAL ────────────────────────────────────
        _draw_subpanel(6, 27, 254, 126, "PANEL 1 - MODE & GOAL")
        cv2.putText(p, "Mode: B2_PREDICTIVE (DUAL)", (12, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 205, 215), 1, cv2.LINE_AA)
        cv2.putText(p, f"Goal Type: {g_type}", (12, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180, 220, 240), 1, cv2.LINE_AA)
        cv2.putText(p, f"Target: {target_display}", (12, 89), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (230, 230, 230), 1, cv2.LINE_AA)

        if is_goal_reached:
            state_str = "REACHED (SUCCESS)"
            state_col = (50, 255, 100)
            if prox_ev == "metric_ground_distance":
                status_str = "Metric Proximity Confirmed"
            elif g_type == "DIRECTIONAL":
                status_str = "Observed Turn Confirmed"
            else:
                status_str = "Visual Proximity Confirmed"
            status_col = (80, 240, 140)
        elif g_stat in ("RESOLVED", "APPROACHING"):
            state_str = g_stat
            state_col = (100, 240, 160)
            if g_stat == "APPROACHING" and conf_count > 0:
                status_str = f"Approaching: {conf_count} frames confirmed"
                status_col = (100, 220, 255)
            elif replan_cnt > 0:
                status_str = f"Replan: #{replan_cnt} ({replan_rsn})"
                status_col = (255, 180, 60) if replan_occurred else (150, 155, 165)
            else:
                status_str = "Replan: STABLE (0 events)"
                status_col = (150, 155, 165)
        elif g_stat == "UNRESOLVED":
            state_str = "UNRESOLVED"
            state_col = (80, 200, 255)
            status_str = "Searching Scene Memory..."
            status_col = (140, 170, 190)
        elif g_stat == "NO_GOAL":
            state_str = "NO_GOAL (BASELINE)"
            state_col = (180, 180, 180)
            status_str = "Replan: N/A (Baseline Mode)"
            status_col = (150, 155, 165)
        else:
            state_str = g_stat
            state_col = (180, 180, 180)
            status_str = f"Replan: #{replan_cnt} ({replan_rsn})" if replan_cnt > 0 else "Replan: STABLE"
            status_col = (150, 155, 165)

        cv2.putText(p, f"Goal State: {state_str}", (12, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.32, state_col, 1, cv2.LINE_AA)
        cv2.putText(p, status_str[:38], (12, 121), cv2.FONT_HERSHEY_SIMPLEX, 0.30, status_col, 1, cv2.LINE_AA)

        # ── PANEL 2: DECISION COMPARISON ──────────────────────────────
        _draw_subpanel(6, 130, 254, 248, "PANEL 2 - DECISION COMPARISON")
        # Final Decision Pill
        cv2.rectangle(p, (12, 149), (145, 175), cmd_col, -1)
        cv2.rectangle(p, (12, 149), (145, 175), (255, 255, 255), 1)
        cv2.putText(p, f"CMD: {final_decision}", (18, 168), cv2.FONT_HERSHEY_DUPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)

        # Gate approval status indicator
        if is_goal_reached:
            appr_txt = "GOAL REACHED"
            appr_col = (50, 255, 100)
        elif is_final_stop:
            appr_txt = "HALTED (SAFETY)"
            appr_col = (50, 50, 240)
        else:
            appr_txt = "APPROVED (SAFE)"
            appr_col = (50, 220, 50)
        cv2.putText(p, appr_txt, (150, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.30, appr_col, 1, cv2.LINE_AA)

        cv2.putText(p, f"Base Dec: {base_dir} (sc={base_score:.2f}, clr={base_clr*100:.0f}%)", (12, 192),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.31, (210, 210, 210), 1, cv2.LINE_AA)
        if has_goal:
            prog_txt = f"prog={goal_prog:.2f}" if goal_prog is not None else "prog=N/A"
            tot_txt = f"J={goal_tot:.2f}" if goal_tot is not None else "J=N/A"
            goal_line = f"Goal Cand: {goal_cand_dir} ({tot_txt}, {prog_txt})"
        else:
            goal_line = "Goal Cand: N/A (Baseline Mode)"
        cv2.putText(p, goal_line, (12, 208), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (200, 220, 240) if has_goal else (140, 140, 150), 1, cv2.LINE_AA)

        if is_goal_reached:
            verdict_txt = "Verdict: Goal reached; safe holding stop"
            verdict_col = (50, 255, 100)
        elif is_final_stop:
            verdict_txt = f"Verdict: STOP enforced (Cand {goal_cand_dir} unapproved)"
            verdict_col = (80, 80, 240)
        else:
            verdict_txt = f"Verdict: {final_decision} authorized by safety gate"
            verdict_col = (80, 230, 80)
        cv2.putText(p, verdict_txt, (12, 224), cv2.FONT_HERSHEY_SIMPLEX, 0.29, verdict_col, 1, cv2.LINE_AA)

        c3d_sel = 0.0
        if candidates:
            for c in candidates:
                if c.direction == sel_dir:
                    c3d_sel = getattr(c, "corridor_3d_clearance_m", 0.0)
                    break
        cv2.putText(p, f"Active Path 3D Clearance: {c3d_sel:.1f}m (est)", (12, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.29, (160, 165, 175), 1, cv2.LINE_AA)

        # ── PANEL 6: SYSTEM TELEMETRY ─────────────────────────────────
        _draw_subpanel(6, 252, 254, 354, "PANEL 6 - SYSTEM TELEMETRY")
        cv2.putText(p, f"FPS: {fps:.1f} | Latency: {latency_ms:.0f}ms", (12, 270),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.31, (210, 210, 210), 1, cv2.LINE_AA)
        cv2.putText(p, f"Frame ID: #{frame_id:04d} | Loop: DUAL-CAM", (12, 285),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.31, (180, 190, 200), 1, cv2.LINE_AA)
        cv2.putText(p, "Pipeline: STAGE_B DUAL-PRIMARY", (12, 300),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.31, (170, 175, 185), 1, cv2.LINE_AA)
        cv2.putText(p, "Compute: PyTorch/CPU | YOLO-OIV7 FP32", (12, 315),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.29, (140, 145, 155), 1, cv2.LINE_AA)
        diag_state = "NOMINAL" if not has_dyn_conf and not is_final_stop else ("HAZARD" if is_final_stop else "CONFLICT")
        diag_col = (50, 220, 50) if diag_state == "NOMINAL" else ((50, 50, 240) if diag_state == "HAZARD" else (0, 165, 255))
        cv2.putText(p, f"Diagnostic State: {diag_state}", (12, 330),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, diag_col, 1, cv2.LINE_AA)

        # ── PANEL 3: SAFETY GATE ──────────────────────────────────────
        _draw_subpanel(260, 27, 512, 150, "PANEL 3 - SAFETY GATE")
        saf_state = "HAZARD_STOP" if is_final_stop else ("CAUTION" if (cmd == "CAUTION" or (wall_proximity and wall_proximity.get("lateral_warning"))) else "SAFE")
        saf_col = (50, 50, 240) if saf_state == "HAZARD_STOP" else ((0, 165, 255) if saf_state == "CAUTION" else (50, 220, 50))
        cv2.putText(p, f"GATE STATUS: {saf_state}", (266, 52), cv2.FONT_HERSHEY_DUPLEX, 0.36, saf_col, 1, cv2.LINE_AA)

        # Wall Proximity
        front_coll = bool(wall_proximity and wall_proximity.get("is_frontal_collision", False))
        lat_w = wall_proximity.get("lateral_warning") if wall_proximity else None
        f3d = wall_proximity.get("frontal_clearance_3d_m") if wall_proximity else None
        f3d_str = f" ({f3d:.1f}m)" if f3d is not None else ""
        if front_coll:
            wall_str = f"Wall: HAZARD COLLISION{f3d_str}"
            wall_col = (50, 50, 240)
        elif lat_w:
            wall_str = f"Wall: CLOSE {lat_w}{f3d_str}"
            wall_col = (0, 165, 255)
        else:
            wall_str = f"Wall: CLEAR{f3d_str}"
            wall_col = (80, 220, 80)
        cv2.putText(p, wall_str, (266, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.31, wall_col, 1, cv2.LINE_AA)

        dyn_txt = "Dyn Conflict: NONE" if not has_dyn_conf else f"Dyn Conflict: ACTIVE (TTC={ttc_val:.1f}s)" if ttc_val is not None else "Dyn Conflict: ACTIVE HAZARD"
        dyn_col = (200, 200, 200) if not has_dyn_conf else (50, 50, 240)
        cv2.putText(p, dyn_txt, (266, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.31, dyn_col, 1, cv2.LINE_AA)

        gate_appr = "UNAPPROVED (HAZARD)" if is_final_stop else "APPROVED FOR NAVIGATION"
        gate_col = (50, 50, 240) if is_final_stop else (50, 220, 50)
        cv2.putText(p, f"Admissibility: {gate_appr}", (266, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.30, gate_col, 1, cv2.LINE_AA)

        short_rsn = reason_txt[:34] if reason_txt else "All safety constraints satisfied"
        cv2.putText(p, f"Reason: {short_rsn}", (266, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (160, 165, 175), 1, cv2.LINE_AA)
        crit_count = len(getattr(decision, "critical_entities", [])) if decision else 0
        cv2.putText(p, f"Critical Entities: {crit_count} | Tau_Safe=0.35, Tau_Cam=0.40", (266, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.27, (130, 135, 145), 1, cv2.LINE_AA)

        # ── PANEL 5: CAMERA SUPPORT AND SCENE MEMORY ──────────────────
        _draw_subpanel(518, 27, 774, 150, "PANEL 5 - CAMERA SUPPORT & SCENE MEMORY")
        resp_cam = getattr(decision, "responsible_camera", "CAM0") if decision else "CAM0"
        handover_st = "PRIMARY"
        for ent in entity_states.values():
            st = getattr(ent, "responsibility_state", "PRIMARY")
            if st in ("PRE_ARM", "TRANSFER", "SECONDARY"):
                handover_st = st
                break

        ov_col = (50, 220, 50) if overlap_state == "STABLE" else ((0, 165, 255) if overlap_state == "AMBIGUOUS" else ((50, 50, 240) if overlap_state == "INCONSISTENT" else (120, 130, 140)))
        cv2.putText(p, f"Overlap: {overlap_state}", (524, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.31, ov_col, 1, cv2.LINE_AA)
        cv2.putText(p, f"Resp: {resp_cam} | Handover: {handover_st}", (635, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (200, 205, 215), 1, cv2.LINE_AA)

        # Compute camera supports from corridor_support_records or entity rhos
        rec_sel = corridor_support_records.get(sel_dir) if corridor_support_records else None
        sup0 = 1.0
        sup1 = 1.0
        if rec_sel and hasattr(rec_sel, "entity_camera_rhos") and rec_sel.entity_camera_rhos:
            r0_list = [rhos.get("CAM0", 1.0) for rhos in rec_sel.entity_camera_rhos.values()]
            r1_list = [rhos.get("CAM1", 1.0) for rhos in rec_sel.entity_camera_rhos.values()]
            sup0 = min(r0_list) if r0_list else 1.0
            sup1 = min(r1_list) if r1_list else 1.0
        else:
            active_r0 = [ent.observations["CAM0"].rho_fov for ent in entity_states.values() if "CAM0" in ent.observations and ent.observations["CAM0"].in_fov]
            active_r1 = [ent.observations["CAM1"].rho_fov for ent in entity_states.values() if "CAM1" in ent.observations and ent.observations["CAM1"].in_fov]
            sup0 = min(active_r0) if active_r0 else 1.0
            sup1 = min(active_r1) if active_r1 else 1.0

        cv2.putText(p, f"CAM0 Support: {sup0:.2f} (rho_FOV)", (524, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (220, 200, 0), 1)
        cv2.rectangle(p, (670, 64), (670 + int(sup0 * 85), 72), (220, 200, 0), -1)
        cv2.rectangle(p, (670, 64), (755, 72), (55, 55, 65), 1)

        cv2.putText(p, f"CAM1 Support: {sup1:.2f} (rho_FOV)", (524, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (200, 80, 200), 1)
        cv2.rectangle(p, (670, 82), (670 + int(sup1 * 85), 90), (200, 80, 200), -1)
        cv2.rectangle(p, (670, 82), (755, 90), (55, 55, 65), 1)

        sm = getattr(frame_state, "scene_memory", None) if frame_state else None
        tot_ent = getattr(sm, "total_entity_count", len(entity_states)) if sm else len(entity_states)
        act_ent = getattr(sm, "active_entity_count", len(entity_states)) if sm else len(entity_states)
        occ_ent = getattr(sm, "occluded_entity_count", 0) if sm else 0
        stl_ent = getattr(sm, "stale_entity_count", 0) if sm else 0
        cv2.putText(p, f"Scene Memory: {tot_ent} total entities", (524, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (180, 220, 100), 1, cv2.LINE_AA)
        cv2.putText(p, f"Breakdown: {act_ent} act | {occ_ent} occ | {stl_ent} stl", (524, 126), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (160, 165, 175), 1, cv2.LINE_AA)
        if assoc_conf is not None and assoc_conf > 0:
            cv2.putText(p, f"Assoc Affinity: {assoc_conf*100:.0f}%", (524, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 220, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(p, "Cross-Cam Association: STABLE", (524, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (130, 135, 145), 1, cv2.LINE_AA)

        # ── PANEL 4: CORRIDOR COMPARISON ──────────────────────────────
        _draw_subpanel(260, 154, 774, 354, "PANEL 4 - CORRIDOR COMPARISON (SAFETY & ADMISSIBILITY)")
        # Table Header
        hdr_txt = f"{'DIR':12s} {'SCORE':5s} {'3D(m)':5s} {'CLEAR(rel)':10s} {'SUP_B(rho)':10s} {'ADMISSIBLE':10s} {'SELECTION STATUS'}"
        cv2.putText(p, hdr_txt, (266, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.31, (160, 165, 185), 1, cv2.LINE_AA)
        cv2.line(p, (266, 187), (768, 187), (45, 48, 58), 1)

        cand_dict = {c.direction: c for c in candidates} if candidates else {}
        y_row = 205

        for c_name in ["STRAIGHT", "SLIGHT_LEFT", "SLIGHT_RIGHT", "LEFT", "RIGHT", "STOP"]:
            cand = cand_dict.get(c_name)
            rec = corridor_support_records.get(c_name)
            is_sel = (c_name == sel_dir)

            score_val = cand.score if cand else (0.10 if c_name == "STOP" else 0.0)
            clr_val = cand.clearance if cand else 0.0
            c3d_val = getattr(cand, "corridor_3d_clearance_m", 0.0) if cand else 0.0
            sup_val = getattr(rec, "multi_cam_support", getattr(rec, "perceptual_support", 1.0)) if rec else 1.0
            adm = getattr(rec, "is_admissible", True) if rec else True

            adm_str = "PASS" if adm else "FAIL"

            if is_goal_reached:
                if c_name == "STOP":
                    status = "FINAL (REACHED)"
                    row_col = (50, 255, 100)
                    prefix = "> "
                else:
                    status = "INACTIVE (REACHED)"
                    row_col = (115, 120, 140)
                    prefix = "  "
            elif is_final_stop:
                if c_name == "STOP":
                    status = "FINAL (STOP)"
                    row_col = (50, 50, 240)
                    prefix = "> "
                elif not adm:
                    status = "REJECTED (LOW RHO)"
                    row_col = (50, 50, 220)
                    prefix = "  "
                elif clr_val < 0.20 or (cand and cand.risk > 0.35):
                    status = "BLOCKED (OBS)"
                    row_col = (70, 70, 220)
                    prefix = "  "
                else:
                    status = "UNAPPROVED CANDIDATE"
                    row_col = (115, 120, 140)
                    prefix = "  "
            else:
                if is_sel:
                    status = "BEST (SELECTED)"
                    row_col = (0, 255, 255)
                    prefix = "> "
                elif c_name == "STOP":
                    status = "SAFE FALLBACK"
                    row_col = (130, 130, 150)
                    prefix = "  "
                elif not adm:
                    status = "REJECTED (LOW RHO)"
                    row_col = (50, 50, 220)
                    prefix = "  "
                elif clr_val < 0.20 or (cand and cand.risk > 0.35):
                    status = "BLOCKED (OBS)"
                    row_col = (70, 70, 220)
                    prefix = "  "
                else:
                    status = "AVAILABLE"
                    row_col = (50, 220, 50)
                    prefix = "  "

            row_str = f"{prefix}{c_name:10s}  {score_val:5.2f} {c3d_val:4.1f}m    {clr_val:5.2f}       {sup_val:5.2f}       {adm_str:8s}  {status}"
            cv2.putText(p, row_str, (266, y_row), cv2.FONT_HERSHEY_SIMPLEX, 0.31, row_col, 1, cv2.LINE_AA)
            y_row += 24

        return p

    def _draw_structured_overlay(self, composite: np.ndarray, frame_state: Any) -> None:
        """
        Draw an optional, compact diagnostic HUD overlay for the structured FrameState.
        Only drawn when visualization.show_structured_overlay is explicitly enabled.
        """
        try:
            H, W = composite.shape[:2]
            box_w, box_h = 240, 144
            x1, y1 = W - box_w - 10, 10
            x2, y2 = W - 10, 10 + box_h

            overlay = composite.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 25), -1)
            cv2.addWeighted(overlay, 0.75, composite, 0.25, 0, composite)
            cv2.rectangle(composite, (x1, y1), (x2, y2), (70, 70, 80), 1)

            stage = getattr(frame_state, "pipeline_stage", "STAGE_A")
            cv2.putText(composite, f"STATE HUD [{stage}]", (x1 + 8, y1 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 220, 255), 1, cv2.LINE_AA)

            objs = getattr(frame_state, "objects", [])
            sectors = {"LEFT": 0, "CENTER": 0, "RIGHT": 0}
            for o in objs:
                sec = getattr(o, "horizontal_sector", "CENTER")
                sectors[sec] = sectors.get(sec, 0) + 1
            obj_str = f"Objs: {len(objs)} (L:{sectors['LEFT']} C:{sectors['CENTER']} R:{sectors['RIGHT']})"
            cv2.putText(composite, obj_str, (x1 + 8, y1 + 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1, cv2.LINE_AA)

            fs = getattr(frame_state, "free_space", None)
            trav = getattr(fs, "traversability", "CLEAR") if fs else "CLEAR"
            saf = getattr(frame_state, "safety", None)
            risk = getattr(saf, "risk_level", "LOW") if saf else "LOW"
            cv2.putText(composite, f"Trav: {trav} | Risk: {risk}", (x1 + 8, y1 + 56),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)

            paths = getattr(frame_state, "paths", None)
            sel_dir = getattr(paths, "selected_direction", "NONE") if paths else "NONE"
            ps = getattr(frame_state, "perceptual_support", None)
            sup = getattr(ps, "camera_support", 1.0) if ps else 1.0
            cv2.putText(composite, f"Path: {sel_dir} | S_cam: {sup:.2f}", (x1 + 8, y1 + 74),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 180), 1, cv2.LINE_AA)

            dec = getattr(frame_state, "decision", None)
            cmd = getattr(dec, "command", "GO") if dec else "GO"
            resp_cam = getattr(ps, "responsible_camera", "PRIMARY") if ps else "PRIMARY"
            cv2.putText(composite, f"Resp: {resp_cam} | Cmd: {cmd}", (x1 + 8, y1 + 94),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 200, 50), 1, cv2.LINE_AA)

            sm = getattr(frame_state, "scene_memory", None)
            if sm is not None:
                tot = getattr(sm, "total_entity_count", sm.get("entity_count", 0) if isinstance(sm, dict) else 0)
                act = getattr(sm, "active_entity_count", sm.get("active_count", 0) if isinstance(sm, dict) else 0)
                cv2.putText(composite, f"Mem: {tot} ent ({act} active)", (x1 + 8, y1 + 112),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 240, 100), 1, cv2.LINE_AA)

            gn = getattr(frame_state, "goal_navigation", None)
            if gn is not None and getattr(gn, "goal_type", "none") != "none":
                g_target = getattr(gn, "target_category", None) or getattr(gn, "target_direction", None) or getattr(gn, "goal_type", "NONE")
                g_stat = getattr(gn, "goal_status", "ACTIVE")
                g_sel = getattr(gn, "selected_candidate", "NONE")
                g_col = (50, 255, 100) if g_stat == "REACHED" else (100, 220, 255)
                cv2.putText(composite, f"Goal: {g_target} ({g_stat}) -> {g_sel}", (x1 + 8, y1 + 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.34, g_col, 1, cv2.LINE_AA)
        except Exception:
            pass




