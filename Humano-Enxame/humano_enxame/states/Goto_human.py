import numpy as np
import yasmin

from ..constants import (
    CONTROLER_D_DISTANCE,
    CONTROLER_D_XY,
    CONTROLER_D_Z,
    CONTROLER_I_DISTANCE,
    CONTROLER_I_XY,
    CONTROLER_I_Z,
    CONTROLER_INTEGRAL_LIMITS_DISTANCE,
    CONTROLER_INTEGRAL_LIMITS_XY,
    CONTROLER_INTEGRAL_LIMITS_Z,
    CONTROLER_OUTPUT_LIMITS_DISTANCE,
    CONTROLER_OUTPUT_LIMITS_XY,
    CONTROLER_OUTPUT_LIMITS_Z,
    CONTROLER_P_DISTANCE,
    CONTROLER_P_XY,
    CONTROLER_P_Z,
    DEPTH_ROI_SIZE,
    HUMAN_CENTER_TOLERANCE_NORMALIZED,
    HUMAN_DISTANCE_TOLERANCE_M,
    HUMAN_TARGET_DISTANCE_M,
    TRESHOLD_DISTANCE
)
from ..detector import HumanDetector
from nectar.control import MavrosDrone, MoveReference, PIDController
from yasmin import Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, SUCCEED


class Goto_human(State):
    """Approach a detected person using aligned RealSense depth."""

    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])
        self.human_detector = HumanDetector()

        self.pid_x = PIDController(
            kp=-CONTROLER_P_DISTANCE,
            ki=-CONTROLER_I_DISTANCE,
            kd=-CONTROLER_D_DISTANCE,
            setpoint=HUMAN_TARGET_DISTANCE_M,
            output_limits=CONTROLER_OUTPUT_LIMITS_DISTANCE,
            integral_limits=CONTROLER_INTEGRAL_LIMITS_DISTANCE,
        )
        self.pid_y = PIDController(
            kp=CONTROLER_P_XY,
            ki=CONTROLER_I_XY,
            kd=CONTROLER_D_XY,
            output_limits=CONTROLER_OUTPUT_LIMITS_XY,
            integral_limits=CONTROLER_INTEGRAL_LIMITS_XY,
        )
        self.pid_z = PIDController(
            kp=CONTROLER_P_Z,
            ki=CONTROLER_I_Z,
            kd=CONTROLER_D_Z,
            output_limits=CONTROLER_OUTPUT_LIMITS_Z,
            integral_limits=CONTROLER_INTEGRAL_LIMITS_Z,
        )

    def average_depth_at_center(
        self,
        depth_frame,
        center_x: float,
        center_y: float,
        color_shape,
    ):
        """Return the mean valid depth, in meters, from a 20x20 center ROI."""
        if depth_frame is None or color_shape is None:
            return None

        depth = np.asarray(depth_frame, dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        if depth.ndim != 2:
            return None

        depth_height, depth_width = depth.shape
        color_height, color_width = color_shape[:2]
        if min(depth_height, depth_width, color_height, color_width) <= 0:
            return None

        # Map the color-image center to depth coordinates in case the streams
        # use different resolutions. The configured depth stream is aligned.
        depth_center_x = int(round(center_x * depth_width / color_width))
        depth_center_y = int(round(center_y * depth_height / color_height))
        roi_width = min(DEPTH_ROI_SIZE, depth_width)
        roi_height = min(DEPTH_ROI_SIZE, depth_height)
        x0 = max(0, min(depth_center_x - roi_width // 2, depth_width - roi_width))
        y0 = max(0, min(depth_center_y - roi_height // 2, depth_height - roi_height))
        roi = depth[y0:y0 + roi_height, x0:x0 + roi_width]

        valid_depths = roi[np.isfinite(roi) & (roi > 0.0)]
        if valid_depths.size == 0:
            return None
        return float(np.mean(valid_depths))

    @staticmethod
    def _best_person_center(results):
        """Return the center of the highest-confidence person box, if any."""
        best_center = None
        best_confidence = -1.0
        for result in results or []:
            for box in getattr(result, "boxes", []) or []:
                confidence_value = getattr(box, "conf", None)
                confidence = float(confidence_value[0]) if confidence_value is not None else 0.0
                if confidence > best_confidence:
                    center_x, center_y, _, _ = box.xywh[0].tolist()
                    best_center = (float(center_x), float(center_y))
                    best_confidence = confidence
        return best_center

    def _reset_controllers(self):
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()

    def execute(self, blackboard: Blackboard):
        if "drone" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Drone not available...")
            return ABORT
        if "camera" not in blackboard:
            yasmin.YASMIN_LOG_ERROR("Camera not available")
            return ABORT

        drone: MavrosDrone = blackboard["drone"]
        camera = blackboard["camera"]
        self._reset_controllers()

        try:
            while True:
                frame = camera.take_photo()
                if frame is None:
                    drone.move_velocity(0.0, 0.0, 0.0, duration=0.2)
                    continue

                results = self.human_detector.detect(frame)
                center = self._best_person_center(results)
                if center is None:
                    yasmin.YASMIN_LOG_INFO("Human not detected; holding position")
                    blackboard["human_distance_m"] = None
                    self._reset_controllers()
                    drone.move_velocity(0.0, 0.0, 0.0, duration=0.2)
                    continue

                depth_frame = camera.camera.get_depth_frame()
                outcome = self.movement_decision(
                    drone=drone,
                    blackboard=blackboard,
                    center=center,
                    color_shape=frame.shape,
                    depth_frame=depth_frame,
                )
                if outcome == SUCCEED:
                    return SUCCEED

        except Exception as e:
            yasmin.YASMIN_LOG_ERROR(f"Failed while approaching human: {e}")
            return ABORT

    def movement_decision(
        self,
        drone: MavrosDrone,
        blackboard: Blackboard,
        center,
        color_shape,
        depth_frame,
    ):
        center_x, center_y = center
        distance_m = self.average_depth_at_center(
            depth_frame=depth_frame,
            center_x=center_x,
            center_y=center_y,
            color_shape=color_shape,
        )
        if distance_m is None:
            blackboard["human_distance_m"] = None
            yasmin.YASMIN_LOG_INFO(
                "No valid depth in the 20x20 human-center region; holding"
            )
            drone.move_velocity(0.0, 0.0, 0.0, duration=0.2)
            return None

        # Keep the latest measured human distance available to other states.
        blackboard["human_distance_m"] = distance_m
        image_height, image_width = color_shape[:2]
        error_x_normalized = (center_x - image_width / 2.0) / (image_width / 2.0)
        error_y_normalized = (center_y - image_height / 2.0) / (image_height / 2.0)
        centered = (
            abs(error_x_normalized) <= HUMAN_CENTER_TOLERANCE_NORMALIZED
            and abs(error_y_normalized) <= HUMAN_CENTER_TOLERANCE_NORMALIZED
        )
        if (
            distance_m <= HUMAN_TARGET_DISTANCE_M + HUMAN_DISTANCE_TOLERANCE_M
            and centered
        ):
            yasmin.YASMIN_LOG_INFO(f"Human centered and reached at {distance_m:.2f} m")
            drone.move_velocity(0.0, 0.0, 0.0, duration=0.2)
            return SUCCEED

        # PIDController.update(measurement) computes setpoint - measurement.
        # Thus positive image errors command right/down (negative body y/z).
        output_x = self.pid_x.update(distance_m) if distance_m > TRESHOLD_DISTANCE else 0
        output_y = self.pid_y.update(error_x_normalized)
        output_z = self.pid_z.update(error_y_normalized)

        yasmin.YASMIN_LOG_INFO(
            f"Human distance={distance_m:.2f} m, "
            f"center_error=({error_x_normalized:.2f}, {error_y_normalized:.2f}), "
            f"velocity=({output_x:.2f}, {output_y:.2f}, {output_z:.2f}) m/s"
        )
        drone.move_velocity(
            vx=output_x,
            vy=output_y,
            vz=output_z,
            vyaw=0.0,
            reference=MoveReference.BODY,
        )
        drone.delay(0.2)
        return None
