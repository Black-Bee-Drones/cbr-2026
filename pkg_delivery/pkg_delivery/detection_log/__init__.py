"""Per-flight photo/controller log (--log_detections 1), adapted from mapping_v2."""

from pkg_delivery.detection_log.detection_logger import DetectionLogger
from pkg_delivery.detection_log.frame_saver import FrameSaver

__all__ = ["DetectionLogger", "FrameSaver"]
