#!/usr/bin/env python3
"""Gesture recognition without a drone: prints what GESTURE_CONTROL would do.

    ros2 run interaction gesture_test                          # C920
    ros2 run interaction gesture_test --camera webcam:0 --show
    ros2 run interaction gesture_test --camera webcam:0 --classifier mobilenet
    ros2 run interaction gesture_test --save                   # raw/ + annotated/ in logs/

Uses the same recognizer, debouncer and velocity mapping as the mission, so
the printed command and body velocity are exactly what would be sent.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time

import cv2
import nectar
import rclpy
from rclpy.utilities import remove_ros_args

from interaction.config import CONFIG_PROFILES, realsense_overrides
from interaction.utils.camera import make_camera
from interaction.utils.flight_log import FlightLog
from interaction.utils.gestures import (
    GESTURE_LABELS,
    SINGLE_ACTIONS,
    GestureDebouncer,
    Speeds,
    camera_to_body,
    gesture_velocity,
)
from interaction.utils.overlay import annotate
from interaction.utils.recognizer import GestureRecognizer


def main() -> None:
    parser = argparse.ArgumentParser(prog="gesture_test")
    parser.add_argument("--config", default="default", choices=sorted(CONFIG_PROFILES))
    parser.add_argument("--camera", dest="image_source")
    parser.add_argument(
        "--realsense", action="store_true", help="forward D435i (camera_facing=front)"
    )
    parser.add_argument(
        "--camera-facing", dest="camera_facing", choices=["front", "back", "left", "right"]
    )
    parser.add_argument("--classifier", choices=["vit", "mobilenet"])
    parser.add_argument(
        "--backend", dest="inference_backend", choices=["auto", "tensorrt", "onnxruntime"]
    )
    parser.add_argument("--show", action="store_true", help="OpenCV window (q quits)")
    parser.add_argument(
        "--save", dest="save_images", action="store_true", default=None,
        help="save every photo (raw/ and annotated/ under logs/), as sm_interaction --save",
    )
    args = vars(parser.parse_args(remove_ros_args(sys.argv)[1:]))
    show = args.pop("show")
    profile = CONFIG_PROFILES[args.pop("config")]
    overrides = realsense_overrides(profile()) if args.pop("realsense") else {}
    overrides.update({k: v for k, v in args.items() if v is not None})
    cfg = dataclasses.replace(profile(), **overrides)

    rclpy.init()
    handler = make_camera(cfg)
    recognizer = GestureRecognizer(cfg)
    speeds = Speeds(
        cfg.velocity_vertical, cfg.velocity_sideways, cfg.velocity_in_out, cfg.velocity_yaw
    )
    debouncer = GestureDebouncer(cfg.continuous_hold, cfg.single_hold)
    last = None
    flight = None
    try:
        handler.open()
        recognizer.start()
        if cfg.save_images:
            flight = FlightLog(cfg.logs_dir, jpeg_quality=cfg.debug_jpeg_quality)
        print(f"camera={cfg.image_source} facing={cfg.camera_facing}; Ctrl+C to quit")
        while rclpy.ok():
            frame = handler.take_photo(timeout_sec=1.0)
            if frame is None:
                continue
            reading = recognizer.process(frame)
            if flight is not None:
                flight.record(frame, reading)
            active = debouncer.update(reading.gesture, time.time())
            if active is not None and active != last:
                vx, vy, vz, vyaw = gesture_velocity(active, speeds)
                bx, by = camera_to_body(vx, vy, cfg.camera_facing)
                kind = "unico" if active in SINGLE_ACTIONS else "continuo"
                print(
                    f"COMANDO: {GESTURE_LABELS[active]:<18} ({kind}) "
                    f"body fwd {bx:+.2f} left {by:+.2f} up {vz:+.2f} yaw {vyaw:+.2f} | "
                    f"{reading.describe()}",
                    flush=True,
                )
            if active is not None:
                last = active

            if show:
                image = annotate(
                    reading,
                    [
                        f"gesto: {GESTURE_LABELS[reading.gesture]}",
                        f"comando: {GESTURE_LABELS[last] if last is not None else '--'}",
                        reading.describe(),
                    ],
                    debouncer.progress(time.time()),
                )
                cv2.imshow("gesture_test", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if flight is not None:
            flight.close()  # waits for every queued photo
        recognizer.close()
        handler.close()
        if show:
            cv2.destroyAllWindows()
        nectar.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
