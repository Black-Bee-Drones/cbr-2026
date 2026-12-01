"""Stepper-driven gripper helpers shared by INITIALIZE, PICKUP and DELIVER."""

from __future__ import annotations

from traceback import format_exc

from nectar.actuators import StepperConfig, StepperMotor
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN

from pkg_delivery.config import Config


def make_stepper(cfg: Config) -> StepperMotor:
    """Create the gripper stepper and establish its zero reference.

    With `stepper_home_pin` set, the limit switch defines zero (`home()`).
    Without it, the power-on position is zero: the gripper must be powered up
    at `stepper_close` (0 degrees) for the open/close angles to be right.
    """
    motor = StepperMotor(
        StepperConfig(
            pins=cfg.stepper_pins,
            steps_per_revolution=cfg.stepper_steps_per_revolution,
            home_pin=cfg.stepper_home_pin,
        )
    )
    if cfg.stepper_home_pin is not None:
        YASMIN_LOG_INFO("[GRIPPER] Homing stepper on the limit switch")
        motor.home()
    else:
        YASMIN_LOG_WARN(
            "[GRIPPER] No stepper_home_pin: power-on position taken as 0 degrees"
        )
    return motor


def move_gripper(stepper: StepperMotor, target_deg: float, rpm: float, tag: str) -> bool:
    """Move the gripper to `target_deg` (from zero). True on success.

    StepperMotor reports failures by raising, never through its return value
    (the number of half-steps, which is 0 when already at the target).
    """
    try:
        if stepper.is_homed:
            stepper.rotate_to_degrees(target_deg, rpm)
        else:
            stepper.rotate_by_degrees(target_deg - stepper.position_degrees, rpm)
        return True
    except Exception:
        YASMIN_LOG_ERROR(f"{tag} Gripper move to {target_deg:g} deg failed:\n{format_exc()}")
        return False
