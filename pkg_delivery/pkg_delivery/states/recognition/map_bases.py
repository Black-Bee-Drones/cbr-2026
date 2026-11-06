"""Load configured delivery base coordinates into the mission blackboard."""

from traceback import format_exc

from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN, Blackboard, State
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED


class MapBases(State):
    """Store delivery base coordinates (x, y, z) in the takeoff frame."""

    def __init__(self) -> None:
        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])

    def execute(self, blackboard: Blackboard) -> str:
        try:
            config = blackboard.get("config")
            mapped_bases = [
                (config.base_1_x, config.base_1_y, 0.0),
                (config.base_2_x, config.base_2_y, 0.0),
                (config.base_3_x, config.base_3_y, 0.0),
            ]
            blackboard.set("mapped_bases", mapped_bases)
            YASMIN_LOG_INFO(f"Configured delivery bases: {mapped_bases}")
            return SUCCEED

        except KeyboardInterrupt:
            YASMIN_LOG_WARN("KeyboardInterrupt received: task canceled by user")
            return CANCEL

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return ABORT
