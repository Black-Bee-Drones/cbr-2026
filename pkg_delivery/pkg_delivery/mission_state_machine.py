"""Phase 2 package delivery mission.

INIT -> TAKEOFF -> FIND_PACKAGE --PACKAGE_FOUND--> PICKUP_PACKAGE -> DELIVER_PACKAGE
  DELIVER_PACKAGE --NEXT_PACKAGE--> FIND_PACKAGE (resumes the lane where it stopped)
  DELIVER_PACKAGE --SUCCEED (all delivered)--> RTL -> END
  FIND_PACKAGE --LANE_END (lane flown, packages missing)--> RTL
Any ABORT in the air goes to RTL; CANCEL (Ctrl-C, failed takeoff) goes to END.
"""

from yasmin import StateMachine
from yasmin_ros.basic_outcomes import ABORT, CANCEL, SUCCEED

from pkg_delivery.config import Config
from pkg_delivery.states import (
    LANE_END,
    NEXT_PACKAGE,
    PACKAGE_FOUND,
    DeliverPackage,
    End,
    FindPackage,
    Initialize,
    NormalRTL,
    PickupPackage,
    Takeoff,
)
from pkg_delivery.states.core.end import END


class PkgDeliveryMission(StateMachine):
    def __init__(self, config: Config) -> None:
        super().__init__(outcomes=[END, ABORT])

        self.add_state(
            "INIT",
            Initialize(config),
            {SUCCEED: "TAKEOFF", ABORT: "END", CANCEL: "END"},
        )
        self.add_state(
            "TAKEOFF",
            Takeoff(),
            {SUCCEED: "FIND_PACKAGE", ABORT: "RTL", CANCEL: "END"},
        )
        self.add_state(
            "FIND_PACKAGE",
            FindPackage(),
            {
                PACKAGE_FOUND: "PICKUP_PACKAGE",
                LANE_END: "RTL",
                ABORT: "RTL",
                CANCEL: "END",
            },
        )
        self.add_state(
            "PICKUP_PACKAGE",
            PickupPackage(),
            {SUCCEED: "DELIVER_PACKAGE", ABORT: "RTL", CANCEL: "END"},
        )
        self.add_state(
            "DELIVER_PACKAGE",
            DeliverPackage(),
            {
                NEXT_PACKAGE: "FIND_PACKAGE",
                SUCCEED: "RTL",
                ABORT: "RTL",
                CANCEL: "END",
            },
        )
        self.add_state(
            "RTL",
            NormalRTL(),
            {SUCCEED: "END", ABORT: "END", CANCEL: "END"},
        )
        self.add_state("END", End(), {END: END})

        self.set_start_state("INIT")
