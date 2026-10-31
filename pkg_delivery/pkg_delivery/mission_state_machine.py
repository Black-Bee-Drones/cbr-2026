"""Package pickup and delivery mission."""

from yasmin import StateMachine
from yasmin_ros.basic_outcomes import ABORT, CANCEL, RETRY, SUCCEED, TIMEOUT

from pkg_delivery import Config
from pkg_delivery.states import (
    Align,
    DetectDeliveryBase,
    DetectPackage,
    GoToDelivery,
    GoToPackage,
    GoToRoof,
    Initialize,
    MapBases,
    MapPackages,
    NormalRTL,
    PrecisionCatch,
    PrecisionDrop,
    PrecisionRTL,
    Takeoff,
)
from pkg_delivery.states.delivery.precision_drop import (
    NEXT_PACKAGE,
    NORMAL_RTL,
    PRECISION_RTL,
)


class PkgDeliveryMission(StateMachine):
    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL])

        self.add_state(
            "INIT",
            Initialize(Config()),
            {
                SUCCEED: "TAKEOFF",
                ABORT: ABORT,
            },
        )

        self.add_state(
            "TAKEOFF",
            Takeoff(),
            {
                SUCCEED: "GOTO_ROOF",
                CANCEL: CANCEL,
            },
        )

        self.add_state(
            "GOTO_ROOF",
            GoToRoof(),
            {
                SUCCEED: "MAP_BASES",
                ABORT: "NORMAL_RTL",
            },
        )

        self.add_state(
            "MAP_BASES",
            MapBases(),
            {
                SUCCEED: "GOTO_PACKAGE",
                CANCEL: "NORMAL_RTL",
                TIMEOUT: "NORMAL_RTL",
            },
        )

        #        self.add_state(
        #            "MAP_PACKAGES",
        #            MapPackages(),
        #            {
        #                SUCCEED: "GOTO_PACKAGE",
        #                ABORT: "NORMAL_RTL",
        #                TIMEOUT: "NORMAL_RTL",
        #            },
        #        )

        self.add_state(
            "GOTO_PACKAGE",
            GoToPackage(),
            {
                SUCCEED: "DETECT_PACKAGE",
                ABORT: "NORMAL_RTL",
            },
        )

        super().__init__(outcomes=[ABORT, CANCEL, SUCCEED])
        self.add_state(
            "DETECT_PACKAGE",
            DetectPackage(),
            {SUCCEED: "ALIGN", ABORT: "ALIGN", CANCEL: "NORMAL_RTL"},
        )

        self.add_state(
            "ALIGN",
            Align(),
            {
                RETRY: "DETECT_PACKAGE",
                SUCCEED: "PRECISION_CATCH",
                NORMAL_RTL: "NORMAL_RTL",
                PRECISION_RTL: "PRECISION_RTL",
                CANCEL: "NORMAL_RTL",
                TIMEOUT: "DETECT_PACKAGE",
            },
        )

        self.add_state(
            "PRECISION_CATCH",
            PrecisionCatch(),
            {
                RETRY: "DETECT_PACKAGE",
                SUCCEED: "GOTO_DELIVERY",
                ABORT: "NORMAL_RTL",
            },
        )

        self.add_state(
            "GOTO_DELIVERY",
            GoToDelivery(),
            {
                SUCCEED: "DETECT_DELIVERY_BASE",
                ABORT: "NORMAL_RTL",
            },
        )

        self.add_state(
            "DETECT_DELIVERY_BASE",
            DetectDeliveryBase(),
            {
                RETRY: "DETECT_DELIVERY_BASE",
                SUCCEED: "PRECISION_DROP",
                ABORT: "NORMAL_RTL",
                TIMEOUT: "NORMAL_RTL",
            },
        )

        self.add_state(
            "PRECISION_DROP",
            PrecisionDrop(),
            {
                RETRY: "DETECT_DELIVERY_BASE",
                NEXT_PACKAGE: "GOTO_PACKAGE",
                SUCCEED: "NORMAL_RTL",
                ABORT: "NORMAL_RTL",
            },
        )

        #        self.add_state(
        #            "PRECISION_RTL",
        #            PrecisionRTL(),
        #            {
        #                SUCCEED: SUCCEED,
        #                ABORT: CANCEL,
        #                TIMEOUT: CANCEL
        #            }
        #        )

        self.add_state(
            "NORMAL_RTL",
            NormalRTL(),
            {
                SUCCEED: SUCCEED,
                CANCEL: CANCEL,
            },
        )

        self.set_start_state("INIT")
