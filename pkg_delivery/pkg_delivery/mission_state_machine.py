from yasmin import StateMachine
import rclpy

from states import *
from pkg_delivery import Config

class PkgDeliveryMission(StateMachine):
    def __init__(self) -> None:

        self.add_state(
            "INIT",
            Initialize(Config()),
            {}
        )

        self.add_state(
            "TAKEOFF",
            Takeoff(),
            {}
        )

        self.add_state(
            "GOTO_ROOF",
            GoToRoof(),
            {}
        )

        self.add_state(
            "MAP_PACKAGES",
            MapPackages(),
            {}
        )

        self.add_state(
            "GOTO_PACKAGE",
            GoToPackage(),
            {}
        )

        self.add_state(
            "DETECT_PACKAGE",
            DetectPackage(),
            {}
        )

        self.add_state(
            "PRECISION_CATCH",
            PrecisionCatch(),
            {}
        )

        self.add_state(
            "GOTO_DELIVERY",
            GoToDelivery(),
            {}
        )

        self.add_state(
            "DETECT_DELIVERY_BASE",
            DetectDeliveryBase(),
            {}
        )

        self.add_state(
            "PRECISION_DROP",
            PrecisionDrop(),
            {}
        )

        self.add_state(
            "PRECISION_RTL",
            PrecisionRTL(),
            {}
        )

        self.add_state(
            "NORMAL_RTL",
            NormalRTL(),
            {}
        )

        self.set_start_state("INIT")

