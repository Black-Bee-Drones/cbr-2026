import datetime

import yasmin
from yasmin import State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, ABORT
from yasmin_ros.yasmin_node import YasminNode
from ..tello import DroneTello

"""from ..constants import (
    #NOTE colocar aqui qualquer constante que surja
)"""

class Initialize(State):
    def __init__(self):
        super().__init__(outcomes=[SUCCEED, ABORT])

        self.node = YasminNode.get_instance()


    def execute(self, blackboard: Blackboard):
        try:
            yasmin.YASMIN_LOG_INFO("INTIALIZING TELLO")
            tello = DroneTello()
            tello.initialize()
            blackboard["tello"] = tello
            return SUCCEED
        
        except Exception as e:
            yasmin.YASMIN_LOG_INFO(f"FAIL TO INITIALIZE DUE TO {e}")
            return ABORT
