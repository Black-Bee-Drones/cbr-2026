import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32
import threading
import types

class VoltageMonitor():
    def __init__(self) -> None:
        self._current_voltage:float = 0.0

        self.node:Node = rclpy.create_node("voltage_monitor_sub")

        self.sub = self.node.create_subscription(
            Float32,
            '/telemetry/voltage',
            self.voltage_callback,
            10
        )

        self.thread = threading.Thread(
            target=rclpy.spin,
            args=(self.node,),
            daemon=True
        )
        self.thread.start()
        print("[INFO] Battery subscriber node running in the background.")


    def voltage_callback(self, msg) -> None:
        self._current_voltage = msg.data

    print("[INFO] Battery subscriber node running in the background.")

    @property
    def current_voltage(self) -> float:
        return self._current_voltage

