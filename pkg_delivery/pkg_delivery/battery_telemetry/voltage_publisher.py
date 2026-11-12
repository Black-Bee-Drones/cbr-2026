import threading
from traceback import format_exc

import rclpy
from pymavlink import mavutil
from rclpy.node import Node
from std_msgs.msg import Float32


class BatteryMonitorNode(Node):
    def __init__(self, connection_string="udp:127.0.0.1:14554"):
        super().__init__("battery_monitor_node")
        self.publisher_ = self.create_publisher(Float32, "/telemetry/voltage", 10)
        self.connection_string = connection_string

        self.mav_thread = threading.Thread(target=self.mavlink_loop, daemon=True)
        self.mav_thread.start()

    def mavlink_loop(self):
        self.get_logger().info(f"Connecting to MAVLink at {self.connection_string}...")

        try:
            master = mavutil.mavlink_connection(self.connection_string)
            master.wait_heartbeat(timeout=10)  # type: ignore
            self.get_logger().info("Heartbeat received. Voltage monitoring is active.")
        except Exception as e:
            self.get_logger().error(f"MAVLink connection failed: {e}\n{format_exc()}")
            return

        while rclpy.ok():  # type: ignore
            msg = master.recv_match(type="SYS_STATUS", blocking=True, timeout=1.0)  # type: ignore
            if msg:
                voltage_v = msg.voltage_battery / 1000.0

                ros_msg = Float32()
                ros_msg.data = voltage_v
                self.publisher_.publish(ros_msg)


def main(args=None):
    rclpy.init(args=args)
    node = BatteryMonitorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
