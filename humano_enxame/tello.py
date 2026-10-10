from djitellopy import Tello
import yasmin
"""
CLASSE DE ABSTRAÇAÕ DO TELLO PARA FACILITAR IMPLEMENTAÇÃO NO SOFTWARE

"""

class DroneTello:

    def __init__(self):
        self.tello = Tello()

    def initialize(self):
        self.tello.connect()

        yasmin.YASMIN_LOG_INFO(f"Bateria: {self.tello.get_battery()}")

        self.tello.streamon()
    def takeoff(self, altura_cm=100):
        self.tello.takeoff()

        altura_atual = self.tello.get_height()
        diferenca = altura_cm - altura_atual

        if diferenca > 20:
            self.tello.move_up(diferenca)

    def land(self):
        self.tello.land()

    def move_forward(self, distance):
        self.tello.move_forward(distance)

    def move_back(self, distance):
        self.tello.move_back(distance)

    def move_left(self, distance):
        self.tello.move_left(distance)

    def move_right(self, distance):
        self.tello.move_right(distance)

    def move_up(self, distance):
        self.tello.move_up(distance)

    def move_down(self, distance):
        self.tello.move_down(distance)

    def rotate_clockwise(self, degrees):
        self.tello.rotate_clockwise(degrees)

    def rotate_counter_clockwise(self, degrees):
        self.tello.rotate_counter_clockwise(degrees)

    def get_frame(self):
        return self.tello.get_frame_read().frame

    def end(self):
        self.tello.streamoff()
        self.tello.end()