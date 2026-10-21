from ultralytics import YOLO
class HumanDetector:

    def __init__(self):
        self.model = YOLO("yolo26n.pt")

    def detect(self, frame):

        results = self.model(
            frame,
            classes=[0],
            verbose=False
        )

        return results

