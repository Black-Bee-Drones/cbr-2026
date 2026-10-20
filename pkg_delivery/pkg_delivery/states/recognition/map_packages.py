from math import radians, tan
from time import time
from traceback import format_exc
from typing import Any, Union

from nectar.ai import DetectionResult, Detector
from nectar.vision.camera.handler import ImageHandler
from yasmin import YASMIN_LOG_ERROR, State, Blackboard
from yasmin_ros.basic_outcomes import SUCCEED, CANCEL, TIMEOUT

from pkg_delivery.config import Config

# TODO: [BUG] drone_center_y dobra o centro da imagem no calculo
# TODO: alterar a divisão de detected para len(package_detections) na hora de calcular a posição média do pacote
# TODO: descontar altura da salinha no calculo de posição
# TODO: no calculo usar a POSE real referenciada pelo TAKEOFF (vslam), ajustando também o yaw
# TODO: verificar sinais dos eixos (x_world = roof_x + (center_y_img - cy) * m e y_world = roof_y - ...)
# TODO: considerar usar mediana em vez de média pra salvar os pacotes
# TODO: Redefinir o callback da câmera em finally
# TODO: len(bases) = 3 fixo é hardcode, mover para config e usar argsparse pela showdebolice
# TODO: ver se da pra remover o Union[detectionresult, any]
# TODO: Rever outcomes
# TODO: target_package isolado não escala para 3 pacotes. O índice mais próximo de (0, 0) serve para o primeiro, mas depois você precisa de uma fila ordenada e de um registro de quais bases já foram usadas, para não voltar a uma base já ocupada (que não pontua).
# TODO: info logs

class MapPackages(State):
    """
    Yasmin state for detecting, averaging, and mapping 2D world coordinates of delivery package bases.

    Blackboard Pull
    ---------------
       Active vehicle control interface.
    camera : ImageHandler
        Camera handler for frame capture and callback management.
    config : Config
        Global mission configuration instance containing FOV, dimensions, offsets,
        roof coordinates, and detection thresholds.
    base_detector : Detector
        YOLO detector model instance for package base identification.

    Blackboard Push
    ---------------
    mapped_packages : list of list of float
        List of transformed 2D metric world coordinates `[[x, y], ...]` for each mapped package base.
    target_package : int
        Index of the mapped package nearest to the takeoff origin `(0, 0)`.
    """

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL, TIMEOUT])

    def execute(self, blackboard: Blackboard) -> str:
        """
        Execute the package detection, filtering, and coordinate projection pipeline.

        Detailed Logic
        --------------
        1. Retrieve `camera`, `config`, and `base_detector` instances from 
           the blackboard.
        2. Initialize tracking variables: start timestamp (`start_time`), timeout flag, 
           detection counter (`detected`), and frame results buffer (`detections_result`).
        3. Assign an image processing callback to `camera` that invokes 
           `base_detector.detect()` using `config.base_yolo_conf`.
        4. Enter the frame acquisition loop:
           a. Capture a processed frame detection object via `camera.take_photo()`.
           b. Verify if exactly 3 package bases were detected (`len(detection) == 3`).
           c. If valid, increment `detected` and append detections sorted horizontally 
              along the X-axis (`detection.center[0]`).
           d. Break the loop when `detected >= config.map_packages_min_dets_to_confirm`.
           e. Check if elapsed time (`time() - start_time`) reaches or exceeds 
              `config.map_packages_detection_timeout`. Set `timeout = True` if exceeded.
        5. If the loop terminates due to timeout (`timeout == True`), return `TIMEOUT`.
        6. Compute the metric scale per pixel along the horizontal (`meters_per_pixel_x`) 
           and vertical (`meters_per_pixel_y`) camera axes using a pinhole camera model:
           `meters_per_pixel = (2 * height * tan(FOV / 2)) / resolution`.
        7. Calculate the adjusted camera center Y-coordinate (`drone_center_y`) including 
           the physical offset (`config.image_offset_y`).
        8. Transpose and group detections per package across all valid frames (`zip(*detections_result)`):
           a. Calculate average pixel centroids `(center_x, center_y)` across all confirmed frames.
           b. Project pixel offsets into metric world coordinates relative to the drone's roof position 
              `(config.roof_x, config.roof_y)` using camera rotation/axis alignment:
              - `x_world = config.roof_x + (drone_center_y - center_y) * meters_per_pixel_y`
              - `y_world = config.roof_y - (center_x - config.image_center_x) * meters_per_pixel_x`
           c. Append the projected 2D coordinate `[x_world, y_world]` to `mapped_packages`.
        9. Push `mapped_packages` and the index of the package nearest to takeoff
           to the blackboard, then return `SUCCEED`.
        10. If an unhandled exception occurs, log the full traceback and return `CANCEL`.

        Outcomes
        --------
        SUCCEED : str
            Returned when package bases are successfully detected across required frames, 
            averaged, projected to metric world coordinates, and saved to the blackboard.
        TIMEOUT : str
            Returned when the processing loop exceeds `map_packages_detection_timeout` 
            before confirming the required number of valid 3-package detections.
        CANCEL : str
            Returned when an unhandled exception is caught during execution.

        Parameters
        ----------
        blackboard : Blackboard
            Shared state machine data storage.

        Returns
        -------
        str
            State transition outcome (`SUCCEED`, `CANCEL`, or `TIMEOUT`).
        """
        try:
            camera: ImageHandler = blackboard.get("camera")
            config: Config = blackboard.get("config")
            base_detector: Detector = blackboard.get("base_detector")

            start_time = time()
            timeout = False
            detected = 0
            detections_result = []

            camera.image_processing_callback = lambda frame: base_detector.detect(frame, config.base_yolo_conf)

            while True:
                # wait_for_new grants no duplicated frames
                # take_photo has its own timeout routine
                detection: Union[DetectionResult, Any] = camera.take_photo(wait_for_new=True)
                if len(detection) == 3:
                    detected += 1
                    detections_result.append(sorted(detection.detections, key=lambda detection: detection.center[0]))

                if detected >= config.map_packages_min_dets_to_confirm:
                    break

                if time() - start_time >= config.map_packages_detection_timeout:
                    return TIMEOUT

            meters_per_pixel_x = (
                2 * config.takeoff_height * tan(radians(config.camera_fov_h / 2))
                / config.camera_width
            )

            meters_per_pixel_y = (
                2 * config.takeoff_height * tan(radians(config.camera_fov_v / 2))
                / config.camera_height
            )

            drone_center_y = config.camera_height_center + config.camera_height_center

            mapped_packages = []
            for package_detections in zip(*detections_result):
                center_x = sum(det.center[0] for det in package_detections) / detected
                center_y = sum(det.center[1] for det in package_detections) / detected
                mapped_packages.append([
                    config.roof_x + (drone_center_y - center_y) * meters_per_pixel_y,
                    config.roof_y - (center_x - config.camera_width_center) * meters_per_pixel_x,
                ])

            blackboard.set("mapped_packages", mapped_packages)
            target_package = min(
                range(len(mapped_packages)),
                key=lambda index: mapped_packages[index][0] ** 2 + mapped_packages[index][1] ** 2,
            )
            blackboard.set("target_package", target_package)

            return SUCCEED

        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return CANCEL

