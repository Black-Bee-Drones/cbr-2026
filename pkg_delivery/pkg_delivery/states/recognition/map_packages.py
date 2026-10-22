"""Detecta, confirma e salva as posições 3D dos pacotes."""

from math import hypot
from time import monotonic
from traceback import format_exc

from yasmin import Blackboard, State, YASMIN_LOG_ERROR, YASMIN_LOG_INFO

from yasmin_ros.basic_outcomes import CANCEL, SUCCEED, TIMEOUT

from .mapping_utils import MapTracker, detect_takeoff_objects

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
    """Salva mapped_packages em metros (x, y, z), relativos ao takeoff."""

    def __init__(self) -> None:
        super().__init__(outcomes=[SUCCEED, CANCEL, TIMEOUT])

    def execute(self, blackboard: Blackboard) -> str:
        """Confirma o mapa e seleciona o pacote mais próximo do takeoff."""
        try:
            camera = blackboard.get('camera')
            drone = blackboard.get('drone')
            config = blackboard.get('config')
            pkg_detector = blackboard.get('pkg_detector')
            takeoff_pose = blackboard.get('takeoff_pose')
            if takeoff_pose is None:
                raise ValueError('Takeoff origin was not recorded.')

            # 1. Cada foto retorna detecções e suas posições no takeoff.
            def detect_packages(frame):
                return detect_takeoff_objects(
                    frame, pkg_detector, drone, takeoff_pose, config,
                    class_name=config.package_class_name,
                    confidence=config.pkg_yolo_conf, require_angle=True,
                )

            camera.image_processing_callback = detect_packages
            camera.open()

            # 2. Exige que os mesmos alvos apareçam em várias fotos.
            tracker = MapTracker(
                config, required_count=config.arena_base_count,
                min_confirmations=config.map_packages_min_dets_to_confirm,
            )
            deadline = monotonic() + config.map_packages_detection_timeout
            while monotonic() < deadline:
                objects = camera.take_photo()
                if not isinstance(objects, list) or not objects:
                    continue

                # Posições (x, y, z), da maior para a menor confiança.
                candidates = [position for _, position in objects]
                tracker.update(candidates)
                if tracker.confirmed:
                    break

            if not tracker.confirmed:
                return TIMEOUT

            # 3. Publica somente o mapa confirmado.
            mapped_packages = tracker.positions
            blackboard.set('mapped_packages', mapped_packages)
            # A distância ao takeoff considera os três eixos: X, Y e Z.
            target_index = min(
                range(len(mapped_packages)),
                key=lambda index: hypot(*mapped_packages[index]),
            )
            blackboard.set('target_package', target_index)
            YASMIN_LOG_INFO(
                f'{len(mapped_packages)} packages mapped in the '
                'takeoff frame.'
            )
            return SUCCEED
        except Exception:
            YASMIN_LOG_ERROR(format_exc())
            return CANCEL
