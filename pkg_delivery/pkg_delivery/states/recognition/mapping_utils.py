"""Converte detecções em posições (x, y, z) e confirma o mapa.

Todas as posições estão em metros no referencial do takeoff:
X aponta para a frente, Y para a esquerda e Z para cima.

A projeção considera câmera apontada para baixo e drone nivelado.
Pacotes: usa a altura comum configurada, ou a superfície medida pelo lidar.
Entrega: estima a distância de CADA base pelas dimensões reais e pela caixa
na imagem. O tamanho configurado deve corresponder à área detectada inteira.
"""

from collections.abc import Iterable
from copy import deepcopy
from itertools import product
from math import cos, dist, hypot, isfinite, radians, sin

import numpy as np
from nectar.ai import Detection, DetectionResult, Detector
from nectar.control import AltitudeSource, MoveReference, VehicleDrone
from nectar.control.vehicle.target_computer import TargetComputer
from nectar.control.vehicle.types import LocalPose, LocalTarget
from nectar.utils.position_utils import PositionUtils
from nectar.vision.utils import ImageCalculus
from numpy.typing import NDArray
from yasmin import YASMIN_LOG_ERROR, YASMIN_LOG_INFO, YASMIN_LOG_WARN

from pkg_delivery.config import Config

Point3D = tuple[float, float, float]


def detect_takeoff_objects(
    frame: NDArray[np.uint8],
    detector: Detector,
    drone: VehicleDrone,
    takeoff_pose: LocalPose | LocalTarget | None,
    config: Config,
    *,
    class_name: str,
    confidence: float,
    require_angle: bool = False,
    surface_height_m: float | None = None,
    physical_size_m: tuple[float | None, float | None] | None = None,
) -> tuple[list[tuple[Detection, Point3D]], np.ndarray]:
    """Retorna (detecção, posição XYZ no takeoff), por confiança decrescente.

    surface_height_m: Z já conhecido do alvo, por exemplo durante a entrega.
    physical_size_m: largura e comprimento reais da área detectada. Quando
    informado, a distância é estimada por base; não usa altura comum nem lidar.
    """
    YASMIN_LOG_INFO(
        "[detect_takeoff_objects] Starting 'detect_takeoff_objects' function"
    )
    if class_name not in detector.class_names.values():
        raise ValueError(f"Class missing from model: {class_name}")

    # 1. Captura a telemetria antes da inferência. Não há sincronização por tempo.
    current_pose = deepcopy(drone.local_pose)
    surface_height = surface_height_m
    if surface_height is None:
        surface_height = config.map_package_surface_height_m
    lidar_height = None
    if physical_size_m is None and surface_height is None:
        lidar_height = drone.get_altitude(AltitudeSource.LIDAR)

    result = detector.detect(frame, conf=confidence)

    if not isinstance(result, DetectionResult):
        YASMIN_LOG_ERROR(
            "[detect_takeoff_objects] result is not a DetectionResult instance"
        )
        raise TypeError("Detector must return DetectionResult.")

    annotated_frame = detector.draw_detections(frame, result)

    detections = result.filter_by_class([class_name]).detections
    if require_angle and any(item.angle is None for item in detections):
        YASMIN_LOG_ERROR("[detect_takeoff_objects] No OBB angle")
        raise ValueError("Package detector did not provide an OBB angle.")

    detections.sort(key=lambda item: item.confidence, reverse=True)
    if not detections:
        return [], annotated_frame
    YASMIN_LOG_INFO("[detect_takeoff_objects] Initial telemetry captured")

    # 2. Prepara a geometria da câmera e a distância dos pacotes, se aplicável.
    _validate_poses(current_pose, takeoff_pose)
    drone_height = current_pose.position.z - takeoff_pose.position.z
    if physical_size_m is not None:
        if any(
            size is None or not isfinite(size) or size <= 0 for size in physical_size_m
        ):
            YASMIN_LOG_ERROR(
                "[detect_takeoff_objects] Config lack of delivery_base_width_m and delivery_base_length_m"
            )
            raise ValueError(
                "Set delivery_base_width_m and delivery_base_length_m in Config."
            )
    else:
        if surface_height is None:
            if lidar_height is None or not isfinite(lidar_height) or lidar_height <= 0:
                YASMIN_LOG_ERROR("[detect_takeoff_objects] Lidar error")
                raise ValueError("Lidar height must be finite and positive.")
            surface_height = drone_height - lidar_height
        distance_to_surface = drone_height - surface_height
        if not isfinite(distance_to_surface) or distance_to_surface <= 0:
            YASMIN_LOG_ERROR(
                "[detect_takeoff_objects] drone pose and mapped surface must be overlayed"
            )
            raise ValueError("Drone must be above the mapped surface.")
    YASMIN_LOG_INFO("[detect_takeoff_objects] Camera geometry ready")

    # Usa o tamanho real do frame recebido para converter pixels em metros.
    image_height, image_width = frame.shape[:2]
    center_x = image_width / 2
    center_y = image_height / 2
    focal_x = ImageCalculus.focal_length_px(image_width, radians(config.camera_fov_h))
    focal_y = ImageCalculus.focal_length_px(image_height, radians(config.camera_fov_v))
    takeoff_frame = LocalPose(position=takeoff_pose.position, yaw=takeoff_pose.yaw)

    # 3. Converte pixel → posição relativa ao drone → posição no takeoff.
    objects = []
    for detection in detections:
        pixel_x, pixel_y = detection.center
        if not isfinite(pixel_x) or not isfinite(pixel_y):
            YASMIN_LOG_WARN("[detect_takeoff_object] detection's center must be finite")
            continue

        if physical_size_m is not None:
            distance_to_surface = _distance_from_size(
                detection,
                physical_size_m,
                focal_x,
                focal_y,
                image_width,
                image_height,
            )
            if distance_to_surface is None:
                continue  # Caixa inválida ou cortada não fornece uma escala útil.

        meters_per_pixel_x = distance_to_surface / focal_x
        meters_per_pixel_y = distance_to_surface / focal_y
        # Cima na imagem = frente do drone; esquerda = esquerda do drone.
        forward = (center_y - pixel_y) * meters_per_pixel_y + config.camera_offset_x
        left = (center_x - pixel_x) * meters_per_pixel_x + config.camera_offset_y
        local_target = TargetComputer.compute_local_target(
            current_pos=current_pose.position,
            current_yaw=current_pose.yaw,
            x=forward,
            y=left,
            z=-distance_to_surface,
            yaw=None,
            reference=MoveReference.BODY,
        )
        x, y, z = PositionUtils.get_body_distance(local_target, takeoff_frame)
        objects.append((detection, (float(x), float(y), float(z))))
    YASMIN_LOG_INFO(
        f"[detect_takeoff_objects] End of function, callback result:\n{objects}"
    )
    return objects, annotated_frame


def _distance_from_size(
    detection: "Detection",
    physical_size_m: tuple[float, float],
    focal_x: float,
    focal_y: float,
    image_width: int,
    image_height: int,
    border_margin_px: float = 2.0,
) -> float | None:
    """Estimate depth (Z) from the apparent size of a known-size surface.

    Pinhole model: size_px = focal * size_m / Z. The axis-aligned box is
    treated as the enclosing box of the OBB; without an OBB angle the sides
    are assumed parallel to the image axes. The surface must be fully visible
    and roughly fronto-parallel to the camera.
    """
    width_m, length_m = physical_size_m
    if not all(isfinite(v) and v > 0 for v in (width_m, length_m, focal_x, focal_y)):
        return None

    x1, y1, x2, y2 = (float(v) for v in detection.xyxy)
    if not all(isfinite(v) for v in (x1, y1, x2, y2)):
        return None

    # Reject boxes touching the image border: the object is likely truncated.
    m = border_margin_px
    if not (m <= x1 < x2 <= image_width - m and m <= y1 < y2 <= image_height - m):
        return None

    angle = detection.angle if detection.angle is not None else 0.0
    if not isfinite(angle):
        return None

    c, s = abs(cos(angle)), abs(sin(angle))

    # Projected size (in pixels) at Z = 1 m for each image axis.
    width_at_1m = focal_x * (width_m * c + length_m * s)
    height_at_1m = focal_y * (width_m * s + length_m * c)

    z_from_width = width_at_1m / (x2 - x1)
    z_from_height = height_at_1m / (y2 - y1)

    # Averaging reduces noise from imperfect box predictions.
    return (z_from_width + z_from_height) / 2.0


def _validate_poses(
    current_pose: LocalPose | None,
    takeoff_pose: LocalPose | LocalTarget | None,
) -> None:
    """Exige posição e orientação válidas para transformar as coordenadas."""
    if current_pose is None or takeoff_pose is None:
        raise ValueError("Local pose or takeoff origin is unavailable.")
    for pose in (current_pose, takeoff_pose):
        values = (pose.position.x, pose.position.y, pose.position.z, pose.yaw)
        if not all(isfinite(value) for value in values):
            raise ValueError("Pose contains nonfinite coordinates.")


class MapTracker:
    """Confirma as mesmas bases/pacotes em várias fotos, usando posições 3D.

    A primeira foto escolhe os alvos de maior confiança. As seguintes precisam
    encontrar todos eles perto das posições iniciais, sem associações ambíguas.
    O mapa final contém a média de (x, y, z) de cada alvo, em metros do takeoff.
    """

    def __init__(
        self,
        config: Config,
        *,
        required_count: int = 3,
        min_confirmations: int = 3,
    ) -> None:
        counts = (required_count, min_confirmations)
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("Counts must be positive integers.")

        self.required_count = required_count
        self.min_confirmations = min_confirmations

        self._match_radius = config.map_match_distance_m
        self._radial_tolerance = config.map_takeoff_distance_tolerance_m
        self._ambiguity_margin = config.map_match_ambiguity_m
        self._anchors: list[Point3D] = []
        self._position_sums: list[Point3D] = []
        self._confirmations = 0

    @property
    def confirmations(self) -> int:
        """Quantidade de fotos aceitas nesta tentativa."""
        return self._confirmations

    @property
    def confirmed(self) -> bool:
        """Indica se já há fotos suficientes para publicar o mapa."""
        return self._confirmations >= self.min_confirmations

    @property
    def positions(self) -> list[Point3D]:
        """Média das posições aceitas, mantendo a mesma ordem dos alvos."""
        return [
            (x / self._confirmations, y / self._confirmations, z / self._confirmations)
            for x, y, z in self._position_sums
        ]

    def update(self, candidates: Iterable[Point3D]) -> bool:
        """Aceita uma foto completa e atualiza as médias; ignora fotos inválidas."""
        if self.confirmed:
            return False

        points = [
            (x, y, z)
            for x, y, z in candidates
            if all(isfinite(value) for value in (x, y, z))
        ]
        if len(points) < self.required_count:
            return False

        if not self._anchors:
            # Os candidatos chegam em ordem de confiança. A ordenação XYZ
            # apenas define uma ordem estável para os alvos escolhidos.
            matched = sorted(points[: self.required_count])
        else:
            matched = self._match_positions(points)

        if matched is None or len(set(matched)) != self.required_count:
            return False

        # Só altera o mapa depois de aceitar TODOS os alvos desta foto.
        if not self._anchors:
            self._anchors = matched.copy()
            self._position_sums = matched.copy()
        else:
            self._position_sums = [
                (sum_x + x, sum_y + y, sum_z + z)
                for (sum_x, sum_y, sum_z), (x, y, z) in zip(
                    self._position_sums, matched
                )
            ]
        self._confirmations += 1
        return True

    def _candidate_matches(
        self,
        points: list[Point3D],
        anchor: Point3D,
        mean: Point3D,
    ) -> list[tuple[int, float]]:
        """Lista os candidatos próximos de um alvo: (índice, distância 3D)."""
        matches = []
        for index, point in enumerate(points):
            distance_to_mean = dist(mean, point)
            distance_to_anchor = dist(anchor, point)
            takeoff_distance_change = abs(hypot(*point) - hypot(*anchor))
            if (
                distance_to_mean <= self._match_radius
                and distance_to_anchor <= self._match_radius
                and takeoff_distance_change <= self._radial_tolerance
            ):
                matches.append((index, distance_to_mean))

        matches.sort(key=lambda match: match[1])
        # N+1 opções preservam as duas melhores associações completas.
        # Para três alvos, isso limita a busca a 4³ = 64 combinações.
        return matches[: self.required_count + 1]

    def _match_positions(self, points: list[Point3D]) -> list[Point3D] | None:
        """Associa uma detecção a cada alvo; rejeita ausência ou ambiguidade."""
        choices_by_target = [
            self._candidate_matches(points, anchor, mean)
            for anchor, mean in zip(self._anchors, self.positions)
        ]
        if any(not choices for choices in choices_by_target):
            return None

        best_indices = None
        best_cost = second_cost = float("inf")
        for assignment in product(*choices_by_target):
            indices = [index for index, _ in assignment]
            if len(set(indices)) != self.required_count:
                continue  # A mesma detecção não pode representar dois alvos.

            cost = sum(distance for _, distance in assignment)
            if cost < best_cost:
                second_cost = best_cost
                best_cost = cost
                best_indices = indices
            else:
                second_cost = min(second_cost, cost)

        if best_indices is None:
            return None
        if second_cost - best_cost < self._ambiguity_margin:
            return None
        return [points[index] for index in best_indices]
