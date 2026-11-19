
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:

    # True para executar contra ArduPilot SITL/Gazebo pelo MAVROS.
    # False mantém as configurações para o drone real.
    sim_mode: bool = False
    pose_mode: bool = True
    with_c920: bool = False

    # VALORES DE INITIALIZE
    image_width: float = 500.0
    image_height: float = 300.0

    # VALORES DE TAKEOFF (metros)
    takeoff_height: float = 1.4
    takeoff_max_retries: int = 10
    takeoff_timeout: float = 30.0
    takeoff_precision: float = 0.2
    post_takeoff_delay: float = 2.0

    # VALORES DE GOTO_HUMAN
    drone_y_value: float = -3.5 #NOTE negativo pois a camera de pose está contrária a camera de vision 
    drone_x_value: float = 2
    goto_timeout: float = 30.0

    limit_x_left: float = 340.0
    limit_x_right: float = 300.0

    limit_y_up: float = 260.0
    limit_y_down: float = 220.0

    foreward_fast_treshold: float = 200.0
    foreward_stop_treshold: float = 300.0
    foreward_fast_velocity: float = 30.0
    foreward_slow_velocity: float = 10.0

    blank_maximun: float = 20.0

    # VALORES DE HUMAN_GUIDED
    crop_size: int = 240
    min_det_conf: float = 0.5
    min_cls_conf: float = 0.5

    # Thresholds dependentes de pose_mode
    land_treshold: int = field(init=False)
    up_treshold: int = field(init=False)
    return_treshold: int = field(init=False)
    down_treshold: int = field(init=False)
    foreward_treshold: int = field(init=False)
    backward_treshold: int = field(init=False)
    left_treshold: int = field(init=False)
    right_treshold: int = field(init=False)
    yawl_left_treshold: int = field(init=False)
    yawl_right_treshold: int = field(init=False)

    # Velocidades dos comandos de gesto (m/s e rad/s)
    up_velocity: float = 0.15
    down_velocity: float = -0.15
    foreward_velocity: float = 0.15
    backward_velocity: float = -0.15
    lateral_velocity: float = 0.1
    yaw_velocity: float = 0.25 * 3.14

    # Tempo para ativação do gesto de RETURN (segundos)
    seconds_hold_gesture: float = 2.0

    max_frames_landed: int = 30

    # SALVAMENTO DE IMAGENS (HUMAN_GUIDED)
    # salva raw/ e overlay/ na home de quem roda
    save_images: bool = True
    save_images_dir: str = '~/humano_enxame_images'
    save_images_every_n: int = 5   # salva 1 a cada N quadros

    # VALORES DE HANDS DETECTOR
    dominance_ratio: float = 1.20
    min_movement: float = 0.05

    # VALORES PARA O ESTADO DE RETURN (metros e segundos)
    return_precision_m: float = 0.15

    # DRONE (real)
    drone_type: str = 'mavlink'
    connection_string: str = 'udp:127.0.0.1:14551'
    expect_lidar: bool = True
    start_driver: bool = False
    vision_pose_topic: str = '/mavros/vision_pose/pose_cov'

    # DRONE (sim)
    sim_connection_string: str = 'tcp://127.0.0.1:5762'
    sim_expect_lidar: bool = True

    # MODELS
    hand_detector_path: str = 'models/hand_detector/best.pt'
    gesture_classifier_path: str = 'models/gesture_classifier/best.pt'

    # CAMERA (real: tópico ROS do drone)
    image_source: str = '/camera/color/image_raw'
    camera_timeout: float = 5.0

    # CAMERA (simulação: webcam USB local)
    sim_image_source: str = 'webcam'
    sim_camera_device_index: int = 1

    def __post_init__(self):
        """Calcula os thresholds de acordo com o modo de detecção."""

        if self.pose_mode:
            thresholds = {
                "land_treshold": 10,
                "up_treshold": 10,
                "return_treshold": 20,
                "down_treshold": 7,
                "foreward_treshold": 7,
                "backward_treshold": 7,
                "left_treshold": 7,
                "right_treshold": 7,
                "yawl_left_treshold": 7,
                "yawl_right_treshold": 7,
            }
        else:
            thresholds = {
                "land_treshold": 7,
                "up_treshold": 5,
                "return_treshold": 7,
                "down_treshold": 5,
                "foreward_treshold": 5,
                "backward_treshold": 5,
                "left_treshold": 5,
                "right_treshold": 5,
                "yawl_left_treshold": 5,
                "yawl_right_treshold": 5,
            }

        for name, value in thresholds.items():
            object.__setattr__(self, name, value)
