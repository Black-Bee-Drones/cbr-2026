#!/usr/bin/env bash
# Phase 3 simulation in the nectar-sim container, with the host webcam and display.
#
#   ./sim_docker.sh up       start the container (webcam + X11 + repo mounted) and build
#   ./sim_docker.sh shell    open another terminal inside it
#   ./sim_docker.sh down     stop it
#
# Env: IMAGE (default blackbee/nectar-sim:jazzy), VIDEO (default /dev/video0)
set -euo pipefail

IMAGE="${IMAGE:-blackbee/nectar-sim:jazzy}"
VIDEO="${VIDEO:-/dev/video0}"
NAME="interaction-sim"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"  # cbr-2026
WS=/home/ros2_ws

up() {
    [ -e "$VIDEO" ] || { echo "webcam $VIDEO not found (ls /dev/video*)"; exit 1; }
    # Same GPU/GUI setup as ~/blackbee/env/run.sh:
    # * root in the container may use the (X)Wayland display;
    # * --gpus + PRIME offload vars: render on the RTX, not the Radeon iGPU
    #   (otherwise "failed to load driver: radeonsi");
    # * GZ_IP=127.0.0.1: with --net=host gz-transport multicasts on the Wi-Fi and
    #   the GUI waits forever for /gazebo/starting_world.
    xhost +si:localuser:root >/dev/null 2>&1 || true

    # --device: webcam node; video group: permission to open it.
    docker run -d --rm --name "$NAME" --hostname "$NAME" \
        --network host --ipc host --shm-size=1g \
        --gpus all \
        -e NVIDIA_DRIVER_CAPABILITIES=all \
        -e __NV_PRIME_RENDER_OFFLOAD=1 \
        -e __GLX_VENDOR_LIBRARY_NAME=nvidia \
        -e GZ_IP="${GZ_IP:-127.0.0.1}" \
        -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-14}" \
        --device "$VIDEO" --group-add video \
        -e DISPLAY="${DISPLAY:-:0}" -e QT_X11_NO_MITSHM=1 \
        -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
        -v "$REPO":"$WS/src/cbr-2026" \
        "$IMAGE" sleep infinity

    docker exec "$NAME" bash -lc "
        set -e
        apt-get update -qq && apt-get install -y -qq ros-jazzy-yasmin ros-jazzy-yasmin-ros >/dev/null
        source /opt/ros/jazzy/setup.bash && source $WS/.venv/bin/activate
        cd $WS && colcon build --symlink-install --packages-select interaction mapping_v2
        # Entry points get a /usr/bin/python3 shebang that cannot see the venv
        # (mediapipe, geopy): point them at the venv python.
        sed -i '1s|.*|#!$WS/.venv/bin/python|' install/*/lib/*/sm_interaction install/*/lib/*/gesture_test install/*/lib/*/mangalarga
    "
    echo "ready: run '$0 shell' in each terminal"
}

shell() {
    docker exec -it "$NAME" bash -c \
        "source /opt/ros/jazzy/setup.bash && source $WS/install/local_setup.bash && \
         source $WS/.venv/bin/activate && cd $WS/src/nectar-sdk && exec bash"
}

case "${1:-}" in
    up) up ;;
    shell) shell ;;
    down) docker stop "$NAME" ;;
    *) sed -n 2,9p "$0"; exit 1 ;;
esac
