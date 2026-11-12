"""CBR 2026 Task 2 on the real drone (Jetson): VSLAM + vision pose bridge + mission.

Replaces the three manual terminals. The commands live in
``pkg_delivery.config.LaunchCommands`` (edit them there); each field is also a
launch argument of the same name for one-off overrides.

  T1: isaac_activate  + vslam_cmd   (inside the Isaac ROS container, docker exec;
                                     the container is started and held by the launch
                                     if none is running, and removed when it stops)
  T2: vp_cmd                        (aliases from ~/.bashrc / ~/.bash_aliases)
  T3: task_cmd --config task_config (after mission_delay seconds)

Usage:
  ros2 launch pkg_delivery task2.launch.py
  ros2 launch pkg_delivery task2.launch.py mission:=false   # task in its own terminal
  ros2 launch pkg_delivery task2.launch.py isaac_container:=<name> mission_delay:=20.0

Ctrl+C stops everything, including the launch running inside the container.

Shutdown note: launch does not start new processes once shutdown has begun (an
OnShutdown ExecuteProcess never runs), and its SIGINT only reaches the direct child.
So every wrapper below either ``exec``s its command or cleans up in its own trap.
"""

from dataclasses import fields

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from pkg_delivery.config import LaunchCommands

# Every LaunchCommands field reaches the shell snippets below as an env var of the
# same name in upper case (ISAAC_ACTIVATE, VSLAM_CMD, ...).
_ENV = {f.name.upper(): LaunchConfiguration(f.name) for f in fields(LaunchCommands)}

# Seconds each wrapper gets between SIGINT and SIGTERM (cuVSLAM is slow to stop).
_STOP_TIMEOUT = "20"

# Load the user's aliases (vp, ...) and env (ISAAC_ROS_WS, ...). The standard Ubuntu
# ~/.bashrc returns early when non-interactive; strip that guard so what is defined
# after it is loaded too.
_LOAD_BASHRC = (
    "shopt -s expand_aliases; "
    "[ -f ~/.bashrc ] && source <(sed '/^case \\$- in/,/^esac/d' ~/.bashrc) >/dev/null 2>&1; "
    "[ -f ~/.bash_aliases ] && source ~/.bash_aliases; "
)

# run_cmd "<command>": expand a leading alias, then `exec` the result so the process
# itself receives the launch's SIGINT and keeps this terminal's stdin. Compound
# commands (; & |) cannot be exec'd and run under eval instead.
_RUN_CMD = (
    'run_cmd() { local cmd="$1" first="${1%% *}" rest="" def; '
    '[ "$first" != "$1" ] && rest="${1#"$first"}"; '
    'if def=$(alias "$first" 2>/dev/null); then eval "def=${def#*=}"; cmd="$def$rest"; fi; '
    'case "$cmd" in *[\\;\\&\\|]*) eval "$cmd" ;; *) eval "exec $cmd" ;; esac; }; '
)

_FIND_C = (
    'find_c() { [ -n "$ISAAC_CONTAINER" ] && echo "$ISAAC_CONTAINER" '
    '|| docker ps --format "{{.Names}}" | grep -m1 isaac_ros; }; '
)

# Waits (up to 5 min: the first activate may pull/build the image) for the Isaac
# container and stores its name in $C.
_WAIT_CONTAINER = (
    _FIND_C
    + 'for i in $(seq 300); do C=$(find_c); [ -n "$C" ] && break; sleep 1; done; '
    'if [ -z "$C" ]; then '
    'echo "[task2] Isaac ROS container did not come up ($ISAAC_ACTIVATE)" >&2; '
    'exit 1; fi; '
)

# Forward the host DDS settings: `docker exec` does not inherit them, and without
# ROS_DOMAIN_ID VSLAM publishes on domain 0 while vp/mission listen on the host's.
_DDS_ENV = (
    '-e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" '
    '${RMW_IMPLEMENTATION:+-e RMW_IMPLEMENTATION=$RMW_IMPLEMENTATION} '
    '${ROS_LOCALHOST_ONLY:+-e ROS_LOCALHOST_ONLY=$ROS_LOCALHOST_ONLY} '
)

# Same environment as an `isaac-ros activate` shell: ROS + the dev workspace overlay.
_CONTAINER_ENV = (
    "source /opt/ros/*/setup.bash; "
    "[ -f /workspaces/isaac_ros-dev/install/setup.bash ] && "
    "source /workspaces/isaac_ros-dev/install/setup.bash; "
)


def _shell(name: str, script: str, condition: str) -> ExecuteProcess:
    return ExecuteProcess(
        cmd=["bash", "-c", script],
        additional_env=_ENV,
        name=name,
        output="screen",
        emulate_tty=True,
        sigterm_timeout=_STOP_TIMEOUT,
        condition=IfCondition(LaunchConfiguration(condition)),
    )


def generate_launch_description():
    """Task 2: Isaac VSLAM (docker) + vp bridge + mission, from LaunchCommands."""
    # 0. Isaac container. `isaac-ros activate` runs `docker run -it --rm`: it needs a
    #    TTY and the container only lives while its shell is open. If none is running,
    #    hold an activate session on a pseudo-TTY (`script`) for the whole launch;
    #    stopping the launch closes it and the container is removed. A container you
    #    already activated in another terminal is reused and left alone.
    container = _shell(
        "isaac_container",
        _LOAD_BASHRC + _FIND_C
        + 'if [ -n "$(find_c)" ]; then exec sleep infinity; fi; '
        'echo "[task2] Starting the Isaac ROS container: $ISAAC_ACTIVATE"; '
        'sleep infinity | script -qfec "$ISAAC_ACTIVATE" /dev/null >/dev/null & '
        # Closing the session SIGKILLs everything in the container; let cuVSLAM stop
        # on its own first (a hard kill leaves stale CUDA/GXF state behind).
        "stop() { C=$(find_c); if [ -n \"$C\" ]; then "
        'docker exec "$C" pkill -INT -f "$VSLAM_KILL_PATTERN"; '
        'for i in $(seq 15); do docker exec "$C" pgrep -f "$VSLAM_KILL_PATTERN" '
        '>/dev/null || break; sleep 1; done; fi; pkill -P $$; exit 0; }; '
        "trap stop INT TERM; wait",
        "vslam",
    )

    # 1. RealSense + Isaac ROS Visual SLAM inside the container. docker exec without
    #    a TTY does not forward signals, so the trap stops the inner launch (otherwise
    #    cuVSLAM keeps running and the next start fails with the stale GXF mutex).
    vslam = _shell(
        "isaac_vslam",
        _WAIT_CONTAINER
        + 'echo "[task2] Isaac container: $C (ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0})"; '
        + 'docker exec -u "$DOCKER_USER" ' + _DDS_ENV + '"$C" bash -c '
        + f'"{_CONTAINER_ENV}exec $VSLAM_CMD" </dev/null & P=$!; '
        + "trap 'docker exec \"$C\" pkill -INT -f \"$VSLAM_KILL_PATTERN\"' INT TERM; "
        + 'wait $P; wait $P',
        "vslam",
    )

    # 2. Vision pose bridge to the Pixhawk.
    vp = _shell("vp", _LOAD_BASHRC + _RUN_CMD + 'run_cmd "$VP_CMD"', "vp")

    # 3. Mission, delayed so VSLAM is tracking and the EKF has vision. stdin comes
    #    from this terminal (takeoff ENTER prompt).
    task = _shell(
        "task", _LOAD_BASHRC + _RUN_CMD + 'run_cmd "$TASK_CMD --config $TASK_CONFIG"',
        "mission",
    )
    mission = TimerAction(
        period=LaunchConfiguration("mission_delay"),
        actions=[LogInfo(msg="[task2] Starting the task"), task],
        condition=IfCondition(LaunchConfiguration("mission")),
    )

    defaults = LaunchCommands()
    return LaunchDescription(
        [
            DeclareLaunchArgument("vslam", default_value="true",
                                  description="Start Isaac ROS VSLAM in the container"),
            DeclareLaunchArgument("vp", default_value="true",
                                  description="Start the vision pose bridge"),
            DeclareLaunchArgument("mission", default_value="true",
                                  description="Start the task"),
            *[
                DeclareLaunchArgument(f.name, default_value=str(getattr(defaults, f.name)),
                                      description="pkg_delivery.config.LaunchCommands")
                for f in fields(LaunchCommands)
            ],
            container,
            vslam,
            vp,
            mission,
        ]
    )
