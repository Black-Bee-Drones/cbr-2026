# CBR 2026 Gazebo arena

Scenery-only `model://cbr_arena` for Nectar indoor SITL (no iris/cameras in this package).
The operator stands at the centre X (0, 0).

Regenerate SDF after editing dimensions:

```bash
python3 simulation/gen_cbr_arena.py
```

## Preview (no drone)

```bash
export GZ_SIM_RESOURCE_PATH=$(ros2 pkg prefix interaction)/share/interaction/simulation/models:$GZ_SIM_RESOURCE_PATH
gz sim -r $(ros2 pkg prefix interaction)/share/interaction/simulation/cbr_scenery.sdf
```

## Full SITL (direct MAVLink)

Feeder: SERIAL0 / `5760`; mission:
SERIAL1 / `5762`.

```bash
# T1 — nectar-sdk
make sim-start FIRMWARE=ardupilot ENV=indoor

# T2
nectar-activate
ros2 launch interaction sitl_gazebo.launch.py

# T3
nectar-activate
ros2 launch interaction simulation.launch.py
```
