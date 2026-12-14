# Gesture models

Not in git (`rfdetr_nano_512.onnx` is over GitHub's 100 MB limit). Copy them from `jetson-test/modelos_onnx`:

```bash
cp ~/blackbee/jetson-test/modelos_onnx/* ~/blackbee/src/cbr-2026/interaction/models/            # laptop
rsync -a ~/blackbee/jetson-test/modelos_onnx/ jetson@<ip>:~/ros2_ws/src/cbr-2026/interaction/models/   # Jetson
```

| File | Role |
|---|---|
| `rfdetr_nano_512.onnx` | hand detector (RF-DETR Nano, 512×512) |
| `vit_gestos_224.onnx` | pose classifier ViT-Small, 224 px (default, `classifier: vit`) |
| `mobilenetv4_gestos_128.onnx` | pose classifier MobileNetV4-small, 128 px (`classifier: mobilenet`) |
| `classes.json` | class order, crop size/padding, gesture table (tracked in git) |

With `inference_backend: auto|tensorrt` the mission builds `<model>_<gpu>_trt<version>_<fp16|fp32>.engine` here on the first
run (a few minutes on the Jetson) and reuses it afterwards. Engines are specific to the GPU and TensorRT version, so they are
never copied between machines; delete one to force a rebuild.
