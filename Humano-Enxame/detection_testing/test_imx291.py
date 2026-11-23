#!/usr/bin/env python3
"""
Teste para abrir a camera IMX291 na Jetson.

Tenta varios metodos, em ordem, e reporta qual funcionou:
  1. nvarguscamerasrc  (CSI via Argus/ISP da Jetson)
  2. v4l2src + GStreamer (CSI com driver V4L2 ou USB/UVC)
  3. OpenCV CAP_V4L2 direto (USB/UVC, ex: Arducam IMX291 USB)

Uso:
  python3 test_imx291.py                     # tenta tudo automaticamente
  python3 test_imx291.py --method argus      # so nvarguscamerasrc
  python3 test_imx291.py --method v4l2 --device /dev/video1
  python3 test_imx291.py --show              # abre janela com o video
  python3 test_imx291.py --save frame.jpg    # salva um frame
"""

import argparse
import glob
import os
import subprocess
import sys
import time

import cv2


def run(cmd):
    try:
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
        return (out.stdout + out.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f'<erro: {e}>'


def diagnostics():
    print('=' * 60)
    print('DIAGNOSTICO')
    print('=' * 60)
    print(f'OpenCV: {cv2.__version__}')
    build = cv2.getBuildInformation()
    gst_line = [ln for ln in build.splitlines() if 'GStreamer' in ln]
    print(f'OpenCV GStreamer: {gst_line[0].strip() if gst_line else "nao encontrado"}')

    devices = sorted(glob.glob('/dev/video*'))
    print(f'Dispositivos de video: {devices or "nenhum"}')

    if os.path.exists('/etc/nv_tegra_release'):
        print(f'L4T: {run("head -n1 /etc/nv_tegra_release")}')

    print('\n-- dmesg (imx291 / imx / camera) --')
    print(run("dmesg 2>/dev/null | grep -iE 'imx291|imx|tegra-camrtc|nvcsi|vi5' | tail -n 15")
          or '(sem saida ou sem permissao; tente sudo)')

    print('\n-- lsusb --')
    print(run('lsusb 2>/dev/null') or '(lsusb indisponivel)')

    if run('which v4l2-ctl'):
        for dev in devices:
            print(f'\n-- v4l2-ctl {dev} --')
            print(run(f'v4l2-ctl -d {dev} --info 2>&1 | head -n 8'))
            print(run(f'v4l2-ctl -d {dev} --list-formats-ext 2>&1 | head -n 30'))
    else:
        print('\n(v4l2-ctl nao instalado: sudo apt install v4l-utils)')
    print()


def argus_pipeline(sensor_id, w, h, fps, flip):
    return (
        f'nvarguscamerasrc sensor-id={sensor_id} ! '
        f'video/x-raw(memory:NVMM), width={w}, height={h}, framerate={fps}/1, format=NV12 ! '
        f'nvvidconv flip-method={flip} ! video/x-raw, format=BGRx ! '
        'videoconvert ! video/x-raw, format=BGR ! appsink drop=true max-buffers=1'
    )


def v4l2_gst_pipeline(device, w, h, fps):
    return (
        f'v4l2src device={device} ! '
        f'video/x-raw, width={w}, height={h}, framerate={fps}/1 ! '
        'videoconvert ! video/x-raw, format=BGR ! appsink drop=true max-buffers=1'
    )


def v4l2_gst_mjpeg_pipeline(device, w, h, fps):
    return (
        f'v4l2src device={device} ! '
        f'image/jpeg, width={w}, height={h}, framerate={fps}/1 ! '
        'jpegdec ! videoconvert ! video/x-raw, format=BGR ! appsink drop=true max-buffers=1'
    )


def try_capture(name, cap, n_frames=30):
    """Le n_frames e retorna (ok, ultimo_frame, fps_medido)."""
    if cap is None or not cap.isOpened():
        print(f'[FALHOU] {name}: nao abriu')
        return False, None, 0.0

    frame = None
    got = 0
    t0 = time.time()
    for _ in range(n_frames):
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            got += 1
    dt = time.time() - t0

    if got == 0:
        print(f'[FALHOU] {name}: abriu mas nao leu frames')
        return False, None, 0.0

    fps = got / dt if dt > 0 else 0.0
    print(f'[OK] {name}: {got}/{n_frames} frames, shape={frame.shape}, ~{fps:.1f} fps')
    return True, frame, fps


def candidates(args):
    devices = [args.device] if args.device else sorted(glob.glob('/dev/video*'))
    out = []

    if args.method in ('auto', 'argus'):
        out.append((
            f'nvarguscamerasrc sensor-id={args.sensor_id}',
            lambda: cv2.VideoCapture(
                argus_pipeline(args.sensor_id, args.width, args.height, args.fps, args.flip),
                cv2.CAP_GSTREAMER),
        ))

    if args.method in ('auto', 'gst'):
        for dev in devices:
            out.append((
                f'GStreamer v4l2src raw {dev}',
                lambda d=dev: cv2.VideoCapture(
                    v4l2_gst_pipeline(d, args.width, args.height, args.fps), cv2.CAP_GSTREAMER),
            ))
            out.append((
                f'GStreamer v4l2src MJPEG {dev}',
                lambda d=dev: cv2.VideoCapture(
                    v4l2_gst_mjpeg_pipeline(d, args.width, args.height, args.fps),
                    cv2.CAP_GSTREAMER),
            ))

    if args.method in ('auto', 'v4l2'):
        for dev in devices:
            def open_v4l2(d=dev, mjpg=False):
                cap = cv2.VideoCapture(d, cv2.CAP_V4L2)
                if cap.isOpened():
                    if mjpg:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
                    cap.set(cv2.CAP_PROP_FPS, args.fps)
                return cap
            out.append((f'OpenCV V4L2 {dev}', open_v4l2))
            out.append((f'OpenCV V4L2 MJPG {dev}', lambda d=dev: open_v4l2(d, True)))

    return out


def main():
    p = argparse.ArgumentParser(description='Teste de abertura da IMX291 na Jetson')
    p.add_argument('--method', choices=['auto', 'argus', 'gst', 'v4l2'], default='auto')
    p.add_argument('--device', default=None, help='ex: /dev/video0 (padrao: todos)')
    p.add_argument('--sensor-id', type=int, default=0)
    p.add_argument('--width', type=int, default=1920)
    p.add_argument('--height', type=int, default=1080)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--flip', type=int, default=0, help='flip-method do nvvidconv (0-7)')
    p.add_argument('--frames', type=int, default=30)
    p.add_argument('--show', action='store_true', help='mostra o video do primeiro metodo OK')
    p.add_argument('--save', default=None, help='salva um frame do primeiro metodo OK')
    p.add_argument('--all', action='store_true', help='testa todos, nao para no primeiro OK')
    p.add_argument('--no-diag', action='store_true')
    args = p.parse_args()

    if not args.no_diag:
        diagnostics()

    print('=' * 60)
    print(f'TESTES ({args.width}x{args.height}@{args.fps})')
    print('=' * 60)

    winner = None
    for name, opener in candidates(args):
        try:
            cap = opener()
        except Exception as e:  # noqa: BLE001
            print(f'[FALHOU] {name}: excecao {e}')
            continue

        ok, frame, _ = try_capture(name, cap, args.frames)
        if ok and winner is None:
            winner = (name, opener, frame)
        cap.release()
        if ok and not args.all:
            break

    print()
    if winner is None:
        print('Nenhum metodo conseguiu abrir a IMX291.')
        print('Dicas:')
        print('  - CSI: verifique se o driver/overlay da IMX291 esta carregado '
              '(sudo /opt/nvidia/jetson-io/jetson-io.py) e dmesg acima')
        print('  - CSI: reinicie o argus: sudo systemctl restart nvargus-daemon')
        print('  - USB: confira lsusb e v4l2-ctl --list-formats-ext')
        print('  - Tente outras resolucoes: --width 1280 --height 720')
        return 1

    name, opener, frame = winner
    print(f'Metodo que funcionou: {name}')

    if args.save:
        cv2.imwrite(args.save, frame)
        print(f'Frame salvo em {args.save}')

    if args.show:
        cap = opener()
        print('Mostrando video. Pressione q para sair.')
        while True:
            ok, f = cap.read()
            if not ok:
                print('Perdeu frame, saindo.')
                break
            cv2.imshow('IMX291', f)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == '__main__':
    sys.exit(main())
