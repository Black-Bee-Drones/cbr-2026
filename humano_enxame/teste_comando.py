import cv2
from pathlib import Path

from .hand_gesture_detector import (
    HandGestureDetector,
    HandGesture
)


# ============================================================
# CAMINHO DO MODELO
# ============================================================

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "hand_landmarker.task"
)


# ============================================================
# FUNÇÃO PRINCIPAL
# ============================================================

def main():

    # --------------------------------------------------------
    # Verifica se o modelo existe
    # --------------------------------------------------------

    if not MODEL_PATH.exists():

        print("ERRO: Modelo não encontrado!")
        print(f"Caminho procurado: {MODEL_PATH}")

        return

    print(f"Modelo encontrado em:")
    print(MODEL_PATH)

    # --------------------------------------------------------
    # Inicializa o detector
    # --------------------------------------------------------

    detector = HandGestureDetector(
        str(MODEL_PATH)
    )

    # --------------------------------------------------------
    # Abre a webcam
    # --------------------------------------------------------

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print("ERRO: Não foi possível abrir a webcam.")

        detector.close()

        return

    print("Webcam iniciada.")
    print("Pressione ESC para sair.")

    try:

        while True:

            # ------------------------------------------------
            # Captura frame
            # ------------------------------------------------

            ret, frame = camera.read()

            if not ret:

                print(
                    "ERRO: Não foi possível capturar "
                    "um frame da webcam."
                )

                break

            # ------------------------------------------------
            # Detecta as mãos
            # ------------------------------------------------

            gestures = detector.detect(frame)

            left_hand = gestures["left"]
            right_hand = gestures["right"]

            # ------------------------------------------------
            # Decide qual comando usar
            # ------------------------------------------------

            left_active = (
                left_hand != HandGesture.NONE
            )

            right_active = (
                right_hand != HandGesture.NONE
            )

            # Nenhuma mão
            if not left_active and not right_active:

                command = HandGesture.NONE

            # Apenas mão esquerda
            elif left_active and not right_active:

                command = left_hand

            # Apenas mão direita
            elif right_active and not left_active:

                command = right_hand

            # As duas mãos fazem o mesmo gesto
            elif left_hand == right_hand:

                command = left_hand

            # As duas mãos fazem gestos diferentes
            else:

                command = HandGesture.NONE

            # ------------------------------------------------
            # Mostra informações na tela
            # ------------------------------------------------

            cv2.putText(
                frame,
                f"COMANDO: {command.name}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                f"MAO ESQUERDA: {left_hand.name}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"MAO DIREITA: {right_hand.name}",
                (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            # ------------------------------------------------
            # Mostra imagem
            # ------------------------------------------------

            cv2.imshow(
                "Teste MediaPipe - Human Guided",
                frame
            )

            # ------------------------------------------------
            # ESC encerra
            # ------------------------------------------------

            if cv2.waitKey(1) & 0xFF == 27:

                break

    except KeyboardInterrupt:

        print("\nPrograma interrompido.")

    finally:

        # ----------------------------------------------------
        # Libera recursos
        # ----------------------------------------------------

        camera.release()

        cv2.destroyAllWindows()

        detector.close()

        print("Programa encerrado.")


# ============================================================
# EXECUÇÃO
# ============================================================

if __name__ == "__main__":
    main()
