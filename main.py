from pathlib import Path
import time

import cv2
import mediapipe as mp

MODEL_PATH = Path(__file__).resolve().with_name("gesture_recognizer.task")
last_reported = None


def on_result(result, _output_image: mp.Image, _timestamp_ms: int) -> None:
    global last_reported

    hands = []
    for categories in result.gestures:
        if categories:
            gesture = categories[0]
            hands.append(f"{gesture.category_name} ({gesture.score:.2f})")

    message = ", ".join(hands) if hands else "No gesture"
    if message != last_reported:
        print(message)
        last_reported = message


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Download gesture_recognizer.task into the same folder as main.py."
        )

    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
        num_hands=2,
        result_callback=on_result,
    )

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open webcam. Check that it is connected and available.")

    last_timestamp_ms = -1

    try:
        with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the webcam.")

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = max(time.monotonic_ns() // 1_000_000, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                recognizer.recognize_async(image, timestamp_ms)

                cv2.imshow("Gesture Recognizer - press Q to quit", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()