from pathlib import Path
import time

import cv2
import mediapipe as mp

# Look for the model file in the same folder as this script.
MODEL_PATH = Path(__file__).resolve().with_name("gesture_recognizer.task")

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)


def main() -> None:
    # Stop with a clear error if the required model file is missing.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Download gesture_recognizer.task into the same folder as main.py."
        )

    # Process webcam frames one at a time so landmarks are available for drawing.
    options = mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )

    # Open the default webcam.
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open webcam. Check that it is connected and available.")

    # MediaPipe requires each frame to have a newer timestamp than the previous one.
    last_timestamp_ms = -1
    last_reported = None

    try:
        # Keep the recognizer open while processing the live webcam feed.
        with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the webcam.")

                # Mirror the preview, like a selfie camera.
                frame = cv2.flip(frame, 1)

                # OpenCV reads BGR frames; MediaPipe expects RGB image data.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # Use a steadily increasing timestamp for this frame.
                timestamp_ms = max(
                    time.monotonic_ns() // 1_000_000,
                    last_timestamp_ms + 1,
                )
                last_timestamp_ms = timestamp_ms

                # Recognize the gesture in this frame and print changes only.
                result = recognizer.recognize_for_video(image, timestamp_ms)
                hands = []
                for categories in result.gestures:
                    if categories:
                        gesture = categories[0]
                        hands.append(f"{gesture.category_name} ({gesture.score:.2f})")

                message = ", ".join(hands) if hands else "No gesture"
                if message != last_reported:
                    print(message)
                    last_reported = message

                # Convert normalized landmarks to pixels, then draw the hand skeleton.
                height, width = frame.shape[:2]
                for hand_landmarks in result.hand_landmarks:
                    points = [
                        (round(point.x * width), round(point.y * height))
                        for point in hand_landmarks
                    ]

                    for start, end in HAND_CONNECTIONS:
                        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)

                    for point in points:
                        cv2.circle(frame, point, 5, (0, 0, 255), -1)

                # Show the webcam preview. Press Q to stop the program.
                cv2.imshow("Gesture Recognizer - press Q to quit", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        # Release the webcam and close the preview, even if an error occurs.
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()