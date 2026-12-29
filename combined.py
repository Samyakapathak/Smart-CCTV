
import cv2
import os
import csv
import numpy as np


# ============================================================
# PATHS AND SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FACE_DIR = os.path.join(BASE_DIR, "FaceDetection")

INPUT_VIDEO = os.path.join(
    FACE_DIR, "Input2", "cctv1.mp4"
)

KNOWN_FACES_FOLDER = os.path.join(
    FACE_DIR, "known_faces"
)

YUNET_MODEL = os.path.join(
    BASE_DIR, "models", "face_detection_yunet_2026may.onnx"
)

SFACE_MODEL = os.path.join(
    BASE_DIR, "models", "face_recognition_sface_2021dec.onnx"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "Combined Output")

OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR, "smart_cctv_output.mp4"
)

LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

LOG_FILE = os.path.join(
    LOG_DIR, "removed_intervals.csv"
)


# Static detection settings (same as compression module)
DIFFERENCE_THRESHOLD = 1.0
MOTION_PERCENT_THRESHOLD = 0.5
MOTION_PIXEL_THRESHOLD = 25

# Face recognition setting (same as face.py)
MATCH_THRESHOLD = 0.363


def process_combined(input_video=INPUT_VIDEO):

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    cap = None
    out = None
    log = None

    try:

        # ====================================================
        # LOAD FACE DETECTION MODEL
        # ====================================================

        print("\nLoading YuNet...")

        detector = cv2.FaceDetectorYN.create(
            YUNET_MODEL,
            "",
            (320, 320),
            0.5,
            0.3,
            5000
        )

        print("YuNet loaded.")

        # ====================================================
        # LOAD FACE RECOGNITION MODEL
        # ====================================================

        print("\nLoading SFace...")

        recognizer = cv2.FaceRecognizerSF.create(
            SFACE_MODEL,
            ""
        )

        print("SFace loaded.")

        # ====================================================
        # LOAD KNOWN FACES
        # ====================================================

        known_faces = []

        print("\nLoading known faces...\n")

        image_files = [
            filename
            for filename in os.listdir(KNOWN_FACES_FOLDER)
            if filename.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        for filename in image_files:

            image_path = os.path.join(
                KNOWN_FACES_FOLDER,
                filename
            )

            image = cv2.imread(image_path)

            if image is None:
                print(f"Could not read: {filename}")
                continue

            height, width = image.shape[:2]

            detector.setInputSize((width, height))

            _, faces = detector.detect(image)

            if faces is None or len(faces) == 0:
                print(f"No face found in {filename}")
                continue

            if len(faces) > 1:
                print(f"Multiple faces found in {filename}")
                continue

            face = faces[0]

            aligned_face = recognizer.alignCrop(
                image,
                face
            )

            feature = recognizer.feature(aligned_face)

            person_name = os.path.splitext(filename)[0]

            known_faces.append({
                "name": person_name,
                "feature": feature
            })

            print(f"Registered: {person_name}")

        print("\nTotal known people:", len(known_faces))

        if len(known_faces) == 0:
            raise RuntimeError("No known faces loaded.")

        # ====================================================
        # OPEN INPUT VIDEO
        # ====================================================

        cap = cv2.VideoCapture(input_video)

        if not cap.isOpened():
            raise RuntimeError("Could not open input video.")

        fps = cap.get(cv2.CAP_PROP_FPS)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0:
            raise RuntimeError("Invalid video FPS.")

        print("\nVIDEO INFORMATION")
        print("------------------------------")
        print("FPS:", fps)
        print("Resolution:", width, "x", height)
        print("Total frames:", total_frames)

        # ====================================================
        # CREATE OUTPUT VIDEO
        # ====================================================

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        out = cv2.VideoWriter(
            OUTPUT_VIDEO,
            fourcc,
            fps,
            (width, height)
        )

        if not out.isOpened():
            raise RuntimeError("Could not create output video.")

        # ====================================================
        # CREATE CSV LOG
        # ====================================================

        log = open(
            LOG_FILE,
            mode="w",
            newline="",
            encoding="utf-8"
        )

        csv_writer = csv.writer(log)

        csv_writer.writerow([
            "Start Time",
            "End Time",
            "Duration (seconds)",
            "Start Frame",
            "End Frame",
            "Reason"
        ])

        # ====================================================
        # INITIALIZE VARIABLES
        # ====================================================

        previous_frame = None

        frame_number = 0
        kept_frames = 0
        removed_frames = 0

        static_start_frame = None
        static_end_frame = None

        # ====================================================
        # FRAME TO TIME CONVERSION
        # ====================================================

        def frame_to_time(number):

            seconds = number / fps

            minutes = int(seconds // 60)

            remaining_seconds = seconds % 60

            return f"{minutes:02d}:{remaining_seconds:06.3f}"

        # ====================================================
        # SAVE STATIC INTERVAL
        # ====================================================

        def save_static_interval(start_frame, end_frame):

            if start_frame is None:
                return

            start_time = frame_to_time(start_frame)
            end_time = frame_to_time(end_frame)

            duration = (
                (end_frame - start_frame + 1) / fps
            )

            csv_writer.writerow([
                start_time,
                end_time,
                f"{duration:.3f}",
                start_frame,
                end_frame,
                "Static frames"
            ])

            print(
                f"STATIC INTERVAL | "
                f"{start_time} -> {end_time} | "
                f"Duration: {duration:.3f} sec"
            )

        # ====================================================
        # PROCESS VIDEO
        # ====================================================

        print("\nStarting Combined Smart CCTV...\n")

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            # ------------------------------------------------
            # STATIC FRAME DETECTION
            # ------------------------------------------------

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            is_static = False

            if previous_frame is not None:

                difference = cv2.absdiff(
                    previous_frame,
                    gray
                )

                difference_score = difference.mean()

                _, motion_mask = cv2.threshold(
                    difference,
                    MOTION_PIXEL_THRESHOLD,
                    255,
                    cv2.THRESH_BINARY
                )

                moving_pixels = cv2.countNonZero(
                    motion_mask
                )

                total_pixels = (
                    motion_mask.shape[0] *
                    motion_mask.shape[1]
                )

                motion_percentage = (
                    moving_pixels / total_pixels
                ) * 100

                low_difference = (
                    difference_score < DIFFERENCE_THRESHOLD
                )

                no_significant_motion = (
                    motion_percentage < MOTION_PERCENT_THRESHOLD
                )

                is_static = (
                    low_difference and
                    no_significant_motion
                )

            # Update previous frame BEFORE annotations
            previous_frame = gray

            # ------------------------------------------------
            # REMOVE STATIC FRAME
            # ------------------------------------------------

            if is_static:

                removed_frames += 1

                if static_start_frame is None:
                    static_start_frame = frame_number

                static_end_frame = frame_number

                continue

            # ------------------------------------------------
            # CLOSE PREVIOUS STATIC INTERVAL
            # ------------------------------------------------

            if static_start_frame is not None:

                save_static_interval(
                    static_start_frame,
                    static_end_frame
                )

                static_start_frame = None
                static_end_frame = None

            # ------------------------------------------------
            # FACE DETECTION
            # ------------------------------------------------

            detector.setInputSize((width, height))

            _, faces = detector.detect(frame)

            # ------------------------------------------------
            # FACE RECOGNITION
            # ------------------------------------------------

            if faces is not None:

                for face in faces:

                    aligned_face = recognizer.alignCrop(
                        frame,
                        face
                    )

                    feature = recognizer.feature(
                        aligned_face
                    )

                    best_name = "Unknown"
                    best_score = -1

                    for known in known_faces:

                        score = recognizer.match(
                            feature,
                            known["feature"],
                            cv2.FaceRecognizerSF_FR_COSINE
                        )

                        if score > best_score:
                            best_score = score
                            best_name = known["name"]

                    if best_score < MATCH_THRESHOLD:
                        best_name = "Unknown"

                    # ----------------------------------------
                    # FACE BOUNDING BOX
                    # ----------------------------------------

                    x = int(face[0])
                    y = int(face[1])
                    w = int(face[2])
                    h = int(face[3])

                    if best_name == "Unknown":
                        color = (0, 0, 255)
                    else:
                        color = (0, 255, 0)

                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + w, y + h),
                        color,
                        2
                    )

                    # ----------------------------------------
                    # FACE LABEL
                    # ----------------------------------------

                    label = f"{best_name} {best_score:.2f}"

                    cv2.rectangle(
                        frame,
                        (x, y - 30),
                        (x + w, y),
                        color,
                        -1
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x + 5, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )

            # ------------------------------------------------
            # WRITE ANNOTATED MOVING FRAME
            # ------------------------------------------------

            out.write(frame)

            kept_frames += 1

            # ------------------------------------------------
            # DISPLAY
            # ------------------------------------------------

            cv2.imshow(
                "Combined Smart CCTV",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nProcessing stopped by user.")
                break

        # ====================================================
        # SAVE FINAL STATIC INTERVAL
        # ====================================================

        if static_start_frame is not None:

            save_static_interval(
                static_start_frame,
                static_end_frame
            )

        # ====================================================
        # SUMMARY
        # ====================================================

        print("\n" + "=" * 55)
        print("COMBINED SMART CCTV COMPLETE")
        print("=" * 55)

        print("Total frames processed:", frame_number)
        print("Frames kept:", kept_frames)
        print("Frames removed:", removed_frames)

        print(
            "Percentage removed:",
            f"{(removed_frames / frame_number * 100):.2f}%"
            if frame_number else "0%"
        )

        print("\nOutput video:", OUTPUT_VIDEO)
        print("CSV log:", LOG_FILE)

        print("=" * 55)

    finally:

        if cap is not None:
            cap.release()

        if out is not None:
            out.release()

        if log is not None:
            log.close()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    process_combined()
