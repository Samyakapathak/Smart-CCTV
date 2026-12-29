import cv2
import os
import numpy as np


# ============================================================
# SETTINGS
# ============================================================

# ============================================================
# SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

YUNET_MODEL = os.path.join(
    PROJECT_DIR, "models", "face_detection_yunet_2026may.onnx"
)

SFACE_MODEL = os.path.join(
    PROJECT_DIR, "models", "face_recognition_sface_2021dec.onnx"
)

KNOWN_FACES_FOLDER = os.path.join(
    BASE_DIR, "known_faces"
)

INPUT_VIDEO = os.path.join(
    BASE_DIR, "Input2", "cctv1.mp4"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "output"
)

OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR, "recognized_video.mp4"
)

MATCH_THRESHOLD = 0.363

# SFace cosine similarity threshold
# Higher = stricter matching
MATCH_THRESHOLD = 0.363
def process_video(input_video=INPUT_VIDEO, output_video=OUTPUT_VIDEO):

    INPUT_VIDEO = input_video
    OUTPUT_VIDEO = output_video

    # ============================================================
    # CREATE OUTPUT FOLDER
    # ============================================================

    os.makedirs(OUTPUT_DIR, exist_ok=True)

        # ============================================================
        # LOAD MODELS
        # ============================================================

    print("Loading YuNet...")

    detector = cv2.FaceDetectorYN.create(
            YUNET_MODEL,
            "",
            (320, 320),
            0.5,
            0.3,
            5000
        )
    print("YuNet loaded.")


    print("Loading SFace...")

    recognizer = cv2.FaceRecognizerSF.create(
        SFACE_MODEL,
        ""
    )

    print("SFace loaded.")


    # ============================================================
    # LOAD KNOWN FACES
    # ============================================================

    known_faces = []

    print()
    print("Loading known faces...")
    print()


    files = os.listdir(KNOWN_FACES_FOLDER)

    image_files = [
        file
        for file in files
        if file.lower().endswith(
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

            print(
                f"Could not read: {filename}"
            )

            continue


        # --------------------------------------------------------
        # Set detector size
        # --------------------------------------------------------

        height, width = image.shape[:2]

        detector.setInputSize(
            (width, height)
        )


        # --------------------------------------------------------
        # Detect face
        # --------------------------------------------------------

        _, faces = detector.detect(image)


        if faces is None or len(faces) == 0:

            print(
                f"No face found in {filename}"
            )

            continue


        if len(faces) > 1:

            print(
                f"Multiple faces found in {filename}"
            )

            print(
                "Use an image containing "
                "only one person."
            )

            continue


        # --------------------------------------------------------
        # Get face
        # --------------------------------------------------------

        face = faces[0]


        # --------------------------------------------------------
        # Align face
        # --------------------------------------------------------

        aligned_face = recognizer.alignCrop(
            image,
            face
        )


        # --------------------------------------------------------
        # Generate feature
        # --------------------------------------------------------

        feature = recognizer.feature(
            aligned_face
        )


        # --------------------------------------------------------
        # Person name
        # --------------------------------------------------------

        person_name = os.path.splitext(
            filename
        )[0]


        # --------------------------------------------------------
        # Save
        # --------------------------------------------------------

        known_faces.append({
            "name": person_name,
            "feature": feature
        })


        print(
            f"✓ Registered: {person_name}"
        )


    print()

    print(
        "Total known people:",
        len(known_faces)
    )

    print()


    if len(known_faces) == 0:

        print("ERROR: No known faces loaded.")

        exit()


    # ============================================================
    # OPEN INPUT VIDEO
    # ============================================================

    cap = cv2.VideoCapture(
        INPUT_VIDEO
    )


    if not cap.isOpened():

        print(
            "ERROR: Could not open input video."
        )

        exit()


    # ============================================================
    # VIDEO INFORMATION
    # ============================================================

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )


    print("Video FPS:", fps)

    print(
        "Video resolution:",
        width,
        "x",
        height
    )


    # ============================================================
    # OUTPUT VIDEO
    # ============================================================

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    out = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )


    # ============================================================
    # PROCESS VIDEO
    # ============================================================

    frame_number = 0


    while True:

        ret, frame = cap.read()


        if not ret:

            break


        frame_number += 1


        # --------------------------------------------------------
        # Set detector input size
        # --------------------------------------------------------

        detector.setInputSize(
            (width, height)
        )


        # --------------------------------------------------------
        # DETECT FACES
        # --------------------------------------------------------

        _, faces = detector.detect(
            frame
        )


        if faces is not None:

            # ----------------------------------------------------
            # PROCESS EVERY DETECTED FACE
            # ----------------------------------------------------

            for face in faces:


                # ------------------------------------------------
                # Align detected face
                # ------------------------------------------------

                aligned_face = recognizer.alignCrop(
                    frame,
                    face
                )


                # ------------------------------------------------
                # Generate feature
                # ------------------------------------------------

                feature = recognizer.feature(
                    aligned_face
                )


                # ------------------------------------------------
                # Compare against all known people
                # ------------------------------------------------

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


                # ------------------------------------------------
                # Check threshold
                # ------------------------------------------------

                if best_score < MATCH_THRESHOLD:

                    best_name = "Unknown"


                # ------------------------------------------------
                # FACE BOX
                # ------------------------------------------------

                x = int(face[0])

                y = int(face[1])

                w = int(face[2])

                h = int(face[3])


                # ------------------------------------------------
                # COLOR
                # ------------------------------------------------

                if best_name == "Unknown":

                    box_color = (
                        0,
                        0,
                        255
                    )

                else:

                    box_color = (
                        0,
                        255,
                        0
                    )


                # ------------------------------------------------
                # DRAW FACE BOX
                # ------------------------------------------------

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    box_color,
                    2
                )


                # ------------------------------------------------
                # LABEL
                # ------------------------------------------------

                label = (
                    f"{best_name} "
                    f"{best_score:.2f}"
                )


                # ------------------------------------------------
                # LABEL BACKGROUND
                # ------------------------------------------------

                cv2.rectangle(
                    frame,
                    (x, y - 30),
                    (x + w, y),
                    box_color,
                    -1
                )


                # ------------------------------------------------
                # WRITE LABEL
                # ------------------------------------------------

                cv2.putText(
                    frame,
                    label,
                    (x + 5, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )


        # ========================================================
        # WRITE OUTPUT FRAME
        # ========================================================

        out.write(frame)


        # ========================================================
        # DISPLAY
        # ========================================================

        cv2.imshow(
            "Smart CCTV - Face Recognition",
            frame
        )


        # Press Q to stop
        if cv2.waitKey(1) & 0xFF == ord("q"):

            break


    # ============================================================
    # CLEANUP
    # ============================================================

    cap.release()

    out.release()

    cv2.destroyAllWindows()


    # ============================================================
    # COMPLETE
    # ============================================================

    print()
    print("=" * 60)

    print("FACE RECOGNITION COMPLETE")

    print("=" * 60)

    print(
        "Output video:",
        OUTPUT_VIDEO
    )

    print("=" * 60)
if __name__ == "__main__":
    process_video()    