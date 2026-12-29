import cv2
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL = os.path.join(BASE_DIR, "..", "models", "face_detection_yunet_2026may.onnx")
FOLDER = os.path.join(BASE_DIR, "known_faces")
detector = cv2.FaceDetectorYN.create(
    MODEL,
    "",
    (320, 320),
    0.5,       # Confidence threshold
    0.3,       # NMS threshold
    5000       # Maximum detections
)
files = [
    f for f in os.listdir(FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

for filename in files:

    path = os.path.join(FOLDER, filename)

    image = cv2.imread(path)

    if image is None:
        print(f"Could not read: {filename}")
        continue

    height, width = image.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(image)

    print()
    print(filename)
    print("Image size:", width, "x", height)

    if faces is None:
        print("❌ No face detected")
        continue

    print("✅ Faces detected:", len(faces))

    for face in faces:

        x, y, w, h = face[:4]

        x = int(x)
        y = int(y)
        w = int(w)
        h = int(h)

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

    cv2.imshow(
        filename,
        image
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()