import cv2
import os

# Model paths
yunet_model = "models/face_detection_yunet_2026may.onnx"
sface_model = "models/face_recognition_sface_2021dec.onnx"

print("Checking model files...")
print()

# Check YuNet
if os.path.exists(yunet_model):
    print("✓ YuNet model found")
else:
    print("✗ YuNet model NOT found")

# Check SFace
if os.path.exists(sface_model):
    print("✓ SFace model found")
else:
    print("✗ SFace model NOT found")

print()
print("Loading models...")
print()

# Load YuNet
try:
    detector = cv2.FaceDetectorYN.create(
        yunet_model,
        "",
        (320, 320)
    )

    print("✓ YuNet loaded successfully")

except Exception as e:
    print("✗ YuNet failed")
    print(e)

# Load SFace
try:
    recognizer = cv2.FaceRecognizerSF.create(
        sface_model,
        ""
    )

    print("✓ SFace loaded successfully")

except Exception as e:
    print("✗ SFace failed")
    print(e)

print()
print("Model test finished.")