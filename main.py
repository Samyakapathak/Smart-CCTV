import sys
import os
import importlib.util


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FACE_DIR = os.path.join(BASE_DIR, "FaceDetection")
COMPRESSOR_DIR = os.path.join(BASE_DIR, "Video Compresser")

INPUT_VIDEO = os.path.join(
    FACE_DIR, "Input2", "cctv1.mp4"
)


# ============================================================
# LOAD FACE RECOGNITION MODULE
# ============================================================

sys.path.insert(0, FACE_DIR)

import face


# ============================================================
# LOAD VIDEO COMPRESSION MODULE
# ============================================================

compressor_path = os.path.join(
    COMPRESSOR_DIR, "compressor.py"
)

spec = importlib.util.spec_from_file_location(
    "compressor",
    compressor_path
)

compressor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compressor)
import combined

# ============================================================
# MAIN MENU
# ============================================================

def main():

    while True:

        print("\n")
        print("=" * 60)
        print("              SMART CCTV SYSTEM")
        print("=" * 60)

        print("1. Face Recognition Only")
        print("2. Video Compression Only")
        print("3. Combined Smart CCTV")
        print("4. Exit")

        print("=" * 60)

        choice = input("Enter your choice (1-4): ")

        # ----------------------------------------------------
        # FACE RECOGNITION
        # ----------------------------------------------------

        if choice == "1":

            print("\nStarting Face Recognition...\n")

            face.process_video(
                input_video=INPUT_VIDEO
            )

        # ----------------------------------------------------
        # VIDEO COMPRESSION
        # ----------------------------------------------------

        elif choice == "2":

            print("\nStarting Video Compression...\n")

            compressor.process_video(
                input_video=INPUT_VIDEO
            )

        # ----------------------------------------------------
        # COMBINED MODE
        # ----------------------------------------------------

        elif choice == "3":

            print("\nStarting Combined Smart CCTV...\n")

            combined.process_combined(
                input_video=INPUT_VIDEO
            )
        # ----------------------------------------------------
        # EXIT
        # ----------------------------------------------------

        elif choice == "4":

            print("\nExiting Smart CCTV System...")
            break

        else:

            print("\nInvalid choice! Please enter 1, 2, 3 or 4.")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()