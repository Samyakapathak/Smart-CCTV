import cv2
import os
import csv


# ============================================================
# ============================================================
# SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

INPUT_VIDEO = os.path.join(
    PROJECT_DIR, "FaceDetection", "Input2", "cctv1.mp4"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "Output")

OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR, "cctv1_filtered_video.mp4"
)

LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

LOG_FILE = os.path.join(
    LOG_DIR, "cctv1_removed_intervals.csv"
)

DIFFERENCE_THRESHOLD = 1.0
MOTION_PERCENT_THRESHOLD = 0.5
MOTION_PIXEL_THRESHOLD = 25

def process_video(input_video=INPUT_VIDEO, output_video=OUTPUT_VIDEO, log_file=LOG_FILE):
# ============================================================
    # CREATE DIRECTORIES
    # ============================================================

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)


    # ============================================================
    # OPEN VIDEO
    # ============================================================

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():

        print("Error: Could not open video.")
        exit()


    # ============================================================
    # VIDEO INFORMATION
    # ============================================================

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )


    print()
    print("Video Information")
    print("-----------------------------")
    print("FPS:", fps)
    print("Resolution:", width, "x", height)
    print("Total Frames:", total_frames)
    print()


    # ============================================================
    # OUTPUT VIDEO
    # ============================================================

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        output_video,
        fourcc,
        fps,
        (width, height)
    )


    # ============================================================
    # CSV LOG
    # ============================================================

    log = open(
        log_file,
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


    # ============================================================
    # VARIABLES
    # ============================================================

    previous_frame = None

    frame_number = 0

    kept_frames = 0

    removed_frames = 0


    # ============================================================
    # STATIC INTERVAL TRACKING
    # ============================================================

    static_start_frame = None

    static_end_frame = None


    # ============================================================
    # FUNCTION TO CONVERT FRAME TO TIME
    # ============================================================

    def frame_to_time(frame_number):

        seconds = frame_number / fps

        minutes = int(seconds // 60)

        remaining_seconds = seconds % 60

        return f"{minutes:02d}:{remaining_seconds:06.3f}"


    # ============================================================
    # FUNCTION TO SAVE STATIC INTERVAL
    # ============================================================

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
            f"{start_time} → {end_time} | "
            f"Duration: {duration:.3f} sec"
        )


    # ============================================================
    # PROCESS VIDEO
    # ============================================================

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1


        # --------------------------------------------------------
        # GRAYSCALE
        # --------------------------------------------------------

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )


        # --------------------------------------------------------
        # FIRST FRAME
        # --------------------------------------------------------

        if previous_frame is None:

            out.write(frame)

            previous_frame = gray

            kept_frames += 1

            continue


        # --------------------------------------------------------
        # FRAME DIFFERENCE
        # --------------------------------------------------------

        difference = cv2.absdiff(
            previous_frame,
            gray
        )


        difference_score = difference.mean()


        # --------------------------------------------------------
        # MOTION MASK
        # --------------------------------------------------------

        _, motion_mask = cv2.threshold(
            difference,
            MOTION_PIXEL_THRESHOLD,
            255,
            cv2.THRESH_BINARY
        )


        # --------------------------------------------------------
        # MOTION PERCENTAGE
        # --------------------------------------------------------

        moving_pixels = cv2.countNonZero(
            motion_mask
        )

        total_pixels = (
            motion_mask.shape[0]
            *
            motion_mask.shape[1]
        )

        motion_percentage = (
            moving_pixels / total_pixels
        ) * 100


        # --------------------------------------------------------
        # DETERMINE STATIC / MOVING
        # --------------------------------------------------------

        low_difference = (
            difference_score
            <
            DIFFERENCE_THRESHOLD
        )

        no_significant_motion = (
            motion_percentage
            <
            MOTION_PERCENT_THRESHOLD
        )


        is_static = (
            low_difference
            and
            no_significant_motion
        )


        # ========================================================
        # STATIC FRAME
        # ========================================================

        if is_static:

            removed_frames += 1


            # Start a new static interval
            if static_start_frame is None:

                static_start_frame = frame_number


            # Extend current interval
            static_end_frame = frame_number


        # ========================================================
        # MOVING FRAME
        # ========================================================

        else:

            # If we were previously in a static interval,
            # save that complete interval now.

            if static_start_frame is not None:

                save_static_interval(
                    static_start_frame,
                    static_end_frame
                )

                static_start_frame = None

                static_end_frame = None


            # Keep the moving frame
            out.write(frame)

            kept_frames += 1


        # --------------------------------------------------------
        # UPDATE PREVIOUS FRAME
        # --------------------------------------------------------

        previous_frame = gray


    # ============================================================
    # SAVE FINAL STATIC INTERVAL
    # ============================================================

    if static_start_frame is not None:

        save_static_interval(
            static_start_frame,
            static_end_frame
        )


    # ============================================================
    # CLEANUP
    # ============================================================

    cap.release()

    out.release()

    log.close()


    # ============================================================
    # SUMMARY
    # ============================================================

    print()
    print("=" * 60)

    print("PROCESSING COMPLETE")

    print("=" * 60)

    print("Total Frames   :", frame_number)

    print("Kept Frames    :", kept_frames)

    print("Removed Frames :", removed_frames)

    print()

    print("Output Video:")
    print(output_video)

    print()

    print("Log File:")
    print(log_file)

    print("=" * 60)
if __name__ == "__main__":
    process_video()    