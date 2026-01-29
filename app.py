import cv2
from ultralytics import YOLO

# -------------------------------------
# 1️⃣ Load trained YOLO model
# -------------------------------------
MODEL_PATH = r"C:\bag_counting\runs\freedomown_yolov84\weights\best.pt"
model = YOLO(MODEL_PATH)

# -------------------------------------
# 2️⃣ Input Video & Output Video
# -------------------------------------
VIDEO_PATH = r"C:\bag_counting\video\Reference_Solution.mp4"
OUTPUT_PATH = r"C:\bag_counting\output\Scenario1_output.mp4"

# Create output folder if not exists
import os
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# -------------------------------------
# 3️⃣ Bag Counting Logic
# -------------------------------------
def count_bags():
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("❌ Cannot open video:", VIDEO_PATH)
        return

    # Video info
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)

    # Output writer
    out = cv2.VideoWriter(
        OUTPUT_PATH,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    print(f"▶ Processing: {VIDEO_PATH}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, stream=True)

        bag_count = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])     # class
                conf = float(box.conf[0]) # confidence
                x1, y1, x2, y2 = box.xyxy[0]

                # If class ID is 0 -> bag (your dataset has only 1 class)
                if cls == 0:
                    bag_count += 1
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 255, 0), 2)
                    cv2.putText(frame, f"bag {conf:.2f}",
                                (int(x1), int(y1)-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 255, 0), 2)

        # Draw Bag count on frame
        cv2.putText(frame, f"Bag Count: {bag_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (0, 255, 255), 3)

        out.write(frame)
        cv2.imshow("Bag Counting - Scenario1", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"✅ Output saved at: {OUTPUT_PATH}")


# Run bag counter
if __name__ == "__main__":
    count_bags()
