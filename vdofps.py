import cv2
import os

# -----------------------------
# 1️⃣ Setup paths
# -----------------------------
video_dir = r"C:\bag_counting\video"          # Folder containing videos
output_base = r"C:\bag_counting\frames"       # Save extracted frames HERE
txt_output = r"C:\bag_counting\annotations"   # Save text files HERE

# Create folders if not exist
os.makedirs(output_base, exist_ok=True)
os.makedirs(txt_output, exist_ok=True)

# -----------------------------
# 2️⃣ Get all video files
# -----------------------------
video_files = [f for f in os.listdir(video_dir) if f.lower().endswith(('.mp4', '.avi', '.mov'))]

# -----------------------------
# 3️⃣ Process each video
# -----------------------------
for video_file in video_files:
    video_path = os.path.join(video_dir, video_file)
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30  # Default if FPS not detected

    # Extract 5 frames per second
    frame_interval = max(1, int(fps / 5))

    count = 0
    saved_count = 0

    print(f"\nProcessing: {video_file} (FPS: {fps:.2f})")

    # Create TXT file for this video
    txt_path = os.path.join(txt_output, f"{os.path.splitext(video_file)[0]}.txt")
    txt_file = open(txt_path, "w")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % frame_interval == 0:
            frame_name = f"{os.path.splitext(video_file)[0]}_frame_{saved_count:04d}.jpg"
            frame_path = os.path.join(output_base, frame_name)

            cv2.imwrite(frame_path, frame)

            # Write frame path to TXT
            txt_file.write(frame_path + "\n")

            saved_count += 1

        count += 1

    txt_file.close()
    cap.release()
    print(f"✅ {saved_count} frames saved from {video_file} in {output_base}")
    print(f"📄 TXT saved: {txt_path}")

print("\n🎉 Frame extraction complete for all videos!")
