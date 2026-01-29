from ultralytics import YOLO

def main():
    # -----------------------------
    # 1️⃣ Set dataset and model paths
    # -----------------------------
    DATA_YAML = r"C:\bag_counting\freedomown\data.yaml"  # Path to your dataset YAML
    MODEL = r"C:\bag_counting\models\yolov8s.pt"         # Download fresh model here!

    # -----------------------------
    # 2️⃣ Load YOLO model
    # -----------------------------
    try:
        model = YOLO(MODEL)  # Load model from file
    except Exception as e:
        print("❌ ERROR: Could not load YOLO model.")
        print("🔍 Reason:", e)
        print("\n➡ Make sure yolov8s.pt is not corrupted and the path is correct.\n")
        return

    # -----------------------------
    # 3️⃣ Start training
    # -----------------------------
    results = model.train(
        data=DATA_YAML,                      # dataset yaml
        epochs=30,                           # training epochs
        imgsz=640,                           # image size
        batch=4,                             # batch size
        device=0,                            # GPU = 0
        name="freedomown_yolov8",           # run folder name
        project=r"C:\bag_counting\runs",    # output directory
        pretrained=True,                     # use pretrained weights
        workers=0,                           # ⚠ Windows requirement
        patience=30,                         # early stopping
        verbose=True,
        plots=True
    )

    print("✅ Training complete!")

# -----------------------------
# Windows safe entry point
# -----------------------------
if __name__ == "__main__":
    main()
