"""
Phase 1 — Setup verification
Run this after: pip install -r requirements.txt
"""

def check_imports():
    results = []

    packages = [
        ("cv2", "opencv-python"),
        ("mediapipe", "mediapipe"),
        ("pygame", "pygame"),
        ("numpy", "numpy"),
        ("sklearn", "scikit-learn"),
        ("tensorflow", "tensorflow"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("joblib", "joblib"),
    ]

    for module, pip_name in packages:
        try:
            __import__(module)
            results.append((pip_name, True, ""))
        except ImportError as e:
            results.append((pip_name, False, str(e)))

    print("\n=== Air Drum — Dependency Check ===\n")
    all_ok = True
    for name, ok, err in results:
        status = "✓" if ok else "✗"
        print(f"  {status}  {name:<20} {'OK' if ok else f'MISSING — pip install {name}'}")
        if not ok:
            all_ok = False

    print()
    if all_ok:
        print("All dependencies installed. You're ready to go!\n")
    else:
        print("Fix missing packages above, then re-run this script.\n")

    # Check webcam
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("  ✓  Webcam detected and accessible")
            cap.release()
        else:
            print("  ✗  No webcam found — check camera connection")
    except Exception as e:
        print(f"  ✗  Webcam check failed: {e}")

    print()

if __name__ == "__main__":
    check_imports()
