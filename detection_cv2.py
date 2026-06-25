import os
import cv2
from ultralytics import YOLO

# Load model YOLOv8
# Pakai path absolut relatif terhadap lokasi file script,
# supaya tidak bergantung folder kerja (current working directory).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(BASE_DIR, "best.pt")

if not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError(
        f"best.pt tidak ditemukan: {WEIGHTS_PATH}\n"
        f"Pastikan best.pt ada di folder yang sama dengan detection_cv2.py"
    )

model = YOLO(WEIGHTS_PATH)


# Buka webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Deteksi objek
    results = model(frame)

    # Visualisasi hasil
    annotated_frame = results[0].plot()

    # Tampilkan hasil
    cv2.imshow("Deteksi Objek YOLOv8", annotated_frame)

    # Tekan Q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()