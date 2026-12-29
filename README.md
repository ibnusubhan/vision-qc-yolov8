# Vision QC Inspection (YOLOv8)

Aplikasi prototipe Quality Control berbasis Computer Vision menggunakan Python (Flask), OpenCV, dan YOLOv8 untuk mendeteksi komponen pada area ROI (*Region of Interest*).

## Fitur Utama
- Streaming & capture kamera (`camera_driver.py`)
- Konfigurasi area deteksi ROI (`roi_config.json`)
- Pencatatan hasil inspeksi ke database (`database.py`)
- Web dashboard monitoring (`app.py`, `templates/`, `static/`)
