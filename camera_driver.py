import cv2
import numpy as np
import urllib.request


class IndustrialCamera:
    def __init__(self, mode="PHONE_HTTP", source="http://192.168.137.254:8080/shot.jpg"):
        self.mode = mode
        self.source = source
        self.cap = None

        if self.mode == "CCTV_RTSP":
            self.cap = cv2.VideoCapture(self.source)
        elif self.mode == "WEBCAM":
            self.cap = cv2.VideoCapture(int(self.source))

    def capture_frame(self):
        if self.mode == "PHONE_HTTP":
            req = urllib.request.urlopen(self.source, timeout=5)
            arr = np.asarray(bytearray(req.read()), dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return frame

        elif self.mode in ["CCTV_RTSP", "WEBCAM"]:
            if self.mode == "CCTV_RTSP":
                for _ in range(4):
                    self.cap.grab()
            ret, frame = self.cap.read()
            return frame if ret else None

        elif self.mode == "HIKROBOT":
            raise NotImplementedError("Mode HIKROBOT siap dihubungkan ke MvCamera SDK")
