# camera.py
import cv2
import threading
import time

class VideoCaptureAsync:
    """
    Threaded capture wrapper supporting device indices and network URLs.
    """
    def __init__(self, src=0, width=None, height=None):
        self.src = src
        self.capture = None
        self.width = width
        self.height = height
        self.running = False
        self.thread = None
        self.frame = None
        self.ret = False
        self.lock = threading.Lock()

    def _open(self):
        # Try FFMPEG backend (helps with many RTSP sources)
        try:
            self.capture = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
            if not self.capture.isOpened():
                self.capture = cv2.VideoCapture(self.src)
        except Exception:
            self.capture = cv2.VideoCapture(self.src)

        if self.width:
            try:
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
            except Exception:
                pass
        if self.height:
            try:
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))
            except Exception:
                pass

    def start(self):
        if self.running:
            return
        self._open()
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        # wait briefly for first frame
        retries = 0
        while self.frame is None and retries < 20:
            time.sleep(0.05)
            retries += 1

    def _update(self):
        while self.running:
            if not self.capture or not self.capture.isOpened():
                time.sleep(0.1)
                continue
            ret, frame = self.capture.read()
            with self.lock:
                self.ret = ret
                if ret:
                    self.frame = frame.copy()
            if not ret:
                time.sleep(0.1)

    def read(self):
        with self.lock:
            return self.ret, None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        try:
            if self.capture:
                self.capture.release()
        except Exception:
            pass

    def __del__(self):
        self.stop()