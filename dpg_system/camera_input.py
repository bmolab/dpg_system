"""Camera listing and threaded capture on OpenCV.

No GUI code here: the cv_camera node (opencv_nodes.py) sits on top of this.

Cameras are listed by name through the cv2_enumerate_cameras package, which
asks the operating system rather than opening each device. Its indices are the
ones OpenCV uses for the same backend, so the backend is fixed per platform
here and used for both the listing and the opening. Without the package the
listing falls back to opening each index in turn, which gives numbers only.
"""
import platform
import threading
import time

import cv2

try:
    from cv2_enumerate_cameras import enumerate_cameras as _enumerate_cameras
except Exception:
    _enumerate_cameras = None

# DirectShow rather than Media Foundation on Windows: Media Foundation can take
# many seconds to open a camera.
BACKEND = {
    'Darwin': cv2.CAP_AVFOUNDATION,
    'Windows': cv2.CAP_DSHOW,
    'Linux': cv2.CAP_V4L2,
}.get(platform.system(), cv2.CAP_ANY)

FORMATS = ['default', 'MJPG', 'YUY2']


def can_list_by_name():
    return _enumerate_cameras is not None


def probe_cameras(max_cameras=10):
    """Find cameras by opening each index. Slow, and switches each one on."""
    found = []
    for index in range(max_cameras):
        cap = cv2.VideoCapture(index, BACKEND)
        if cap.isOpened():
            found.append((str(index), index))
        cap.release()
    return found


def list_cameras(probe=True):
    """[(name, index), ...] for the cameras present, in index order.

    Names are unique: a second camera of the same name gets ' (2)' and so on.
    With probe False the answer is empty when names cannot be had, rather
    than opening every camera to find out.
    """
    if _enumerate_cameras is not None:
        try:
            cameras = sorted(_enumerate_cameras(BACKEND), key=lambda c: c.index)
        except Exception as e:
            print(f'cv_camera: could not list cameras by name ({e})')
        else:
            found = []
            seen = {}
            for camera in cameras:
                name = str(camera.name) or str(camera.index)
                seen[name] = seen.get(name, 0) + 1
                if seen[name] > 1:
                    name = f'{name} ({seen[name]})'
                found.append((name, camera.index))
            return found
    return probe_cameras() if probe else []


def find_camera(source, cameras=None):
    """(name, index) for a source given as a name or a number, else None.

    An empty source means the first camera. A number is taken as an index and
    is not checked against the list, so it works without the listing package.
    """
    source = '' if source is None else str(source).strip()
    if source.isdigit():
        index = int(source)
        if cameras is None:
            cameras = list_cameras(probe=False)
        for name, camera_index in cameras:
            if camera_index == index:
                return name, index
        return source, index
    if cameras is None:
        cameras = list_cameras(probe=False)
    if source == '':
        return cameras[0] if cameras else ('0', 0)
    for name, index in cameras:
        if name == source:
            return name, index
    return None


class CameraStream:
    """One open camera, read on its own thread; holds only the newest frame.

    The thread opens the camera, reads, converts to RGB and lets go of the
    camera when it ends, so neither start() nor stop() makes the caller wait.
    Letting go of a camera takes a moment; 'after' is the stream being
    replaced, and this one's thread waits for it to finish before opening, so
    the two never hold the same camera at once.

    width, height and fps of 0 and a format of '' or 'default' leave the
    camera's own setting alone; what the camera actually gives is printed
    once the first frame arrives.
    """

    def __init__(self, index, name='', width=0, height=0, fps=0, pixel_format='', after=None):
        self.index = index
        self.name = name or str(index)
        self.width = int(width or 0)
        self.height = int(height or 0)
        self.fps = float(fps or 0)
        self.pixel_format = '' if pixel_format in (None, 'default') else str(pixel_format)
        self.failed = False
        self._after = after
        self._frame = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f'camera {self.name}')

    def start(self):
        self._thread.start()

    def stop(self):
        """Ask the thread to end. It releases the camera itself when it does."""
        self._stop.set()

    def wait(self, timeout=3.0):
        """Wait for the camera to be let go (from another thread)."""
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout)

    def alive(self):
        return self._thread.is_alive()

    def latest(self):
        """The newest frame if one has arrived since the last call, else None."""
        with self._lock:
            frame = self._frame
            self._frame = None
        return frame

    def _open(self):
        cap = cv2.VideoCapture(self.index, BACKEND)
        if not cap.isOpened():
            cap.release()
            return None
        # format first: on USB cameras it decides which sizes and rates exist
        if len(self.pixel_format) == 4:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.pixel_format))
        if self.width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps > 0:
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        # keep the driver from queueing old frames, where it lets us
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _report(self, cap, frame):
        height, width = frame.shape[:2]
        text = f'cv_camera: {self.name} {width}x{height}'
        rate = cap.get(cv2.CAP_PROP_FPS)
        if rate and rate > 1:
            text += f', camera reports {rate:g} fps'
        asked = []
        if (self.width > 0 and self.width != width) or (self.height > 0 and self.height != height):
            asked.append(f'{self.width}x{self.height}')
        if self.fps > 0 and rate and abs(rate - self.fps) > 0.5:
            asked.append(f'{self.fps:g} fps')
        if asked:
            text += ' (asked for ' + ', '.join(asked) + ')'
        print(text)

    def _run(self):
        cap = None
        try:
            if self._after is not None:
                self._after.wait()
                self._after = None
            if self._stop.is_set():
                return
            cap = self._open()
            if cap is None:
                self.failed = True
                if not self._stop.is_set():
                    print(f'cv_camera: cannot open {self.name}')
                return
            reported = False
            last_good = time.time()
            while not self._stop.is_set():
                ok, frame = cap.read()
                if self._stop.is_set():
                    break
                if not ok or frame is None:
                    if time.time() - last_good > 3.0:
                        self.failed = True
                        print(f'cv_camera: {self.name} stopped sending frames')
                        break
                    time.sleep(0.01)
                    continue
                last_good = time.time()
                if frame.ndim == 3 and frame.shape[2] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                with self._lock:
                    self._frame = frame
                if not reported:
                    reported = True
                    self._report(cap, frame)
        except cv2.error as e:
            self.failed = True
            print(f'cv_camera: capture error on {self.name} ({e})')
        finally:
            if cap is not None:
                try:
                    cap.release()
                except cv2.error:
                    pass
