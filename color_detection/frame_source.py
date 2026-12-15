# Part of the color_detection package. Do not edit: thresholds and zones are tuned in
# config.json (real cell: config_real.json, written by setup_zones.py). See README.md.
"""Image sources for the color detector.

Every source exposes the same method, get_frame(), returning an
H x W x 3 uint8 NumPy array in RGB order. The rest of the code (detector and
inspection logic) never knows where the frame comes from.

Available now:
  SimCamera  - MuJoCo renderer on a scene camera (simulation).
  RealCamera - USB camera through OpenCV (stand camera of the lab cell).
"""
import sys


class SimCamera:
    """Renders the view of a MuJoCo camera (default: inspection_camera).

    Same renderer and resolution as run_sii_scene.py --snapshot, but the frame
    is returned in memory instead of being written to a file.
    Note: MuJoCo's default offscreen buffer is 640x480; larger sizes require
    <visual><global offwidth=... offheight=.../> in the scene XML.
    """

    def __init__(self, model, data, camera="inspection_camera",
                 width=640, height=480):
        import mujoco  # imported here so this module loads without MuJoCo
        self.data = data
        self.camera = camera
        self.renderer = mujoco.Renderer(model, height=height, width=width)

    def get_frame(self):
        self.renderer.update_scene(self.data, camera=self.camera)
        return self.renderer.render().copy()  # RGB, uint8, H x W x 3

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _backend():
    """OpenCV capture backend of this operating system."""
    import cv2
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW          # DirectShow (Windows)
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION   # macOS
    return cv2.CAP_ANY


class RealCamera:
    """USB camera (e.g. the Innomaker 1080p on the stand) through OpenCV.

    get_frame() returns RGB like SimCamera; get_bgr() returns the raw OpenCV
    frame (BGR) for drawing and saving. Raises RuntimeError if the camera
    cannot be opened or stops sending frames.
    """

    def __init__(self, index=1, width=1920, height=1080):
        import cv2
        self._cv2 = cv2
        self.cap = cv2.VideoCapture(index, _backend())
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index} cannot be opened (try list_cameras())")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def get_bgr(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("no frame from the camera")
        return frame

    def get_frame(self):
        return self._cv2.cvtColor(self.get_bgr(), self._cv2.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def list_cameras(max_index=5):
    """Print which camera indexes open and their default resolution."""
    import cv2
    for i in range(max_index):
        cap = cv2.VideoCapture(i, _backend())
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        print(f"camera {i}: " + (f"OK {frame.shape[1]}x{frame.shape[0]}" if ok else "not available"))
        cap.release()
