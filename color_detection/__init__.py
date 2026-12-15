"""color_detection: color quality gate for the SO-101 cell (SII Lab 1, Scenario B).

Main entry point:
    from color_detection import QualityGate

Also available:
    detect, load_config   low-level detector (color_detector.py)
    run_cycle             full decision sequence (inspection_logic.py)
    SimCamera             MuJoCo camera frame source (needs mujoco only when used)
    RealCamera            USB camera frame source (OpenCV), list_cameras()
"""
from .color_detector import detect, load_config
from .frame_source import RealCamera, SimCamera, list_cameras
from .inspection_logic import run_cycle
from .quality_gate import QualityGate, merge_config

__all__ = ["QualityGate", "merge_config", "detect", "load_config", "run_cycle",
           "SimCamera", "RealCamera", "list_cameras"]
