"""Capture one fresh-checkpoint rollout from the Gazebo GUI on WSLg/X11."""

import argparse
import ctypes as c
import ctypes.util
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np


class XImage(c.Structure):
    _fields_ = [
        ("width", c.c_int), ("height", c.c_int), ("xoffset", c.c_int),
        ("format", c.c_int), ("data", c.c_void_p), ("byte_order", c.c_int),
        ("bitmap_unit", c.c_int), ("bitmap_bit_order", c.c_int),
        ("bitmap_pad", c.c_int), ("depth", c.c_int), ("bytes_per_line", c.c_int),
        ("bits_per_pixel", c.c_int), ("red_mask", c.c_ulong),
        ("green_mask", c.c_ulong), ("blue_mask", c.c_ulong),
    ]


def gazebo_windows():
    tree = subprocess.check_output(["xwininfo", "-root", "-tree"], text=True, timeout=5)
    return {int(match, 16) for match in re.findall(r'^\s*(0x[\da-f]+) "Gazebo Sim[^"]*"', tree, re.M)}


def frame_from_window(x11, display, window, width, height):
    image = x11.XGetImage(display, window, 0, 0, width, height, c.c_ulong(-1), 2)
    if not image:
        raise RuntimeError("Could not read the Gazebo window")
    try:
        info = image.contents
        masks = (info.red_mask, info.green_mask, info.blue_mask)
        if (info.bits_per_pixel, info.byte_order) != (32, 0) or masks not in (
            (0, 0, 0), (0xFF0000, 0xFF00, 0xFF)
        ):
            raise RuntimeError("Expected a 32-bit BGRX X11 window")
        data = c.string_at(info.data, info.bytes_per_line * height)
        rows = np.frombuffer(data, dtype=np.uint8).reshape(height, info.bytes_per_line)
        pixels = rows[:, :width * 4].reshape(height, width, 4)
        return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
    finally:
        x11.XDestroyImage(image)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    existing = gazebo_windows()
    x11 = c.CDLL(ctypes.util.find_library("X11"))
    x11.XOpenDisplay.argtypes = [c.c_char_p]
    x11.XOpenDisplay.restype = c.c_void_p
    x11.XCloseDisplay.argtypes = [c.c_void_p]
    x11.XGetImage.argtypes = [c.c_void_p, c.c_ulong, c.c_int, c.c_int, c.c_uint,
                             c.c_uint, c.c_ulong, c.c_int]
    x11.XGetImage.restype = c.POINTER(XImage)
    x11.XDestroyImage.argtypes = [c.POINTER(XImage)]
    composite = c.CDLL("libXcomposite.so.1")
    composite.XCompositeRedirectWindow.argtypes = [c.c_void_p, c.c_ulong, c.c_int]
    composite.XCompositeNameWindowPixmap.argtypes = [c.c_void_p, c.c_ulong]
    composite.XCompositeNameWindowPixmap.restype = c.c_ulong
    display = x11.XOpenDisplay(None)
    if not display:
        raise RuntimeError("Could not open the WSLg X11 display")
    try:
        with tempfile.TemporaryDirectory(prefix="msml642_demo_") as tmp:
            recording = Path(tmp) / "demo.mp4"
            root = Path(__file__).resolve().parents[1]
            search_paths = [
                "rl_nav/worlds", "src/vrx/vrx_gz/models", "src/vrx/vrx_urdf/vrx_gazebo/models",
                "src/vrx/vrx_urdf", "install/wamv_description/share", "install/wamv_gazebo/share",
            ]
            resources = os.pathsep.join(str(root / path) for path in search_paths)
            if os.environ.get("GZ_SIM_RESOURCE_PATH"):
                resources += os.pathsep + os.environ["GZ_SIM_RESOURCE_PATH"]
            gui = subprocess.Popen(["gz", "sim", "-g"], start_new_session=True, env={
                **os.environ, "QT_QPA_PLATFORM": "xcb", "GZ_SIM_RESOURCE_PATH": resources,
            })
            try:
                deadline = time.monotonic() + 90
                while not (windows := gazebo_windows() - existing):
                    if gui.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("The Gazebo GUI window did not open")
                    time.sleep(1)
                window = max(windows)
                composite.XCompositeRedirectWindow(display, window, 0)
                time.sleep(5)
                pixmap = composite.XCompositeNameWindowPixmap(display, window)
                geometry = subprocess.check_output(["xwininfo", "-id", hex(window)], text=True, timeout=5)
                width = int(re.search(r"Width:\s*(\d+)", geometry)[1]) & ~1
                height = int(re.search(r"Height:\s*(\d+)", geometry)[1]) & ~1
                first_frame = frame_from_window(x11, display, pixmap, width, height)
                if first_frame.std() < 1:
                    raise RuntimeError("The Gazebo GUI returned a blank frame")
                writer = cv2.VideoWriter(str(recording), cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height))
                if not writer.isOpened():
                    raise RuntimeError("Could not open the MP4 encoder")
                writer.write(first_frame)
                try:
                    rollout = subprocess.Popen([
                        sys.executable, "-u", "-m", "rl_nav.eval_td3", "--controller", "td3",
                        "--seed", "42", "--episodes", "1", "--current-speed", "1.2", "--fixed-current",
                        "--model-dir", str(args.model_dir), "--output-dir", str(args.model_dir / "demo"),
                    ])
                    try:
                        while rollout.poll() is None:
                            started = time.monotonic()
                            writer.write(frame_from_window(x11, display, pixmap, width, height))
                            time.sleep(max(0.0, 0.1 - (time.monotonic() - started)))
                        if rollout.returncode:
                            raise RuntimeError(f"The GUI rollout exited with status {rollout.returncode}")
                    finally:
                        stop(rollout)
                finally:
                    writer.release()
                check = cv2.VideoCapture(str(recording))
                try:
                    if not check.read()[0] or check.get(cv2.CAP_PROP_FRAME_COUNT) < 2:
                        raise RuntimeError("Could not decode the recorded MP4")
                finally:
                    check.release()
                shutil.copy2(recording, args.model_dir / "demo" / "gazebo_td3.mp4")
            finally:
                # The gz dispatcher can leave its GUI child running after it exits.
                try:
                    os.killpg(gui.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                stop(gui)
    finally:
        x11.XCloseDisplay(display)


if __name__ == "__main__":
    main()
