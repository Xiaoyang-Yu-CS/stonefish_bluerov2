#!/usr/bin/env python3
"""
Importable module for stereo CameraInfo correction and rosbag recording.

Usage as library:
    from stereo_recorder import CameraInfoRelay, start_recording, stop_recording

Usage standalone:
    ros2 run stonefish_bluerov2 stereo_recorder --ros-args \
        -p vehicle_name:=bluerov2 -p output_dir:=/home/era/bags
"""

import subprocess
import signal
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
import tf2_ros
import numpy as np

SUFFIX = "_fixed"


class CameraInfoRelay(Node):
    def __init__(self, vehicle="bluerov2", baseline_override=-1.0):
        super().__init__("camera_info_relay")

        self.left_frame = f"{vehicle}/stereo_left"
        self.right_frame = f"{vehicle}/stereo_right"
        self._baseline_override = baseline_override
        self._baseline = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.left_pub = self.create_publisher(
            CameraInfo, f"/{vehicle}/stereo/left/camera_info{SUFFIX}", 10
        )
        self.right_pub = self.create_publisher(
            CameraInfo, f"/{vehicle}/stereo/right/camera_info{SUFFIX}", 10
        )
        self.create_subscription(
            CameraInfo, f"/{vehicle}/stereo/left/camera_info", self._left_cb, 10
        )
        self.create_subscription(
            CameraInfo, f"/{vehicle}/stereo/right/camera_info", self._right_cb, 10
        )

    def _get_baseline(self) -> float:
        if self._baseline_override > 0:
            return self._baseline_override
        if self._baseline is not None:
            return self._baseline
        try:
            t = self.tf_buffer.lookup_transform(
                self.left_frame, self.right_frame, rclpy.time.Time()
            )
            self._baseline = np.sqrt(
                t.transform.translation.x ** 2
                + t.transform.translation.y ** 2
                + t.transform.translation.z ** 2
            )
            self.get_logger().info(f"Baseline from TF: {self._baseline:.4f} m")
            return self._baseline
        except Exception as e:
            self._baseline = 0.122
            self.get_logger().warn(f"TF fallback {self._baseline} m ({e})")
            return self._baseline

    def _left_cb(self, msg: CameraInfo):
        self.left_pub.publish(msg)

    def _right_cb(self, msg: CameraInfo):
        msg.p[3] = -msg.p[0] * self._get_baseline()
        self.right_pub.publish(msg)

    def spin_once(self):
        rclpy.spin_once(self, timeout_sec=0.01)


def topic_list(vehicle: str) -> list:
    v = vehicle
    return [
        f"/{v}/stereo/left",
        f"/{v}/stereo/left/camera_info{SUFFIX}",
        f"/{v}/stereo/right",
        f"/{v}/stereo/right/camera_info{SUFFIX}",
        f"/{v}/imu",
        f"/{v}/odometry",
        f"/{v}/pressure",
        "/tf",
    ]


def start_recording(vehicle: str, output_dir: str) -> subprocess.Popen:
    topics = topic_list(vehicle)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = str(Path(output_dir) / f"{vehicle}_stereo_{ts}")
    cmd = [
        "ros2", "bag", "record",
        "-o", out_path,
        "-s", "mcap",
        "--use-sim-time",
    ] + topics
    print(f"Recording → {out_path}")
    for t in topics:
        print(f"  {t}")
    proc = subprocess.Popen(cmd)
    return proc, out_path


def stop_recording(proc: subprocess.Popen, out_path: str):
    proc.send_signal(signal.SIGINT)
    ret = proc.wait()
    if ret in (0, -signal.SIGINT.value):
        print(f"\nBag saved: {out_path}")
    else:
        print(f"\nRecorder error {ret}")
    return ret


def main():
    rclpy.init()
    node = Node("stereo_recorder", allow_undeclared_parameters=True)
    node.declare_parameter("vehicle_name", "bluerov2")
    node.declare_parameter("output_dir", str(Path.home() / "bags"))
    node.declare_parameter("baseline", -1.0)
    vehicle = node.get_parameter("vehicle_name").value
    output_dir = node.get_parameter("output_dir").value
    baseline = node.get_parameter("baseline").value
    node.destroy_node()

    relay = CameraInfoRelay(vehicle, baseline)
    proc, out_path = start_recording(vehicle, output_dir)

    def handler(sig, frame):
        proc.send_signal(signal.SIGINT)
    signal.signal(signal.SIGINT, handler)

    while proc.poll() is None:
        relay.spin_once()
    stop_recording(proc, out_path)
    relay.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
