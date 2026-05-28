#!/usr/bin/env python3
"""
One-shot survey: lawn-mower trajectory + stereo recording.

Usage:
  ros2 run stonefish_bluerov2 trajectory_generator.py --ros-args \
    -p output_dir:=/mnt/bags \
    -p z:=4.0 -p speed:=0.3 -p area:=6.0 -p spacing:=2.0 -p hold_time:=1.0
"""

import math
import queue
import random
import threading
import time
from pathlib import Path
import sys

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.serialization import serialize_message
from geometry_msgs.msg import Pose, Point, Quaternion, Vector3
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu
from stonefish_ros2.srv import Respawn
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage
from tf_transformations import quaternion_from_euler
from std_srvs.srv import Trigger
import tf2_ros
import numpy as np
from scipy.interpolate import splprep, splev
import cv2

from rosbag2_py import SequentialWriter, StorageOptions, ConverterOptions, TopicMetadata

SUFFIX = "_fixed"


def rgb_to_gray_davis(rgb_data, width, height):
    """
    Convert RGB to grayscale matching real DAVIS346 APS output.

    DAVIS346 uses standard grayscale sensor with BT.601 luminance conversion,
    NO gain/gamma post-processing. This matches AquaticVision benchmark.

    Args:
        rgb_data: flat uint8 array (width * height * 3), RGB order
        width, height: image dimensions

    Returns:
        mono8 numpy array (height, width)
    """
    img_rgb = np.frombuffer(rgb_data, dtype=np.uint8).reshape(height, width, 3)
    # Standard BT.601: Y = 0.299*R + 0.587*G + 0.114*B
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return gray


def generate_lawnmower_corners(area, spacing, z):
    """Generate lawn-mower corner waypoints (zigzag rows across the area)."""
    half = area / 2.0
    wps = []
    at_top = True
    x = -half
    wps.append((x, half, z))

    while True:
        nx = x + spacing
        if nx > half - 0.01:
            nx = half
        y = half if at_top else -half
        wps.append((nx, y, z))
        if nx >= half - 0.01:
            break
        wps.append((nx, -y, z))
        at_top = not at_top
        x = nx

    return wps


def generate_smooth_lawnmower(area, spacing, z, num_points=300, smoothing=0.01):
    """Generate B-spline smoothed lawn-mower waypoints."""
    corners = generate_lawnmower_corners(area, spacing, z)
    pts = np.array([(wp[0], wp[1]) for wp in corners]).T

    tck, u = splprep(pts, s=smoothing, k=3)
    u_new = np.linspace(0, 1, num_points)
    x_smooth, y_smooth = splev(u_new, tck)

    return [(float(x), float(y), z) for x, y in zip(x_smooth, y_smooth)]


class SurveyRunner(Node):
    def __init__(self):
        super().__init__("survey_runner", allow_undeclared_parameters=True)

        self.declare_parameter("vehicle_name", "bluerov2")
        self.declare_parameter("output_dir", "/mnt/bags")
        self.declare_parameter("baseline", -1.0)
        self.declare_parameter("z", 1.0)
        self.declare_parameter("speed", 0.40)
        self.declare_parameter("area", 8.0)
        self.declare_parameter("spacing", 3.0)
        self.declare_parameter("hold_time", 1.0)

        v = self.get_parameter("vehicle_name").value
        self.z = self.get_parameter("z").value
        self.speed = self.get_parameter("speed").value
        self.area = self.get_parameter("area").value
        self.spacing = self.get_parameter("spacing").value
        self.hold_time = self.get_parameter("hold_time").value
        output_dir = self.get_parameter("output_dir").value
        baseline_override = self.get_parameter("baseline").value

        # --- trajectory publisher ---
        self.target_pub = self.create_publisher(Pose, f"/{v}/target_pose", 10)

        # --- camera_info relay ---
        self._baseline_override = baseline_override
        self._baseline = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.left_ci_pub = self.create_publisher(
            CameraInfo, f"/{v}/stereo/left/camera_info{SUFFIX}", 10)
        self.right_ci_pub = self.create_publisher(
            CameraInfo, f"/{v}/stereo/right/camera_info{SUFFIX}", 10)
        self.create_subscription(
            CameraInfo, f"/{v}/stereo/left/camera_info", self._left_ci_cb, 10)
        self.create_subscription(
            CameraInfo, f"/{v}/stereo/right/camera_info", self._right_ci_cb, 10)

        # --- current disturbance ---
        self.declare_parameter("current_amp_xy", 0.20)
        self.declare_parameter("current_amp_z", 0.08)
        self.declare_parameter("current_period_xy", 15.0)
        self.declare_parameter("current_period_z", 25.0)
        self.declare_parameter("current_ramp_time", 3.0)
        self.declare_parameter("current_seed", 0)

        self._current_amp_xy = self.get_parameter("current_amp_xy").value
        self._current_amp_z = self.get_parameter("current_amp_z").value
        self._current_period_xy = self.get_parameter("current_period_xy").value
        self._current_period_z = self.get_parameter("current_period_z").value
        self._current_ramp_time = self.get_parameter("current_ramp_time").value
        seed = self.get_parameter("current_seed").value
        if seed == 0:
            seed = random.randint(0, 99999)
        random.seed(seed)
        self._current_phase = [random.random() * 2 * math.pi for _ in range(3)]

        self.current_pub = self.create_publisher(Vector3, "/current/setpoint", 10)
        self._current_thread = None
        self._current_running = False
        self._current_t0 = None

        self._respawn_cli = self.create_client(Respawn, "/stonefish_ros2/respawn_robot")
        self._enable_current_cli = self.create_client(Trigger, "/stonefish_ros2/enable_currents")
        self._disable_current_cli = self.create_client(Trigger, "/stonefish_ros2/disable_currents")

        # --- rosbag2 writer (in-process, no DDS hop) ---
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.bag_path = str(Path(output_dir) / f"{v}_stereo_{ts}")
        self._setup_bag_writer(v)

        # --- image subscriptions (RELIABLE, convert RGB→Gray, write to bag) ---
        self._img_count = {'left': 0, 'right': 0}
        self._img_count_lock = threading.Lock()
        self._last_rate_log = time.time()

        def _left_cb(msg):
            with self._img_count_lock:
                self._img_count['left'] += 1
            # Convert RGB to DAVIS346-standard grayscale
            gray = rgb_to_gray_davis(msg.data, msg.width, msg.height)
            gray_msg = Image()
            gray_msg.header = msg.header
            gray_msg.height = msg.height
            gray_msg.width = msg.width
            gray_msg.encoding = 'mono8'
            gray_msg.is_bigendian = msg.is_bigendian
            gray_msg.step = msg.width
            gray_msg.data = gray.tobytes()
            self._enqueue(f"/{v}/stereo/left/image_raw", gray_msg)

        def _right_cb(msg):
            with self._img_count_lock:
                self._img_count['right'] += 1
            # Convert RGB to DAVIS346-standard grayscale
            gray = rgb_to_gray_davis(msg.data, msg.width, msg.height)
            gray_msg = Image()
            gray_msg.header = msg.header
            gray_msg.height = msg.height
            gray_msg.width = msg.width
            gray_msg.encoding = 'mono8'
            gray_msg.is_bigendian = msg.is_bigendian
            gray_msg.step = msg.width
            gray_msg.data = gray.tobytes()
            self._enqueue(f"/{v}/stereo/right/image_raw", gray_msg)

        reliable = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(
            Image, f"/{v}/stereo/left/image_color",
            _left_cb, reliable)
        self.create_subscription(
            Image, f"/{v}/stereo/right/image_color",
            _right_cb, reliable)

        # Diagnostic: log callback rate every 5s
        self._diag_timer = self.create_timer(5.0, self._diag_log)

        # --- other sensor subscriptions (RELIABLE, write to bag) ---
        self.create_subscription(
            Imu, f"/{v}/imu",
            lambda msg: self._enqueue(f"/{v}/imu", msg), 10)
        self.create_subscription(
            Odometry, f"/{v}/odometry",
            lambda msg: self._enqueue(f"/{v}/odometry", msg), 10)
        self.create_subscription(
            TFMessage, "/tf",
            lambda msg: self._enqueue("/tf", msg), 100)

        # --- writer thread (recording gated) ---
        self._recording = False
        self._msg_queue = queue.Queue(maxsize=10000)
        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._writer_thread.start()

        # --- trajectory ---
        self.waypoints = generate_smooth_lawnmower(self.area, self.spacing, self.z,
                                                    num_points=300, smoothing=0.01)
        total_dist = sum(
            math.sqrt(
                (self.waypoints[i+1][0] - self.waypoints[i][0])**2 +
                (self.waypoints[i+1][1] - self.waypoints[i][1])**2
            )
            for i in range(len(self.waypoints) - 1)
        )
        self.est_duration = total_dist / self.speed
        self.get_logger().info(
            f"Recording → {self.bag_path}"
        )
        self.get_logger().info(
            f"Trajectory: {len(self.waypoints)} B-spline WPs, {total_dist:.1f}m, ~{self.est_duration:.0f}s"
        )

    # ---- bag writer ----

    def _setup_bag_writer(self, v):
        storage = StorageOptions(uri=self.bag_path, storage_id='mcap')
        conv = ConverterOptions(
            input_serialization_format='cdr',
            output_serialization_format='cdr'
        )
        self._bag_writer = SequentialWriter()
        self._bag_writer.open(storage, conv)

        topic_types = [
            (f"/{v}/stereo/left/image_raw", 'sensor_msgs/msg/Image'),
            (f"/{v}/stereo/right/image_raw", 'sensor_msgs/msg/Image'),
            (f"/{v}/stereo/left/camera_info{SUFFIX}", 'sensor_msgs/msg/CameraInfo'),
            (f"/{v}/stereo/right/camera_info{SUFFIX}", 'sensor_msgs/msg/CameraInfo'),
            (f"/{v}/imu", 'sensor_msgs/msg/Imu'),
            (f"/{v}/odometry", 'nav_msgs/msg/Odometry'),
            ('/tf', 'tf2_msgs/msg/TFMessage'),
        ]
        for topic_id, (topic_name, topic_type) in enumerate(topic_types):
            self._bag_writer.create_topic(TopicMetadata(
                id=topic_id, name=topic_name, type=topic_type,
                serialization_format='cdr'))

    def _enqueue(self, topic, msg):
        if not self._recording:
            return
        try:
            data = serialize_message(msg)
            ts = self.get_clock().now().nanoseconds
            self._msg_queue.put_nowait((topic, data, ts))
        except queue.Full:
            self.get_logger().warn(f"Queue full, dropping {topic}", throttle_duration_sec=5.0)
        except Exception as e:
            self.get_logger().error(f"Serialize/enqueue error for {topic}: {e}", throttle_duration_sec=5.0)

    def _diag_log(self):
        with self._img_count_lock:
            left = self._img_count['left']
            right = self._img_count['right']
        elapsed = time.time() - self._last_rate_log
        self._last_rate_log = time.time()
        self.get_logger().info(f"[RATE] L={left} R={right} "
                               f"(L: {left/elapsed:.1f}Hz R: {right/elapsed:.1f}Hz)")

    def _writer_loop(self):
        while rclpy.ok():
            try:
                topic, data, ts = self._msg_queue.get(timeout=0.5)
                self._bag_writer.write(topic, data, ts)
            except queue.Empty:
                continue
            except Exception as e:
                self.get_logger().error(f"Bag write error: {e}")

    # ---- camera_info relay ----

    def _get_baseline(self):
        if self._baseline_override > 0:
            return self._baseline_override
        if self._baseline is not None:
            return self._baseline
        try:
            t = self.tf_buffer.lookup_transform(
                f"{self.get_parameter('vehicle_name').value}/stereo_left",
                f"{self.get_parameter('vehicle_name').value}/stereo_right",
                rclpy.time.Time())
            self._baseline = np.sqrt(t.transform.translation.x**2 +
                                     t.transform.translation.y**2 +
                                     t.transform.translation.z**2)
            self.get_logger().info(f"Baseline from TF: {self._baseline:.4f} m")
            return self._baseline
        except Exception as e:
            self._baseline = 0.122
            self.get_logger().warn(f"TF fallback {self._baseline} m ({e})")
            return self._baseline

    def _left_ci_cb(self, msg):
        self.left_ci_pub.publish(msg)
        self._enqueue(f"/{self.get_parameter('vehicle_name').value}/stereo/left/camera_info{SUFFIX}", msg)

    def _right_ci_cb(self, msg):
        msg.p[3] = -msg.p[0] * self._get_baseline()
        self.right_ci_pub.publish(msg)
        self._enqueue(f"/{self.get_parameter('vehicle_name').value}/stereo/right/camera_info{SUFFIX}", msg)

    # ---- current disturbance ----

    def _start_current_disturbance(self):
        if self._enable_current_cli.wait_for_service(timeout_sec=3.0):
            req = Trigger.Request()
            self._enable_current_cli.call_async(req)
            self.get_logger().info("Called enable_currents (async)")

        self._current_t0 = time.time()
        self._current_running = True
        self._current_thread = threading.Thread(target=self._current_loop, daemon=True)
        self._current_thread.start()

    def _stop_current_disturbance(self):
        self._current_running = False
        if hasattr(self, '_current_thread') and self._current_thread is not None:
            self._current_thread.join(timeout=2.0)
            self._current_thread = None
        self.current_pub.publish(Vector3())
        if self._disable_current_cli.wait_for_service(timeout_sec=3.0):
            req = Trigger.Request()
            self._disable_current_cli.call_async(req)
            self.get_logger().info("Called disable_currents (async)")
        self.get_logger().info("Current disturbance stopped.")

    def _current_loop(self):
        while self._current_running:
            t = time.time() - self._current_t0
            amp_xy, amp_z = self._current_amp_xy, self._current_amp_z
            T_xy, T_z = self._current_period_xy, self._current_period_z
            ramp = self._current_ramp_time
            px, py, pz = self._current_phase

            envelope = min(t / ramp, 1.0) if ramp > 0 else 1.0

            msg = Vector3()
            msg.x = envelope * amp_xy * math.sin(2 * math.pi * t / T_xy + px)
            msg.y = envelope * amp_xy * math.cos(2 * math.pi * t / T_xy * 1.3 + py)
            msg.z = envelope * amp_z * math.sin(2 * math.pi * t / T_z + pz)
            self.current_pub.publish(msg)
            time.sleep(0.1)

    # ---- trajectory ----

    def send_target(self, x, y, z, yaw=0.0):
        pose = Pose()
        pose.position = Point(x=x, y=y, z=z)
        q = quaternion_from_euler(0.0, 0.0, yaw)
        pose.orientation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])
        self.target_pub.publish(pose)
        self.get_logger().info(f"WP → ({x:.1f}, {y:.1f}, {z:.1f}) yaw={math.degrees(yaw):.0f}°")

    def run_trajectory(self):
        x0, y0, z0 = self.waypoints[0]

        # Respawn at first waypoint
        v = self.get_parameter("vehicle_name").value
        if self._respawn_cli.wait_for_service(timeout_sec=3.0):
            req = Respawn.Request()
            req.name = v
            req.origin.position.x = x0
            req.origin.position.y = y0
            req.origin.position.z = z0
            req.origin.orientation.w = 1.0
            self._respawn_cli.call_async(req)
            self.get_logger().info(f"Respawned {v} at ({x0:.1f}, {y0:.1f}, {z0:.1f})")
        else:
            self.get_logger().warn("respawn_robot service not available")
        time.sleep(1.0)

        # Start recording + survey
        self.send_target(x0, y0, z0)
        self._recording = True
        self._last_rate_log = time.time()
        self._start_current_disturbance()
        self.get_logger().info("Recording started.")

        for i in range(1, len(self.waypoints)):
            x, y, z = self.waypoints[i]
            px, py, _ = self.waypoints[i - 1]
            yaw = math.atan2(y - py, x - px)
            self.send_target(x, y, z, yaw)

            dist = math.sqrt((x - px)**2 + (y - py)**2)
            time.sleep(dist / self.speed)

        self.get_logger().info("Trajectory complete.")
        self._stop_current_disturbance()
        self.get_logger().info(f"Queued {self._msg_queue.qsize()} messages, waiting for flush...")
        for _ in range(100):
            if self._msg_queue.empty():
                break
            time.sleep(0.1)
        self._bag_writer.close()
        self.get_logger().info(f"Done. Bag: {self.bag_path}")
        print(f"\nBag saved: {self.bag_path}")

    def shutdown(self):
        self._stop_current_disturbance()
        if hasattr(self, '_bag_writer'):
            self._bag_writer.close()


def main():
    rclpy.init(args=sys.argv)
    node = SurveyRunner()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()

    try:
        node.run_trajectory()
    except KeyboardInterrupt:
        node.shutdown()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
