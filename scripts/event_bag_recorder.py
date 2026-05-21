#!/usr/bin/env python3
"""Minimal event camera rosbag recorder with GUI and trajectory control."""

import rclpy
from rclpy.node import Node
from rclpy.serialization import serialize_message
from rclpy.executors import SingleThreadedExecutor
from rosbag2_py import SequentialWriter, StorageOptions, ConverterOptions, TopicMetadata

from geometry_msgs.msg import Pose, Point, Quaternion
from stonefish_ros2.msg import EventArray

import tkinter as tk
from tkinter import ttk
from tf_transformations import quaternion_from_euler
import threading
import time


class BagRecorder:
    def __init__(self, path: str, topic: str, msg_type_str: str):
        self.writer = SequentialWriter()
        self.writer.open(
            StorageOptions(uri=path, storage_id="sqlite3"),
            ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
        )
        self.writer.create_topic(
            TopicMetadata(
                id=0,
                name=topic,
                type=msg_type_str,
                serialization_format="cdr",
            )
        )
        self.topic = topic

    def write(self, msg):
        self.writer.write(self.topic, serialize_message(msg), self._now_ns())

    def close(self):
        del self.writer

    @staticmethod
    def _now_ns() -> int:
        return rclpy.clock.Clock().now().nanoseconds


class EventBagGUI(Node):
    def __init__(self):
        super().__init__("event_bag_gui")
        self.bag: BagRecorder | None = None
        self.recording = False
        self.event_count = 0

        self.target_pub = self.create_publisher(Pose, "/bluerov2/target_pose", 10)
        self.create_subscription(EventArray, "/bluerov2/event", self.event_callback, 10)
        self.get_logger().info("EventBagGUI initialized")

    def event_callback(self, msg: EventArray):
        if self.recording and self.bag:
            self.bag.write(msg)
            self.event_count += len(msg.events)

    def start_recording(self, path: str):
        if self.recording:
            self.get_logger().warn("Already recording")
            return
        self.bag = BagRecorder(path, "/bluerov2/event", "stonefish_ros2/msg/EventArray")
        self.recording = True
        self.event_count = 0
        self.get_logger().info(f"Recording started -> {path}")

    def stop_recording(self):
        if not self.recording:
            return
        self.recording = False
        if self.bag:
            self.bag.close()
            self.bag = None
        self.get_logger().info(f"Recording stopped. Total events: {self.event_count}")

    def send_target(self, x: float, y: float, z: float = 0.0,
                    roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0):
        pose = Pose()
        pose.position = Point(x=x, y=y, z=z)
        q = quaternion_from_euler(roll, pitch, yaw)
        pose.orientation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])
        self.target_pub.publish(pose)
        self.get_logger().info(f"Target: x={x:.1f} y={y:.1f} z={z:.1f} yaw={yaw:.1f}")

    def execute_trajectory(self):
        self.get_logger().info("=== Trajectory: forward 10m, then right 5m ===")
        waypoints = [
            (0.0, 0.0, -1.0, 0.0),
            (10.0, 0.0, -1.0, 0.0),
            (10.0, 5.0, -1.0, 0.0),
        ]
        for i, (x, y, z, yaw) in enumerate(waypoints):
            self.send_target(x, y, z, yaw=yaw)
            if i == 0:
                time.sleep(5.0)   # settle at start
            else:
                time.sleep(15.0)  # travel time
        self.get_logger().info("=== Trajectory complete ===")


def build_gui(node: EventBagGUI):
    root = tk.Tk()
    root.title("Event Camera Bag Recorder")
    root.geometry("400x280")
    root.resizable(False, False)

    frm = ttk.Frame(root, padding=15)
    frm.pack(fill="both", expand=True)

    # --- Status ---
    sf = ttk.LabelFrame(frm, text="Status", padding=5)
    sf.pack(fill="x", pady=(0, 8))

    status_var = tk.StringVar(value="Idle")
    ttk.Label(sf, textvariable=status_var, font=("", 11, "bold")).pack(anchor="w")
    event_var = tk.StringVar(value="Events: 0")
    ttk.Label(sf, textvariable=event_var).pack(anchor="w")

    # --- Controls ---
    cf = ttk.LabelFrame(frm, text="Controls", padding=5)
    cf.pack(fill="x", pady=(0, 8))

    path_var = tk.StringVar(value="/tmp/event_bag")
    pr = ttk.Frame(cf)
    pr.pack(fill="x", pady=(0, 5))
    ttk.Label(pr, text="Bag:").pack(side="left")
    ttk.Entry(pr, textvariable=path_var, width=28).pack(side="left", padx=(5, 0))

    br = ttk.Frame(cf)
    br.pack(fill="x")

    def start():
        node.start_recording(path_var.get())

    def stop():
        node.stop_recording()

    def traj():
        threading.Thread(target=node.execute_trajectory, daemon=True).start()

    ttk.Button(br, text="Rec", command=start, width=6).pack(side="left", padx=2)
    ttk.Button(br, text="Stop", command=stop, width=6).pack(side="left", padx=2)
    ttk.Button(br, text="Traj: Fwd10+Right5", command=traj).pack(side="left", padx=2)

    # --- Manual target ---
    mf = ttk.LabelFrame(frm, text="Manual Target", padding=5)
    mf.pack(fill="x")

    r1 = ttk.Frame(mf)
    r1.pack(fill="x")
    ttk.Label(r1, text="X:").pack(side="left")
    x_var = tk.StringVar(value="0.0")
    ttk.Entry(r1, textvariable=x_var, width=6).pack(side="left", padx=2)
    ttk.Label(r1, text="Y:").pack(side="left")
    y_var = tk.StringVar(value="0.0")
    ttk.Entry(r1, textvariable=y_var, width=6).pack(side="left", padx=2)
    ttk.Label(r1, text="Z:").pack(side="left")
    z_var = tk.StringVar(value="-1.0")
    ttk.Entry(r1, textvariable=z_var, width=6).pack(side="left", padx=2)
    ttk.Label(r1, text="Yaw:").pack(side="left")
    yaw_var = tk.StringVar(value="0.0")
    ttk.Entry(r1, textvariable=yaw_var, width=6).pack(side="left", padx=2)
    ttk.Button(r1, text="Go", width=4, command=lambda: node.send_target(
        float(x_var.get()), float(y_var.get()), float(z_var.get()),
        yaw=float(yaw_var.get()))).pack(side="left", padx=(5, 0))

    def update_status():
        if node.recording:
            status_var.set(f"Recording | Events: {node.event_count}")
        event_var.set(f"Events: {node.event_count}")
        root.after(200, update_status)

    root.protocol("WM_DELETE_WINDOW", lambda: (node.stop_recording(), root.destroy()))
    root.after(200, update_status)
    root.mainloop()


def main(args=None):
    rclpy.init(args=args)
    node = EventBagGUI()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()

    build_gui(node)

    executor.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
