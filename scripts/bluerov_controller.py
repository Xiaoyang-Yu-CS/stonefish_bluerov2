#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import numpy as np
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose
from std_msgs.msg import Float64MultiArray
from tf_transformations import euler_from_quaternion, quaternion_matrix


class BlueROV2SixDOFController(Node):
    def __init__(self):
        super().__init__('bluerov2_sixdof_controller')

        # PID参数
        self.kp_xyz = np.array([5.0, 5.0, 0.3])
        self.ki_xyz = np.array([0.0, 0.0, 0.0])
        self.kd_xyz = np.array([4.0, 4.0, 1.0])
        self.kp_rpy = np.array([1.0, 0.1, 1.0])
        self.ki_rpy = np.array([0.5, 0.3, 0.001])
        self.kd_rpy = np.array([0.0, 0.01, 0.0])

        self.max_xyz_integral = np.array([0.3, 0.2, 0.1])

        # 状态变量
        self.current_xyz = np.zeros(3)
        self.current_rpy = np.zeros(3)
        self.prev_error_xyz = np.zeros(3)
        self.prev_error_rpy = np.zeros(3)
        self.integral_xyz = np.zeros(3)
        self.integral_rpy = np.zeros(3)
        self.last_time = self.get_clock().now()

        self.target_xyz = np.zeros(3)
        self.target_rpy = np.zeros(3)
        self.target_set = False

        # 订阅与发布（ROS2）
        self.create_subscription(Odometry, '/bluerov2/odometry', self.odom_callback, 10)
        self.create_subscription(Pose, '/bluerov2/target_pose', self.target_callback, 10)
        self.pub_pwm = self.create_publisher(Float64MultiArray, '/bluerov2/setpoint/pwm', 10)

        # 定时器替代 rospy.Rate，10Hz
        self.create_timer(0.1, self.timer_callback)

    def odom_callback(self, msg):
        self.current_xyz[0] = msg.pose.pose.position.x
        self.current_xyz[1] = msg.pose.pose.position.y
        self.current_xyz[2] = msg.pose.pose.position.z
        self.current_orientation = msg.pose.pose.orientation
        orientation_list = [self.current_orientation.x, self.current_orientation.y, self.current_orientation.z, self.current_orientation.w]
        roll, pitch, yaw = euler_from_quaternion(orientation_list)
        self.current_rpy[:] = [roll, pitch, yaw]
        # self.get_logger().info(f"Current state: x={self.current_xyz[0]:.2f}, y={self.current_xyz[1]:.2f}, z={self.current_xyz[2]:.2f}, rpy=({roll:.2f},{pitch:.2f},{yaw:.2f})")

    def target_callback(self, msg):
        self.target_xyz[0] = msg.position.x
        self.target_xyz[1] = msg.position.y
        self.target_xyz[2] = msg.position.z
        orientation_list = [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w]
        roll, pitch, yaw = euler_from_quaternion(orientation_list)
        self.target_rpy[:] = [roll, pitch, yaw]
        self.target_set = True
        self.integral_xyz.fill(0)
        self.integral_rpy.fill(0)
        # self.get_logger().info(f"New 6D target set: x={msg.position.x:.2f}, y={msg.position.y:.2f}, z={msg.position.z:.2f}, rpy=({roll:.2f},{pitch:.2f},{yaw:.2f})")

    def run(self):
        # 保留用于兼容调用（ROS2 使用定时器驱动控制循环）
        pass

    def timer_callback(self):
        if self.target_set:
            self.control_loop()

    def control_loop(self):
        if not hasattr(self, "current_xyz"):
            return
        if not hasattr(self, "current_orientation"):
            return

        current_time = self.get_clock().now()
        dt = (current_time.nanoseconds - self.last_time.nanoseconds) / 1e9
        if dt <= 0 or dt > 0.5:
            dt = 0.1
        self.last_time = current_time

        # 世界坐标系下的位置误差
        error_xyz = self.target_xyz - self.current_xyz
        # 世界坐标系下的姿态误差（yaw做环绕处理）
        error_rpy = self.target_rpy - self.current_rpy
        error_rpy[2] = (error_rpy[2] + np.pi) % (2 * np.pi) - np.pi
        
        # rospy.loginfo(f"Control errors: x={error_xyz[0]:.2f}, y={error_xyz[1]:.2f}, z={error_xyz[2]:.2f}, roll={error_rpy[0]:.2f}, pitch={error_rpy[1]:.2f}, yaw={error_rpy[2]:.2f}")

        # === 坐标变换：世界误差 -> 本体误差 ===
        orientation_list = [self.current_orientation.x, self.current_orientation.y, self.current_orientation.z, self.current_orientation.w]
        rot_mat = quaternion_matrix(orientation_list)[:3, :3]
        body_error_xyz = np.dot(rot_mat.T, error_xyz)  # 世界误差转本体误差

        # 积分项
        self.integral_xyz += body_error_xyz * dt
        self.integral_rpy += error_rpy * dt
        # self.integral_xyz = np.clip(self.integral_xyz, -self.max_xyz_integral, self.max_xyz_integral)
        # self.integral_rpy = np.clip(self.integral_rpy, -self.max_rpy_integral, self.max_rpy_integral)
        # rospy.loginfo(f"self.integral_xyz: {self.integral_rpy}")

        # 微分项
        error_rate_xyz = (body_error_xyz - self.prev_error_xyz) / dt
        error_rate_rpy = (error_rpy - self.prev_error_rpy) / dt

        # PID控制
        thrust_xyz = (self.kp_xyz * body_error_xyz +
                      self.ki_xyz * self.integral_xyz +
                      self.kd_xyz * error_rate_xyz)
        thrust_rpy = (self.kp_rpy * error_rpy +
                      self.ki_rpy * self.integral_rpy +
                      self.kd_rpy * error_rate_rpy)

        # 限幅
        # thrust_xyz = np.clip(thrust_xyz, -self.max_xyz_thrust, self.max_xyz_thrust)
        # thrust_rpy = np.clip(thrust_rpy, -self.max_rpy_thrust, self.max_rpy_thrust)

        pwm_raw = self.sixdof_thrust_to_pwm(thrust_xyz, thrust_rpy)
        self.publish_pwm(pwm_raw)

        self.prev_error_xyz = body_error_xyz
        self.prev_error_rpy = error_rpy

    def sixdof_thrust_to_pwm(self, thrust_xyz, thrust_rpy):
        # 8通道PWM，前4为水平，后4为竖直
        pwm_norm = [0] * 8
        # 水平面分配（x, y, yaw）
        pwm_norm[0] -= thrust_xyz[0]  # x
        pwm_norm[1] -= thrust_xyz[0]
        pwm_norm[2] += thrust_xyz[0]
        pwm_norm[3] += thrust_xyz[0]

        pwm_norm[0] += thrust_xyz[1]  # y
        pwm_norm[2] += thrust_xyz[1]
        pwm_norm[1] -= thrust_xyz[1]
        pwm_norm[3] -= thrust_xyz[1]

        pwm_norm[0] += thrust_rpy[2]  # yaw
        pwm_norm[1] -= thrust_rpy[2]
        pwm_norm[2] -= thrust_rpy[2]
        pwm_norm[3] += thrust_rpy[2]

        # 垂直分配（z, roll, pitch）
        # 4:右前 5:左前 6:右后 7:左后
        pwm_norm[4] += thrust_xyz[2]  # z
        pwm_norm[5] += thrust_xyz[2]
        pwm_norm[6] += thrust_xyz[2]
        pwm_norm[7] += thrust_xyz[2]

        # roll（右侧推进器推力增加，左侧减少）
        pwm_norm[4] += thrust_rpy[0]  # roll
        pwm_norm[5] -= thrust_rpy[0]
        pwm_norm[6] += thrust_rpy[0]
        pwm_norm[7] -= thrust_rpy[0]

        # pitch（前推进器推力增加，后推进器减少）
        pwm_norm[4] -= thrust_rpy[1]  # pitch
        pwm_norm[5] -= thrust_rpy[1]
        pwm_norm[6] += thrust_rpy[1]
        pwm_norm[7] += thrust_rpy[1]

        # 限幅
        # rospy.loginfo(f"Thrust to PWM mapping: {pwm_norm}")
        for i in range(8):
            pwm_norm[i] = max(-1, min(1, pwm_norm[i]))
        return pwm_norm

    def publish_pwm(self, pwm_norm):
        pwm_msg = Float64MultiArray(data=pwm_norm)
        self.pub_pwm.publish(pwm_msg)
        # self.get_logger().info(f"PWM: {pwm_norm}")

def main(args=None):
    rclpy.init(args=args)
    controller = BlueROV2SixDOFController()
    controller.get_logger().info('Starting BlueROV2 6DOF controller...')
    try:
        rclpy.spin(controller)
    except KeyboardInterrupt:
        pass
    finally:
        controller.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()