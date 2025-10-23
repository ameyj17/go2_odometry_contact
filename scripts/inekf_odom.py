#!/bin/env python3

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy

from nav_msgs.msg import Odometry
from unitree_go.msg import LowState
import pinocchio as pin

from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped
from rcl_interfaces.msg import ParameterDescriptor as PD
from inekf import RobotState, NoiseParams, InEKF, Kinematics
from go2_description_go2py.loader import loadGo2


# ==============================================================================
# Main Class
# ==============================================================================
class Inekf(Node):
    def __init__(self):
        super().__init__("inekf")

        # Ros params
        # fmt: off
        self.declare_parameters(
            namespace="",
            parameters=[
                ("base_frame", "base", PD(description="Robot base frame name (for TF)")),
                ("odom_frame", "odom", PD(description="World frame name (for TF)")),
                ("robot_freq", 500.0, PD(description="Frequency at which the robot publish its state")),
                ("gyroscope_noise", 0.01, PD(description="Inekf covariance value")),
                ("accelerometer_noise", 0.1, PD(description="Inekf covariance value")),
                ("gyroscopeBias_noise", 0.00001, PD(description="Inekf covariance value")),
                ("accelerometerBias_noise", 0.0001, PD(description="Inekf covariance value")),
                ("contact_noise", 0.001, PD(description="Inekf covariance value")),
                ("joint_position_noise", 0.001, PD(description="Noise on joint configuration measurements to project using jacobian")),
                ("contact_velocity_noise", 0.001, PD(description="Noise on contact velocity")),
                ("contact_force_engage", 25.0, PD(description="Force threshold (N) to declare a stance contact")),
                ("contact_force_release", 15.0, PD(description="Force threshold (N) to release a stance contact")),
                ("contact_filter_coeff", 0.2, PD(description="Alpha for first-order filtering of contact forces (0-1)")),
                ("contact_timeout_sec", 0.3, PD(description="Duration without any contact before entering airborne hold mode")),
                ("freeze_during_contact_loss", True, PD(description="Hold the state estimate once airborne timeout elapses")),
                ("hold_position_during_contact_loss", True, PD(description="Keep last known base position while airborne hold is active")),
                ("zero_velocity_during_contact_loss", True, PD(description="Zero base velocity while airborne hold is active")),
                ("airborne_covariance_scale", 25.0, PD(description="Multiplicative factor applied to covariance in airborne hold")),
                ("reinit_on_full_contact", True, PD(description="Reinitialize filter once all feet regain contact after airborne hold")),
                ("contact_recovery_hysteresis_samples", 5, PD(description="Number of consecutive full-contact samples required before reinitialization")),
                ("debug_logging", False, PD(description="Enable periodic debug logs")),
                ("debug_interval", 200, PD(description="LowState samples between debug logs")),
            ],
        )
        # fmt: on

        self.base_frame = self.get_parameter("base_frame").value
        self.odom_frame = self.get_parameter("odom_frame").value
        self.dt = 1.0 / self.get_parameter("robot_freq").value
        self.pause = True  # By default filter is paused and wait for the first feet contact to start

        # Load robot model
        self.robot = loadGo2()
        self.foot_frame_name = [prefix + "_foot" for prefix in ["FL", "FR", "RL", "RR"]]
        self.foot_frame_id = [self.robot.model.getFrameId(frame_name) for frame_name in self.foot_frame_name]
        self.imu_frame_id = self.robot.model.getFrameId("imu")
        assert self.imu_frame_id < len(self.robot.model.frames)
        self.base_frame_id = self.robot.model.getFrameId(self.base_frame)
        assert self.base_frame_id < len(self.robot.model.frames)

        # Save rigid transform between imu (filter frame) and base (output frame)
        pin.forwardKinematics(self.robot.model, self.robot.data, pin.neutral(self.robot.model))
        pin.updateFramePlacements(self.robot.model, self.robot.data)
        oMimu = self.robot.data.oMf[self.imu_frame_id]
        oMbase = self.robot.data.oMf[self.base_frame_id]
        self.imuMbase = oMimu.actInv(oMbase)

        # In/Out topics
        self.lowstate_subscription = self.create_subscription(
            LowState, "/lowstate", self.listener_callback, QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=10)
        )
        self.odom_publisher = self.create_publisher(Odometry, "/odometry/filtered", 1)
        self.tf_broadcaster = TransformBroadcaster(self)

        # Invariant EKF
        gravity = np.array([0, 0, -9.81])

        initial_state = RobotState()
        initial_state.setRotation(np.eye(3))
        initial_state.setVelocity(np.zeros(3))
        initial_state.setPosition(np.zeros(3))
        initial_state.setGyroscopeBias(np.zeros(3))
        initial_state.setAccelerometerBias(np.zeros(3))

        # Initialize state covariance
        noise_params = NoiseParams()
        noise_params.setGyroscopeNoise(self.get_parameter("gyroscope_noise").value)
        noise_params.setAccelerometerNoise(self.get_parameter("accelerometer_noise").value)
        noise_params.setGyroscopeBiasNoise(self.get_parameter("gyroscopeBias_noise").value)
        noise_params.setAccelerometerBiasNoise(self.get_parameter("accelerometerBias_noise").value)
        noise_params.setContactNoise(self.get_parameter("contact_noise").value)

        self.joint_pos_noise = float(self.get_parameter("joint_position_noise").value)
        self.contact_vel_noise = float(self.get_parameter("contact_velocity_noise").value)

        self.contact_force_engage = float(self.get_parameter("contact_force_engage").value)
        self.contact_force_release = float(self.get_parameter("contact_force_release").value)
        if self.contact_force_release >= self.contact_force_engage:
            adjusted_release = max(0.0, self.contact_force_engage - 1.0)
            if adjusted_release <= 0.0:
                adjusted_release = 0.0
            if self.contact_force_release != adjusted_release:
                self.get_logger().warn(
                    "Adjusting contact_force_release (%.2f) to %.2f to maintain hysteresis."
                    % (self.contact_force_release, adjusted_release)
                )
            self.contact_force_release = adjusted_release

        self.contact_filter_coeff = float(self.get_parameter("contact_filter_coeff").value)
        self.contact_filter_coeff = float(np.clip(self.contact_filter_coeff, 0.0, 1.0))
        self._contact_filter_initialized = False

        contact_timeout_sec = float(self.get_parameter("contact_timeout_sec").value)
        self.contact_timeout_samples = max(1, int(round(contact_timeout_sec / self.dt)))

        self.freeze_during_contact_loss = bool(self.get_parameter("freeze_during_contact_loss").value)
        self.hold_position_during_contact_loss = bool(
            self.get_parameter("hold_position_during_contact_loss").value
        )
        self.zero_velocity_during_contact_loss = bool(
            self.get_parameter("zero_velocity_during_contact_loss").value
        )
        self.airborne_covariance_scale = float(self.get_parameter("airborne_covariance_scale").value)
        if self.airborne_covariance_scale < 1.0:
            self.get_logger().warn(
                "airborne_covariance_scale (%.2f) < 1.0; scaling will shrink covariance." % self.airborne_covariance_scale
            )

        self.reinit_on_full_contact = bool(self.get_parameter("reinit_on_full_contact").value)
        self.contact_recovery_hysteresis_samples = max(
            1, int(self.get_parameter("contact_recovery_hysteresis_samples").value)
        )

        self.debug_enabled = bool(self.get_parameter("debug_logging").value)
        self.debug_interval = max(1, int(self.get_parameter("debug_interval").value))
        self.debug_counter = 0
        self.last_contact_state = None
        self.no_contact_counter = 0

        self.filtered_forces = np.zeros(4)
        self.contact_state = [False] * 4
        self.full_contact_counter = 0
        self.airborne_hold_active = False
        self.airborne_reference_position = np.zeros(3)
        self.airborne_reference_velocity = np.zeros(3)

        self.filter = InEKF(initial_state, noise_params)
        self.filter.setGravity(gravity)

    def listener_callback(self, msg):
        self.debug_counter += 1

        # Format IMU measurements
        imu_state = np.concatenate([msg.imu_state.gyroscope, msg.imu_state.accelerometer])

        if not np.all(np.isfinite(imu_state)):
            self.get_logger().warning("IMU sample contains non-finite values; skipping update")
            return

        # Feet kinematic data
        contact_list, pose_list, normed_covariance_list = self.feet_transformations(msg)

        if self.last_contact_state != contact_list:
            self.get_logger().debug(f"Contact state changed to {contact_list}")
            self.last_contact_state = list(contact_list)

        any_contact = any(contact_list)
        all_contact = all(contact_list)

        if not any_contact:
            self.no_contact_counter += 1
            if self.no_contact_counter == 1:
                self.get_logger().warning("No feet in contact detected; filter is in pure propagation")
            if self.no_contact_counter >= self.contact_timeout_samples and not self.airborne_hold_active:
                self.activate_airborne_hold()
        else:
            if self.no_contact_counter > 0 and self.debug_enabled:
                self.get_logger().debug(
                    f"Feet contacts restored after {self.no_contact_counter} samples"
                )
            self.no_contact_counter = 0

        if self.airborne_hold_active:
            if any_contact:
                if self.freeze_during_contact_loss:
                    if all_contact:
                        self.full_contact_counter += 1
                        if self.full_contact_counter >= self.contact_recovery_hysteresis_samples:
                            self.deactivate_airborne_hold(msg)
                    else:
                        self.full_contact_counter = 0
                else:
                    self.deactivate_airborne_hold(msg)
            else:
                self.full_contact_counter = 0
        else:
            self.full_contact_counter = 0

        if self.pause:
            if all_contact:
                self.pause = False
                self.initialize_filter(msg)
                self.get_logger().info("All feet in contact with the ground: starting filter.")
            else:
                self.get_logger().info("Waiting for all feet to touch the ground to start filter.", once=True)
                return  # Skip the rest of the filter

        # Propagation step: using IMU
        self.filter.propagate(imu_state, self.dt)

        if self.airborne_hold_active and self.freeze_during_contact_loss:
            state = self.filter.getState()
            if self.zero_velocity_during_contact_loss:
                state.setVelocity(np.zeros(3))
            if self.hold_position_during_contact_loss:
                state.setPosition(self.airborne_reference_position)
            else:
                self.airborne_reference_position = np.array(state.getPosition()).copy()
            self.filter.setState(state)

        # TODO: use IMU quaternion for extra correction step ?

        # Correction step: using feet kinematics
        contact_pairs = []
        kinematics_list = []
        for i in range(len(self.foot_frame_name)):
            contact_pairs.append((i, contact_list[i]))

            velocity = np.zeros(3)

            kinematics = Kinematics(
                i,
                pose_list[i].translation,
                self.joint_pos_noise * normed_covariance_list[i],
                velocity,
                self.contact_vel_noise * np.eye(3),
            )
            kinematics_list.append(kinematics)

        self.filter.setContacts(contact_pairs)
        if not self.airborne_hold_active or not self.freeze_during_contact_loss:
            self.filter.correctKinematics(kinematics_list)

        self.publish_state(self.filter.getState(), msg.imu_state.gyroscope)

    def get_qvf_pinocchio(state_msg):
        def unitree_to_urdf_vec(vec):
            # fmt: off
            return  [vec[3],  vec[4],  vec[5],
                     vec[0],  vec[1],  vec[2],
                     vec[9],  vec[10], vec[11],
                     vec[6],  vec[7],  vec[8],]
            # fmt: on

        # Get sensor measurement
        q_unitree = [j.q for j in state_msg.motor_state[:12]]
        v_unitree = [j.dq for j in state_msg.motor_state[:12]]
        f_unitree = state_msg.foot_force

        # Rearrange joints according to urdf
        q_pin = np.array([0] * 6 + [1] + unitree_to_urdf_vec(q_unitree))
        v_pin = np.array([0] * 6 + unitree_to_urdf_vec(v_unitree))
        f_pin = [f_unitree[i] for i in [1, 0, 3, 2]]

        return q_pin, v_pin, f_pin

    def initialize_filter(self, state_msg):
        # Unitree configuration
        q, v, _ = Inekf.get_qvf_pinocchio(state_msg)

        # Use robot IMU guess to initialize the filter
        q[3] = state_msg.imu_state.quaternion[1]
        q[4] = state_msg.imu_state.quaternion[2]
        q[5] = state_msg.imu_state.quaternion[3]
        q[6] = state_msg.imu_state.quaternion[0]

        q[3:7] /= np.linalg.norm(q[3:7])  # Normalize quaternion

        # Compute FK
        pin.forwardKinematics(self.robot.model, self.robot.data, q, v)
        pin.updateFramePlacements(self.robot.model, self.robot.data)

        # Correct initial rotation
        oMbase = self.robot.data.oMf[self.base_frame_id]
        rpy = pin.rpy.matrixToRpy(oMbase.rotation)
        rpy[2] = 0  # Set yaw to 0 for robot to always face x axis at start
        oMbase.rotation = pin.rpy.rpyToMatrix(rpy)

        # Compute average foot height
        z_avg = 0
        for i in range(4):
            oMfoot = self.robot.data.oMf[self.foot_frame_id[i]]
            z_avg += oMfoot.translation[2]
        z_avg /= 4.0

        # Correct base position
        oMbase.translation[:2] = np.zeros(2)  # centered in XY
        oMbase.translation[2] -= z_avg - 0.025  # Add foot thickness of 2.5 cm

        # Convert base pose to IMU (since filter state is in IMU frame)
        oMimu = oMbase.act(self.imuMbase.inverse())

        # Set filter initial state
        state = self.filter.getState()
        state.setRotation(oMimu.rotation)
        state.setPosition(oMimu.translation)
        self.filter.setState(state)
        self.get_logger().info(
            "Filter initialized: position=(%.3f, %.3f, %.3f)" % tuple(oMimu.translation)
        )

    def feet_transformations(self, state_msg):
        # Get configuration
        q_pin, v_pin, f_pin = Inekf.get_qvf_pinocchio(state_msg)

        # Compute positions and velocities
        pin.forwardKinematics(self.robot.model, self.robot.data, q_pin, v_pin)
        pin.updateFramePlacements(self.robot.model, self.robot.data)
        pin.computeJointJacobians(self.robot.model, self.robot.data)

        # Compute foot kinematics and jacobian
        oMimu = self.robot.data.oMf[self.imu_frame_id]
        contact_list = self._update_contact_state(f_pin)
        pose_list = []
        normed_covariance_list = []
        for i in range(4):
            oMfoot = self.robot.data.oMf[self.foot_frame_id[i]]
            imuMfoot = oMimu.actInv(oMfoot)
            pose_list.append(imuMfoot)

            Jc = pin.getFrameJacobian(self.robot.model, self.robot.data, self.foot_frame_id[i], pin.LOCAL)[:3, 6:]
            normed_cov_pose = Jc @ Jc.transpose()
            normed_covariance_list.append(normed_cov_pose)

        return contact_list, pose_list, normed_covariance_list

    def activate_airborne_hold(self):
        if self.airborne_hold_active:
            return

        self.airborne_hold_active = True
        state = self.filter.getState()
        self.airborne_reference_position = np.array(state.getPosition()).copy()
        self.airborne_reference_velocity = np.array(state.getVelocity()).copy()

        if self.airborne_covariance_scale > 1.0:
            scaled_cov = np.array(state.getP()) * self.airborne_covariance_scale
            state.setP(scaled_cov)
            self.filter.setState(state)

        self.get_logger().info(
            "Entering airborne hold after %.3f s without contact." % (self.contact_timeout_samples * self.dt)
        )

    def deactivate_airborne_hold(self, state_msg):
        if not self.airborne_hold_active:
            return

        self.airborne_hold_active = False
        self.no_contact_counter = 0
        self.full_contact_counter = 0

        if self.reinit_on_full_contact and not self.pause:
            self.initialize_filter(state_msg)
        else:
            state = self.filter.getState()
            if self.hold_position_during_contact_loss:
                state.setPosition(self.airborne_reference_position)
            if self.zero_velocity_during_contact_loss:
                state.setVelocity(np.zeros(3))
            else:
                state.setVelocity(self.airborne_reference_velocity)
            self.filter.setState(state)

        self.get_logger().info("Exiting airborne hold; contacts restored.")

    def _update_contact_state(self, raw_forces):
        forces = np.array(raw_forces, dtype=np.float64)

        if not self._contact_filter_initialized:
            self.filtered_forces = forces.copy()
            self._contact_filter_initialized = True
        else:
            alpha = self.contact_filter_coeff
            self.filtered_forces = alpha * forces + (1.0 - alpha) * self.filtered_forces

        for i in range(len(self.contact_state)):
            if self.contact_state[i]:
                if self.filtered_forces[i] <= self.contact_force_release:
                    self.contact_state[i] = False
            else:
                if self.filtered_forces[i] >= self.contact_force_engage:
                    self.contact_state[i] = True

        return list(self.contact_state)

    def publish_state(self, filter_state, twist_angular_vel):
        # Get filter state
        timestamp = self.get_clock().now().to_msg()

        # Get filter state (imu frame)
        oMimu = pin.SE3(filter_state.getRotation(), filter_state.getPosition())
        v_linear_imu_world = filter_state.getX()[0:3, 3].reshape(-1)
        v_linear_imu_local = oMimu.inverse().rotation @ v_linear_imu_world
        v_imu_local = pin.Motion(linear=v_linear_imu_local, angular=twist_angular_vel)

        # Transform to base frame
        base_pose = oMimu.act(self.imuMbase)
        base_velocity = self.imuMbase.actInv(v_imu_local)

        # Convert to quaternion
        base_quaternion = pin.Quaternion(base_pose.rotation)
        base_quaternion.normalize()

        # TF2 messages
        transform_msg = TransformStamped()
        transform_msg.header.stamp = timestamp
        transform_msg.child_frame_id = self.base_frame
        transform_msg.header.frame_id = self.odom_frame

        transform_msg.transform.translation.x = float(base_pose.translation[0])
        transform_msg.transform.translation.y = float(base_pose.translation[1])
        transform_msg.transform.translation.z = float(base_pose.translation[2])

        transform_msg.transform.rotation.x = base_quaternion.x
        transform_msg.transform.rotation.y = base_quaternion.y
        transform_msg.transform.rotation.z = base_quaternion.z
        transform_msg.transform.rotation.w = base_quaternion.w

        self.tf_broadcaster.sendTransform(transform_msg)

        # Odometry topic
        odom_msg = Odometry()
        odom_msg.header.stamp = timestamp
        odom_msg.child_frame_id = self.base_frame
        odom_msg.header.frame_id = self.odom_frame

        odom_msg.pose.pose.position.x = float(base_pose.translation[0])
        odom_msg.pose.pose.position.y = float(base_pose.translation[1])
        odom_msg.pose.pose.position.z = float(base_pose.translation[2])

        odom_msg.pose.pose.orientation.x = base_quaternion.x
        odom_msg.pose.pose.orientation.y = base_quaternion.y
        odom_msg.pose.pose.orientation.z = base_quaternion.z
        odom_msg.pose.pose.orientation.w = base_quaternion.w

        odom_msg.twist.twist.linear.x = float(base_velocity.linear[0])
        odom_msg.twist.twist.linear.y = float(base_velocity.linear[1])
        odom_msg.twist.twist.linear.z = float(base_velocity.linear[2])

        odom_msg.twist.twist.angular.x = float(base_velocity.angular[0])
        odom_msg.twist.twist.angular.y = float(base_velocity.angular[1])
        odom_msg.twist.twist.angular.z = float(base_velocity.angular[2])

        self.odom_publisher.publish(odom_msg)

        if self.debug_enabled and (self.debug_counter % self.debug_interval == 0):
            rpy = pin.rpy.matrixToRpy(base_pose.rotation)
            contact_str = self.last_contact_state if self.last_contact_state is not None else []
            self.get_logger().info(
                (
                    "EKF debug | pos=(%.3f, %.3f, %.3f) m, yaw=%.2f deg, "
                    "vel=(%.3f, %.3f, %.3f) m/s, contacts=%s"
                )
                % (
                    base_pose.translation[0],
                    base_pose.translation[1],
                    base_pose.translation[2],
                    np.degrees(rpy[2]),
                    base_velocity.linear[0],
                    base_velocity.linear[1],
                    base_velocity.linear[2],
                    contact_str,
                )
            )


def main(args=None):
    rclpy.init(args=args)

    inekf_node = Inekf()

    rclpy.spin(inekf_node)

    inekf_node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
