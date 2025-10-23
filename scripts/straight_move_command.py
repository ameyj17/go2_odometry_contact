#!/usr/bin/env python3
"""
Timed velocity command for Unitree Go2.

Sequence:
1. Stand the robot up
2. (optional) choose a speed level
3. Walk forward at the desired body velocity for a few seconds
4. Stop and return to damped mode

Topics used:
- /api/sport/request  (unitree_api/msg/Request)

Usage examples:
  ros2 run go2_odometry straight_move_command --duration 6 --vx 0.3
  ros2 run go2_odometry straight_move_command --vx 0.25 --vy 0.0 --wz 0.1 --duration 5
"""

import json
import time
import argparse
from dataclasses import dataclass
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.clock import Clock
from rclpy.task import Future

from unitree_go.msg import SportModeState

API_STAND_UP = 1004
API_MOVE = 1008
API_STOPMOVE = 1003
API_DAMP = 1001
API_SPEEDLEVEL = 1015

# Mapping of API IDs to human-readable names for logs when using the SDK helper.
API_NAMES = {
    API_DAMP: "Damp",
    API_STAND_UP: "StandUp",
    API_STOPMOVE: "StopMove",
    API_MOVE: "Move",
    API_SPEEDLEVEL: "SpeedLevel",
}

@dataclass
class CommandConfig:
    duration: float
    vx: float
    vy: float
    wz: float
    speed_level: int
    prep_time: float
    settle_time: float

class StraightMoveCommander(Node):
    def __init__(self, cfg: CommandConfig):
        super().__init__("straight_move_commander")
        self.cfg = cfg
        self.req_pub = self.create_publisher(Request, "/api/sport/request", 10)
        self.state_sub = self.create_subscription(
            SportModeState, "lf/sportmodestate", self.state_callback, 10
        )
        self.current_state: Optional[SportModeState] = None

        self.timer = self.create_timer(0.05, self.timer_callback)
        self.state = "initialize"
        self.start_time: Optional[rclpy.time.Time] = None
        self.move_start: Optional[rclpy.time.Time] = None
        self.settle_start: Optional[rclpy.time.Time] = None

    def publish_request(self, api_id: int, parameter: str = "", expect_response: bool = False) -> Optional[Future]:
        req = Request()
        req.header.identity.id = int(time.time_ns())
        req.header.identity.api_id = api_id
        req.header.policy.priority = 0
        req.header.policy.noreply = True
        req.parameter = parameter
        self.req_pub.publish(req)
        return None

    def state_callback(self, msg: SportModeState):
        self.current_state = msg

    def timer_callback(self):
        now = self.get_clock().now()

        if self.state == "initialize":
            self.get_logger().info("Sending stand-up request")
            self.publish_request(API_STAND_UP)
            self.start_time = now
            self.state = "prep"
            return

        if self.state == "wait_stand":
            return

        if self.state == "set_speed":
            return

        if self.state == "prep" and self.start_time is not None:
            elapsed = (now - self.start_time).nanoseconds * 1e-9
            if elapsed >= self.cfg.prep_time:
                payload = json.dumps({"x": self.cfg.vx, "y": self.cfg.vy, "z": self.cfg.wz})
                self.get_logger().info(
                    f"Commanding velocity vx={self.cfg.vx:.2f}, vy={self.cfg.vy:.2f}, wz={self.cfg.wz:.2f} for "
                    f"{self.cfg.duration:.1f} s"
                )
                self.publish_request(API_MOVE, payload)
                self.state = "motion"
                self.move_start = now
        elif self.state == "motion" and self.move_start is not None:
            elapsed = (now - self.move_start).nanoseconds * 1e-9
            if elapsed >= self.cfg.duration:
                self.get_logger().info("Stopping motion")
                self.publish_request(API_STOPMOVE)
                self.state = "settle"
                self.settle_start = now
        elif self.state == "settle":
            elapsed = (now - self.settle_start).nanoseconds * 1e-9
            if elapsed >= self.cfg.settle_time:
                self.get_logger().info("Switching to damped mode and shutting down")
                self.publish_request(API_DAMP)
                self.timer.cancel()
                self.destroy_node()
                rclpy.shutdown()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=5.0, help="Time in seconds to command the body velocity")
    parser.add_argument("--vx", type=float, default=0.3, help="Forward body velocity (m/s)")
    parser.add_argument("--vy", type=float, default=0.0, help="Lateral body velocity (m/s)")
    parser.add_argument("--wz", type=float, default=0.0, help="Yaw rate (rad/s)")
    parser.add_argument("--speed-level", type=int, default=0, help="Optional Unitree speed level (0 leaves current)")
    parser.add_argument("--prep-time", type=float, default=2.0, help="Time to wait after stand-up before motion")
    parser.add_argument("--settle-time", type=float, default=2.0, help="Time to stay still after stopping")
    return parser.parse_args()

def main():
    rclpy.init()
    args = parse_args()
    cfg = CommandConfig(
        duration=args.duration,
        vx=args.vx,
        vy=args.vy,
        wz=args.wz,
        speed_level=args.speed_level,
        prep_time=args.prep_time,
        settle_time=args.settle_time,
    )
    node = StraightMoveCommander(cfg)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Interrupted; sending damp command")
        node.publish_request(API_DAMP)
    finally:
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()