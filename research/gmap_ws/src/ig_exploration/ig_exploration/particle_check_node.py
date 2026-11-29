#!/usr/bin/env python3
"""Step 5a の動作確認: /particles を受け取り, 中身の要約をログに出し, 姿勢を RViz に表示する.

/particle_poses (PoseArray): 各パーティクルの現在の姿勢
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseArray
from ig_msgs.msg import ParticleSet

from ig_exploration.ig_core import map_entropy, weighted_map_entropy, occupancy_to_prob


class ParticleCheckNode(Node):
    def __init__(self):
        super().__init__('particle_check')
        self.create_subscription(ParticleSet, '/particles', self.on_particles, 1)
        self.pub = self.create_publisher(PoseArray, '/particle_poses', 10)

    def on_particles(self, msg: ParticleSet):
        n = len(msg.weights)
        w = np.array(msg.weights)
        t = msg.trajectory_length
        width, height = msg.map_info.width, msg.map_info.height
        maps = np.frombuffer(bytes(msg.maps), dtype=np.int8).reshape(n, height, width)
        probs = [occupancy_to_prob(m) for m in maps]

        h_each = np.array([map_entropy(p) for p in probs])
        n_eff = 1.0 / float((w ** 2).sum())
        poses = np.array([[p.x, p.y] for p in msg.poses])
        spread = poses.std(axis=0) * 100.0                      # 姿勢のばらつき [cm]
        partial = int(((maps > 0) & (maps < 100)).sum() / n)    # 0/100 以外の確率を持つセル数 (平均)

        self.get_logger().info(
            f'N={n} | sum(w)={w.sum():.3f} | Neff={n_eff:.1f} | T={t} | map={width}x{height} | '
            f'sigma_xy=({spread[0]:.1f},{spread[1]:.1f}) cm | '
            f'sum w_i H(m_i)={weighted_map_entropy(probs, w):.1f} bit '
            f'(min {h_each.min():.0f}, max {h_each.max():.0f}) | partial cells={partial}')

        out = PoseArray()
        out.header = msg.header
        for p in msg.poses:
            pose = Pose()
            pose.position.x, pose.position.y = p.x, p.y
            pose.orientation.z = math.sin(p.theta / 2.0)
            pose.orientation.w = math.cos(p.theta / 2.0)
            out.poses.append(pose)
        self.pub.publish(out)


def main():
    rclpy.init()
    node = ParticleCheckNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
