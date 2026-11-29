#!/usr/bin/env python3
"""GMapping 用エントロピー監視ノード.

- /map (GMapping の最良パーティクルの地図) から H(m) を計算して /map_entropy に配信
- GMapping 自身が配信する /entropy (パーティクル側の指標) も受け取り, 並べてログに出す
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Float64

from ig_exploration.ig_core import map_entropy, occupancy_to_prob


class GMappingEntropyNode(Node):
    def __init__(self):
        super().__init__('gmapping_entropy')
        map_qos = QoSProfile(depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, map_qos)
        self.create_subscription(Float64, '/entropy', self.on_gmapping_entropy, 10)
        self.pub = self.create_publisher(Float64, '/map_entropy', 10)
        self.gmapping_entropy = float('nan')

    def on_gmapping_entropy(self, msg: Float64):
        self.gmapping_entropy = msg.data

    def on_map(self, msg: OccupancyGrid):
        data = np.array(msg.data, dtype=np.int16)
        h_map = map_entropy(occupancy_to_prob(data))
        self.pub.publish(Float64(data=h_map))

        n_unknown = int((data < 0).sum())
        self.get_logger().info(
            f'H(m) = {h_map:.1f} bit | unknown = {n_unknown}/{data.size} '
            f'| gmapping /entropy = {self.gmapping_entropy:.4f}')


def main():
    rclpy.init()
    node = GMappingEntropyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
