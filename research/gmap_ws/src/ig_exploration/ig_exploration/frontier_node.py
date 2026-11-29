#!/usr/bin/env python3
"""Step 2: /map からフロンティアを検出し, RViz 用のマーカーを配信するノード.

/frontier_markers (MarkerArray)
  - 小さな点: フロンティアセル (クラスタごとに色分け)
  - 球: 各クラスタの代表点 (情報利得を計算する候補地点)
  - 文字: クラスタのセル数
"""
import colorsys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from ig_exploration.ig_core import (detect_frontier_cells, cluster_frontiers,
                                    frontier_target, cell_to_world)


class FrontierNode(Node):
    def __init__(self):
        super().__init__('frontier_detector')
        self.declare_parameter('min_cluster_size', 5)
        map_qos = QoSProfile(depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, map_qos)
        self.pub = self.create_publisher(MarkerArray, '/frontier_markers', 10)

    def on_map(self, msg: OccupancyGrid):
        info = msg.info
        grid = np.array(msg.data, dtype=np.int16).reshape(info.height, info.width)
        min_size = self.get_parameter('min_cluster_size').value

        clusters = cluster_frontiers(detect_frontier_cells(grid), min_size)
        to_world = lambda r, c: cell_to_world(r, c, info.origin.position.x,
                                              info.origin.position.y, info.resolution)

        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        cells = self._base_marker(msg, 'frontier_cells', 0, Marker.POINTS)
        cells.scale.x = cells.scale.y = info.resolution
        for k, cluster in enumerate(clusters):
            color = self._color(k, len(clusters))
            for r, c in cluster:
                x, y = to_world(r, c)
                cells.points.append(Point(x=x, y=y, z=0.02))
                cells.colors.append(color)

            x, y = to_world(*frontier_target(cluster))
            target = self._base_marker(msg, 'frontier_targets', k, Marker.SPHERE)
            target.pose.position.x, target.pose.position.y = x, y
            target.scale.x = target.scale.y = target.scale.z = 0.15
            target.color = color
            markers.markers.append(target)

            label = self._base_marker(msg, 'frontier_labels', k, Marker.TEXT_VIEW_FACING)
            label.pose.position.x, label.pose.position.y = x, y
            label.pose.position.z = 0.25
            label.scale.z = 0.15
            label.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            label.text = str(len(cluster))
            markers.markers.append(label)

        markers.markers.append(cells)
        self.pub.publish(markers)
        self.get_logger().info(
            f'frontier clusters = {len(clusters)} | sizes = {[len(c) for c in clusters]}')

    @staticmethod
    def _base_marker(msg, ns, mid, mtype):
        m = Marker()
        m.header = msg.header
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        return m

    @staticmethod
    def _color(k, n):
        r, g, b = colorsys.hsv_to_rgb(k / max(n, 1), 0.9, 1.0)
        return ColorRGBA(r=r, g=g, b=b, a=1.0)


def main():
    rclpy.init()
    node = FrontierNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
