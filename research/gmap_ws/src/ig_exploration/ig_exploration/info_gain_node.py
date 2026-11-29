#!/usr/bin/env python3
"""Step 3: 各フロンティア候補から仮想スキャンを飛ばし, 情報利得を計算して表示するノード.

/info_gain_markers (MarkerArray)
  - 球: 候補地点. 色は情報利得の大小 (青=小 → 赤=大)
  - 文字: 情報利得 [bit]
  - 点群: 最も情報利得が大きい候補の仮想観測 (緑=空きとして見えるセル, 赤=ヒット)
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from ig_exploration.ig_core import (occupancy_to_prob, detect_frontier_cells,
                                    cluster_frontiers, frontier_target, cell_to_world,
                                    cast_virtual_scan, expected_info_gain)


class InfoGainNode(Node):
    def __init__(self):
        super().__init__('info_gain')
        self.declare_parameter('min_cluster_size', 5)
        self.declare_parameter('num_beams', 180)
        self.declare_parameter('max_range', 3.0)        # GMapping の maxUrange に合わせる
        self.declare_parameter('p_free_obs', 0.1)
        self.declare_parameter('p_occ_obs', 0.9)
        map_qos = QoSProfile(depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, map_qos)
        self.pub = self.create_publisher(MarkerArray, '/info_gain_markers', 10)

    def param(self, name):
        return self.get_parameter(name).value

    def on_map(self, msg: OccupancyGrid):
        info = msg.info
        res, ox, oy = info.resolution, info.origin.position.x, info.origin.position.y
        grid = np.array(msg.data, dtype=np.int16).reshape(info.height, info.width)
        prob = occupancy_to_prob(grid)

        clusters = cluster_frontiers(detect_frontier_cells(grid), self.param('min_cluster_size'))
        candidates = []                                   # (IG, row, col, free_idx, hit_idx)
        for cluster in clusters:
            r, c = frontier_target(cluster)
            free_idx, hit_idx = cast_virtual_scan(
                prob, r + 0.5, c + 0.5, self.param('num_beams'), self.param('max_range') / res)
            ig = expected_info_gain(prob, free_idx, hit_idx,
                                    self.param('p_free_obs'), self.param('p_occ_obs'))
            candidates.append((ig, r, c, free_idx, hit_idx))

        markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)

        if candidates:
            igs = np.array([cand[0] for cand in candidates])
            lo, hi = igs.min(), igs.max()
            for k, (ig, r, c, _, _) in enumerate(candidates):
                x, y = cell_to_world(r, c, ox, oy, res)
                s = 0.0 if hi == lo else (ig - lo) / (hi - lo)
                color = ColorRGBA(r=s, g=0.2, b=1.0 - s, a=1.0)

                sphere = self._marker(msg, 'ig_targets', k, Marker.SPHERE)
                sphere.pose.position.x, sphere.pose.position.y = x, y
                sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.2
                sphere.color = color
                markers.markers.append(sphere)

                text = self._marker(msg, 'ig_labels', k, Marker.TEXT_VIEW_FACING)
                text.pose.position.x, text.pose.position.y, text.pose.position.z = x, y, 0.3
                text.scale.z = 0.15
                text.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
                text.text = f'{ig:.0f}'
                markers.markers.append(text)

            best = max(candidates, key=lambda cand: cand[0])
            markers.markers.append(self._cells_marker(msg, 'best_scan_free', best[3], info,
                                                      ColorRGBA(r=0.2, g=1.0, b=0.2, a=0.5)))
            markers.markers.append(self._cells_marker(msg, 'best_scan_hit', best[4], info,
                                                      ColorRGBA(r=1.0, g=0.2, b=0.2, a=1.0)))

        self.pub.publish(markers)
        ranking = sorted((round(cand[0], 1) for cand in candidates), reverse=True)
        self.get_logger().info(f'candidates = {len(candidates)} | IG [bit] = {ranking}')

    def _cells_marker(self, msg, ns, flat_idx, info, color):
        m = self._marker(msg, ns, 0, Marker.POINTS)
        m.scale.x = m.scale.y = info.resolution
        m.color = color
        rows, cols = np.divmod(flat_idx, info.width)
        for r, c in zip(rows, cols):
            x, y = cell_to_world(r, c, info.origin.position.x, info.origin.position.y,
                                 info.resolution)
            m.points.append(Point(x=x, y=y, z=0.01))
        return m

    @staticmethod
    def _marker(msg, ns, mid, mtype):
        m = Marker()
        m.header = msg.header
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        return m


def main():
    rclpy.init()
    node = InfoGainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
