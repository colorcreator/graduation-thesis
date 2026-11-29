import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist

class TestNode(Node):
    def __init__(self):
        super().__init__("test_node")
        self.create_subscription(Image, "/camera/image_raw", self.on_image, 1)
        self.pub = self.create_publisher(Twist, "/cmd_vel", 1)
        self.create_timer(0.5, self.tick)

    def on_image(self, msg):
        self.get_logger().info(
            f"image {msg.width}x{msg.height} encoding={msg.encoding}",
            throttle_duration_sec=2.0)

    def tick(self):
        cmd = Twist()
        cmd.linear.x = 0.05   # ゆっくり前進
        self.pub.publish(cmd)

def main():
    rclpy.init()
    rclpy.spin(TestNode())

if __name__ == "__main__":
    main()
EOF