import math
import os
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Point
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker, MarkerArray
from example_interfaces.srv import Trigger
from ras598_assignment_2.grid_map import GridMap
from ras598_assignment_2.a_star import astar
from ament_index_python.packages import get_package_share_directory

idle_state_const = "IDLE"
rotate_state_const = "ROTATE"
drive_state_const = "DRIVE"
done_state_const = "DONE"

def has_line_of_sight(grid, p1, p2):
    rows, cols = grid.shape
    x0, y0 = p1
    x1, y1 = p2

    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        if not (0 <= x0 < cols and 0 <= y0 < rows):
            return False
        if grid[y0, x0] == 1:
            return False
        if x0 == x1 and y0 == y1:
            return True
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0  += sx
        if e2 < dx:
            err += dx
            y0  += sy

def prune_path(grid, path):
    if len(path) < 2:
        return list(path)
    pruned = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            if has_line_of_sight(grid, path[i], path[j]):
                break
            j -= 1
        pruned.append(path[j])
        i = j
    return pruned

class PlannerNode(Node):
    CELL_RESOLUTION = 0.2
    INFLATION_RADIUS = 0.62 # 0.65
    MAP_IMAGE = os.path.join(get_package_share_directory("ras598_assignment_2"), "cave_filled.png")
    MAP_YAML = os.path.join(get_package_share_directory("ras598_assignment_2"), "map.yaml")
    HEADING_THRESH = 0.05
    REDRIVE_THRESH = 0.25
    WAYPOINT_DIST = 1.00 # 0.70 # 0.30
    GOAL_DIST = 0.48 # 0.45
    MAX_LINEAR = 1.85 # 0.45
    MAX_ANGULAR = 2.0 # 0.50 # 0.65
    KP_ANGULAR = 2.0 # 1.2 # 1.8
    CTRL_HZ = 20

    def __init__(self):
        super().__init__("planner_node")

        self.cmd_pub    = self.create_publisher(Twist, "/cmd_vel", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/planner_markers", 10)

        self.create_subscription(Odometry, "/ground_truth", self.odom_callback, 10)
        self.create_subscription(Float32, "/energy_consumed", self.energy_callback, 10)

        self.pose = None
        self.energy = 0.0
        self.raw_path_world = []
        self.pruned_path_world = []
        self.waypoints = []
        self.wp_idx = 0
        self.state = idle_state_const
        self.task_called = False

        self.create_timer(1.0 / self.CTRL_HZ, self.control_loop)
        self.create_timer(2.5, self.init_task)
        self.get_logger().info("PlannerNode ready.")

    def init_task(self):
        if self.task_called:
            return
        self.task_called = True

        self.get_task_client = self.create_client(Trigger, "/get_task")
        self.get_logger().info("Waiting for /get_task ...")
        if not self.get_task_client.wait_for_service(timeout_sec=10.0):
            self.get_logger().error("/get_task not available!")
            return

        future = self.get_task_client.call_async(Trigger.Request())
        future.add_done_callback(self.tr_callback)

    def tr_callback(self, future):
        try:
            result = future.result()
            self.get_logger().info(f"Task: {result.message}")
            self.run_planning(result.message)
        except Exception as e:
            self.get_logger().error(f"/get_task failed: {e}")

    def run_planning(self, task_str: str):
        sx, sy, gx, gy = [float(v) for v in task_str.split(",")]
        self.get_logger().info(f"Planning: start=({sx},{sy}) goal=({gx},{gy})")
        self.get_logger().info(f"Loading map: {self.MAP_IMAGE}")
        self.gmap = GridMap(
            self.MAP_IMAGE,
            self.MAP_YAML,
            cell_resolution=self.CELL_RESOLUTION,
            inflation_radius_m=self.INFLATION_RADIUS,
        )
        start_cell = self.gmap.world_to_cell(sx, sy)
        goal_cell  = self.gmap.world_to_cell(gx, gy)
        self.get_logger().info(f"Start cell: {start_cell}  Goal cell: {goal_cell}")
        self.get_logger().info("Running A* ...")
        raw_cells = astar(self.gmap.grid, start_cell, goal_cell)
        if not raw_cells:
            self.get_logger().error("A* found no path!")
            return
        self.get_logger().info(f"A* raw path: {len(raw_cells)} cells")

        self.raw_path_world = [
            self.gmap.cell_to_world(c, r) for (c, r) in raw_cells
        ]

        pruned_cells = prune_path(self.gmap.grid, raw_cells)
        self.pruned_path_world = [
            self.gmap.cell_to_world(c, r) for (c, r) in pruned_cells
        ]
        self.get_logger().info(f"Pruned: {len(self.pruned_path_world)} waypoints from {len(raw_cells)}")
        self.pruned_path_world[-1] = (gx, gy)

        self.waypoints = self.pruned_path_world[1:]
        self.wp_idx    = 0
        self.state     = rotate_state_const
        self.get_logger().info("Executing path...")

    def odom_callback(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )
        self.pose = (x, y, yaw)

    def energy_callback(self, msg):
        self.energy = msg.data

    def control_loop(self):
        if self.state in (idle_state_const, done_state_const) or self.pose is None:
            return

        rx, ry, ryaw = self.pose
        if self.state == rotate_state_const and self.wp_idx == 0:
            expected_sx, expected_sy = -7.0, -7.0
            if math.hypot(rx - expected_sx, ry - expected_sy) > 2.0:
                self.get_logger().warn(f"Waiting for valid pose... current=({rx:.2f},{ry:.2f})", throttle_duration_sec=1.0)
                return

        if self.wp_idx >= len(self.waypoints):
            self.finish()
            return

        rx, ry, ryaw = self.pose
        gx, gy = self.waypoints[self.wp_idx]
        dx, dy = gx - rx, gy - ry
        dist = math.hypot(dx, dy)
        angle = math.atan2(dy, dx)
        err = self.wrap(angle - ryaw)

        is_last = (self.wp_idx == len(self.waypoints) - 1)
        accept  = self.GOAL_DIST if is_last else self.WAYPOINT_DIST

        if dist < accept:
            self.wp_idx += 1
            if self.wp_idx >= len(self.waypoints):
                self.finish()
                return
            gx, gy = self.waypoints[self.wp_idx]
            dx, dy = gx - rx, gy - ry
            angle = math.atan2(dy, dx)
            err = self.wrap(angle - ryaw)

        cmd = Twist()

        if self.state == rotate_state_const:
            if abs(err) <= self.HEADING_THRESH:
                self.state = drive_state_const
            else:
                w = self.KP_ANGULAR * err
                w = max(-self.MAX_ANGULAR, min(self.MAX_ANGULAR, w))
                cmd.angular.z = w
                cmd.linear.x  = 0.05

        if self.state == drive_state_const:
            if abs(err) > self.REDRIVE_THRESH:
                self.state = rotate_state_const
            else:
                speed_scale = 1.0 - (abs(err) / self.REDRIVE_THRESH)
                speed_scale = max(0.4, speed_scale)
                cmd.linear.x  = self.MAX_LINEAR * speed_scale
                cmd.angular.z = 0.0

        self.cmd_pub.publish(cmd)
        self.publish_markers()

    def finish(self):
        self.state = done_state_const
        self.cmd_pub.publish(Twist())
        self.get_logger().info(f"DONE! Final energy: {self.energy:.4f}. Pose: {self.pose}")
        self.publish_markers()

    def publish_markers(self):
        ma = MarkerArray()
        ma.markers.append(self.line_strip(0, self.raw_path_world, r=0.0, g=1.0, b=0.0, w=0.05, ns="raw_path"))
        ma.markers.append(self.line_strip(1, self.pruned_path_world, r=0.0, g=0.0, b=1.0, w=0.10, ns="pruned_path"))
        if self.wp_idx < len(self.waypoints):
            wx, wy = self.waypoints[self.wp_idx]
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp    = self.get_clock().now().to_msg()
            m.ns = "goal"; m.id = 2
            m.type   = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = wx
            m.pose.position.y = wy
            m.pose.position.z = 0.1
            m.scale.x = m.scale.y = m.scale.z = 0.35
            m.color.r = 1.0; m.color.a = 1.0
            ma.markers.append(m)
        self.marker_pub.publish(ma)

    def line_strip(self, mid, points, r, g, b, w, ns):
        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp    = self.get_clock().now().to_msg()
        m.ns = ns; m.id = mid
        m.type   = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = w
        m.color.r = r; m.color.g = g; m.color.b = b; m.color.a = 1.0
        m.pose.orientation.w = 1.0
        for (wx, wy) in points:
            p = Point(); p.x = wx; p.y = wy; p.z = 0.05
            m.points.append(p)
        return m

    def wrap(self, a):
        while a >  math.pi:
            a -= 2 * math.pi
        while a < -math.pi:
            a += 2 * math.pi
        return a

def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
