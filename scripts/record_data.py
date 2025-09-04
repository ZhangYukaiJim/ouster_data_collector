#!/home/yukai/ouster_ws/src/ouster-ros/.venv/bin/python

import rospy
import threading 
import open3d as o3d
from sensor_msgs.msg import PointCloud2
import pc_helper
import os
import json
import time
import numpy as np
import rospkg
import datetime
from realsense import Realsense
import cv2

class LidarDataCollector:
    def __init__(self): 
        self.curr_frame_pc = o3d.geometry.PointCloud()
        self.curr_timestamp = 0
        self.lock = threading.Lock()
        
    def update(self, data):
        with self.lock:
            if not isinstance(data, PointCloud2):
                rospy.logerr("Received data is not of type PointCloud2")
                return
            # Convert PointCloud2 to Open3D PointCloud
            elif data.width == 0 or data.height == 0:
                rospy.logwarn("Received empty PointCloud2 message")
                return
            else:
                self.curr_frame_pc = pc_helper.point_cloud2_to_open3d(data)
                self.curr_timestamp = data.header.stamp.to_sec()


class SingleFrameDataCollector:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.lidar1_collector = LidarDataCollector()
        self.count = 0
        self.rs = Realsense(os.path.join(rospkg.RosPack().get_path('ouster_ros'), "config", "realsense_default_config.json"))
        self.rs.start()

    def callback_lidar1(self, data):
        self.lidar1_collector.update(data)
        self.save_current_frame_data()  # Automatically save data when new lidar1 data is received

    def save_current_frame_data(self):
        rospy.loginfo("Saving current frame data...")
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        # Create a new folder under save_dir named by the current count
        current_save_dir = os.path.join(self.save_dir, f"frame_{self.count}")
        if not os.path.exists(current_save_dir):
            os.makedirs(current_save_dir)
        self.count += 1
        
        
        # Save individual point clouds
        lidar1_filename = os.path.join(current_save_dir, "lidar1_frame.ply") 
        rgb_filename = os.path.join(current_save_dir, "rgb_frame.png")

        # Deep copy the point clouds with associated locks to avoid race conditions
        with self.lidar1_collector.lock:
            lidar1_frame_pc = o3d.geometry.PointCloud(self.lidar1_collector.curr_frame_pc)
        # Save individual point clouds
        o3d.io.write_point_cloud(lidar1_filename, lidar1_frame_pc)
        # Save RGB frame
        rgb_frame = self.rs.getFrame(need_point_cloud=True)["color"]
        cv2.imwrite(rgb_filename, rgb_frame)
        
        # Save timestamps
        timestamp_data = {
            "lidar1_timestamp": self.lidar1_collector.curr_timestamp,
            "rgb_timestamp": self.rs.getFrame(need_point_cloud=True)["time_stamp"],
            # "lidar2_timestamp": self.lidar2_collector.curr_timestamp,
            # "timestamp_difference": abs(self.lidar1_collector.curr_timestamp - self.lidar2_collector.curr_timestamp),
            "current_time": time.time()
        }
        timestamp_filename = os.path.join(current_save_dir, "timestamps.json")
        with open(timestamp_filename, 'w') as json_file:
            json.dump(timestamp_data, json_file, indent=4)

        rospy.loginfo(f"Data saved to {self.save_dir}")

    def main(self):
        rospy.init_node('collect_single_frame_data', anonymous=True)
        rospy.Subscriber("/ouster/points", PointCloud2, self.callback_lidar1)
        # rospy.Subscriber("unitree_lidar2/unilidar/cloud", PointCloud2, self.callback_lidar2)
        rospy.spin()
        
        
if __name__ == "__main__":    
    save_dir = os.path.join(rospkg.RosPack().get_path('ouster_ros'), "data", datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    collector = SingleFrameDataCollector(save_dir)
    collector.main()