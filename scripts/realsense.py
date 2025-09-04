#!/home/yukai/ouster_ws/src/ouster-ros/.venv/bin/python
import cv2
import numpy as np
import pyrealsense2
import json


class Realsense:
    def __init__(self, config_path):
        self.pipeline = pyrealsense2.pipeline()
        self.config = pyrealsense2.config()
        self.jsonObj = json.load(open(config_path))
        width = int(self.jsonObj["viewer"]["stream-width"])
        height = int(self.jsonObj["viewer"]["stream-height"])
        fps = int(self.jsonObj["viewer"]["stream-fps"])
        self.config.enable_stream(
            pyrealsense2.stream.depth, width, height, pyrealsense2.format.z16, 30
        )
        self.config.enable_stream(
            pyrealsense2.stream.color, width, height, pyrealsense2.format.bgr8, 30
        )
        self.config.enable_stream(pyrealsense2.stream.accel)
        # alignment
        align_to = pyrealsense2.stream.color
        self.align = pyrealsense2.align(align_to)
        self.filters = [pyrealsense2.spatial_filter(), pyrealsense2.temporal_filter()]

    def __del__(self):
        pass

    def start(self):
        cfg = self.pipeline.start(self.config)
        # load configuration
        device = cfg.get_device()
        # advnc_mode = pyrealsense2.rs400_advanced_mode(device)
        # advnc_mode.load_json(str(self.jsonObj).replace("'", '"'))
        # get rgb camera intrinsics
        profile = self.pipeline.get_active_profile()
        rgb_cam_profile = pyrealsense2.video_stream_profile(
            profile.get_stream(pyrealsense2.stream.color)
        )
        self.color_intrinsics = rgb_cam_profile.get_intrinsics()

    def stop(self):
        self.pipeline.stop()

    def getFrame(self, need_point_cloud=False):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        if not depth_frame or not color_frame:
            return None

        # post processing of depth image
        for filter in self.filters:
            depth_frame = filter.process(depth_frame)

        color_img = np.asanyarray(color_frame.get_data())
        depth_img = np.asanyarray(depth_frame.get_data())
        ret_dict = dict()
        ret_dict["depth"] = depth_img
        ret_dict["color"] = color_img
        ret_dict["time_stamp"] = frames.get_timestamp()

        return ret_dict