import cv2
import numpy as np
import yaml

def read_map_yaml(yaml_path):
    with open(yaml_path, "r") as file:
        data = yaml.safe_load(file)
    return data

class GridMap:
    def __init__(self, image_path, yaml_path, cell_resolution=0.2, inflation_radius_m = 0.65):
        self.cell_res  = cell_resolution
        self.inflate_r = inflation_radius_m
        self.img_res = read_map_yaml(yaml_path)["resolution"]
        self.origin_x = read_map_yaml(yaml_path)["origin"][0]
        self.origin_y = read_map_yaml(yaml_path)["origin"][1]
        self.world_size = 16.0

        raw = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        self.img_h, self.img_w = raw.shape
        self.raw_pixel_grid = (raw < 128).astype(np.uint8)
        self.grid_w = int(self.world_size / self.cell_res)
        self.grid_h = int(self.world_size / self.cell_res)
        raw_resized = cv2.resize(self.raw_pixel_grid, (self.grid_w, self.grid_h), interpolation=cv2.INTER_NEAREST)
        self.raw_grid = raw_resized
        inflation_cells = int(np.ceil(inflation_radius_m / cell_resolution))
        kernel_size = 2 * inflation_cells + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        self.grid = cv2.dilate(raw_resized, kernel, iterations=1)

    def world_to_cell(self, wx, wy):
        col = int((wx - self.origin_x) / self.cell_res)
        row = int((self.world_size - (wy - self.origin_y)) / self.cell_res)
        col = max(0, min(self.grid_w - 1, col))
        row = max(0, min(self.grid_h - 1, row))
        return col, row

    def cell_to_world(self, col, row):
        wx = self.origin_x + col * self.cell_res + self.cell_res / 2.0
        wy = self.origin_y + self.world_size - row * self.cell_res - self.cell_res / 2.0
        return wx, wy

    def world_to_pixel(self, wx, wy):
        px = int((wx - self.origin_x) / self.img_res)
        py = int(self.img_h - (wy - self.origin_y) / self.img_res)
        px = max(0, min(self.img_w - 1, px))
        py = max(0, min(self.img_h - 1, py))
        return px, py
