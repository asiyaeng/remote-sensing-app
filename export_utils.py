import rasterio
from rasterio.transform import from_bounds
import geopandas as gpd
from shapely.geometry import Polygon
import numpy as np
import cv2

def export_geotiff(change_map, output_path, bounds=None, crs="EPSG:4326"):
    height, width = change_map.shape
    transform = from_bounds(*bounds, width, height) if bounds else rasterio.transform.from_origin(0,0,1,-1)
    with rasterio.open(output_path, 'w', driver='GTiff', height=height, width=width,
                       count=1, dtype=change_map.dtype, crs=crs, transform=transform) as dst:
        dst.write(change_map, 1)
    return output_path

def export_geojson(change_mask, output_path, bounds=None, crs="EPSG:4326", min_area=100):
    contours, _ = cv2.findContours(change_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for c in contours:
        if cv2.contourArea(c) > min_area:
            coords = [(int(x), int(y)) for [x,y] in c.squeeze()]
            polygons.append(Polygon(coords))
    gdf = gpd.GeoDataFrame(geometry=polygons, crs=crs)
    gdf.to_file(output_path, driver="GeoJSON")
    return output_path, len(polygons)