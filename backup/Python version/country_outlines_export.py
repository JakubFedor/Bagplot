import pandas as pd
import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, MultiPolygon
import requests

def export_country_outlines(filename="country_outlines.csv"):
    url = "https://raw.githubusercontent.com/datasets/geo-countries/main/data/countries.geojson"
    response = requests.get(url)
    response.raise_for_status()

    world = gpd.GeoDataFrame.from_features(response.json()["features"])
    rows = []

    for country_id, country in world.iterrows():
        geometry = country.geometry

        if isinstance(geometry, Polygon):
            polygons = [geometry]
        elif isinstance(geometry, MultiPolygon):
            polygons = list(geometry.geoms)
        else:
            continue

        for part_id, polygon in enumerate(polygons):
            coordinates = np.asarray(polygon.exterior.coords)

            longitude = coordinates[:, 0]
            latitude = coordinates[:, 1]

            lat_rad = np.deg2rad(latitude)
            lon_rad = np.deg2rad(longitude)

            rows.extend({
                "country_id": country_id,
                "part_id": part_id,
                "order": point_id,
                "longitude": lon,
                "latitude": lat,
                "x": np.cos(lat_rad[point_id]) * np.cos(lon_rad[point_id]),
                "y": np.cos(lat_rad[point_id]) * np.sin(lon_rad[point_id]),
                "z": np.sin(lat_rad[point_id])
            } for point_id, (lon, lat) in enumerate(zip(longitude, latitude)))

    pd.DataFrame(rows).to_csv(filename, index=False)

export_country_outlines("country_outlines.csv")