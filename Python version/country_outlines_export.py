import pandas as pd
import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, MultiPolygon
import requests

def export_country_outlines(filename="country_outlines.csv"):
    """
    Downloads world country boundary polygons from GeoJSON, converts their exterior
    coordinates from (longitude, latitude) to 3D unit-sphere Cartesian coordinates
    (x, y, z), and exports the result to a CSV file.
    """
    # Fetch GeoJSON data containing country boundary geometries
    url = "https://raw.githubusercontent.com/datasets/geo-countries/main/data/countries.geojson"
    response = requests.get(url)
    response.raise_for_status()

    # Parse GeoJSON features into a GeoDataFrame
    world = gpd.GeoDataFrame.from_features(response.json()["features"])
    rows = []

    # Iterate through each country and extract exterior rings of its polygons
    for country_id, country in world.iterrows():
        geometry = country.geometry

        # Normalize single Polygon and MultiPolygon geometries into a list of polygons
        if isinstance(geometry, Polygon):
            polygons = [geometry]
        elif isinstance(geometry, MultiPolygon):
            polygons = list(geometry.geoms)
        else:
            # Skip non-polygonal geometries if present
            continue

        for part_id, polygon in enumerate(polygons):
            # Extract exterior boundary coordinates as (longitude, latitude) pairs
            coordinates = np.asarray(polygon.exterior.coords)

            longitude = coordinates[:, 0]
            latitude = coordinates[:, 1]

            # Convert degrees to radians for spherical-to-Cartesian conversion
            lat_rad = np.deg2rad(latitude)
            lon_rad = np.deg2rad(longitude)

            # Append each boundary vertex with both geographic and unit-sphere (x, y, z) coordinates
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

    # Write all collected boundary vertices to CSV
    pd.DataFrame(rows).to_csv(filename, index=False)

# Run export when script is executed
export_country_outlines("country_outlines.csv")