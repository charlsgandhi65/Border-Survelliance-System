import os
from typing import Optional

import geopandas as gpd
from shapely.geometry import Point


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GEO_DIR = os.path.join(BASE_DIR, "geo")
TARGET_CRS = "EPSG:4326"
DISTANCE_CRS = "EPSG:3857"


def _load_geojson(file_name: str) -> gpd.GeoDataFrame:
	file_path = os.path.join(GEO_DIR, file_name)
	geo_df = gpd.read_file(file_path)
	if geo_df.crs is None:
		geo_df = geo_df.set_crs(TARGET_CRS)
	elif str(geo_df.crs).upper() != TARGET_CRS:
		geo_df = geo_df.to_crs(TARGET_CRS)
	return geo_df


INDIA_GDF = None
INDIA_NEIGHBORS_GDF = None
INDIA_BORDER_LINES_GDF = None
INDIA_NEIGHBORS_PROJECTED = None
INDIA_BORDER_LINES_PROJECTED = None
BORDER_GEOMETRY = None

COUNTRY_NAME_KEYS = [
	"name",
	"NAME",
	"admin",
	"ADMIN",
	"name_long",
	"NAME_LONG",
	"country",
	"COUNTRY",
	"sovereignt",
	"SOVEREIGNT",
	"adm0_left",
	"ADM0_LEFT",
	"adm0_name",
	"ADM0_NAME",
	"adm0_a3",
	"ADM0_A3",
]

try:
	INDIA_GDF = _load_geojson("india.geojson")
	INDIA_NEIGHBORS_GDF = _load_geojson("india_neighbors.geojson")
	# Filter out India from neighbors by all possible name keys
	for key in COUNTRY_NAME_KEYS:
		if key in INDIA_NEIGHBORS_GDF.columns:
			try:
				INDIA_NEIGHBORS_GDF = INDIA_NEIGHBORS_GDF[INDIA_NEIGHBORS_GDF[key].astype(str).str.strip().str.upper() != "INDIA"]
			except Exception:
				# If conversion or string ops fail for a column, skip that key
				continue
	INDIA_BORDER_LINES_GDF = _load_geojson("india_border_lines.geojson")

	INDIA_NEIGHBORS_PROJECTED = INDIA_NEIGHBORS_GDF.to_crs(DISTANCE_CRS)
	INDIA_BORDER_LINES_PROJECTED = INDIA_BORDER_LINES_GDF.to_crs(DISTANCE_CRS)
	BORDER_GEOMETRY = INDIA_BORDER_LINES_PROJECTED.geometry.unary_union
except Exception:
	# Keep module import-safe and return None geo values when geospatial assets fail to load.
	INDIA_GDF = None
	INDIA_NEIGHBORS_GDF = None
	INDIA_BORDER_LINES_GDF = None
	INDIA_NEIGHBORS_PROJECTED = None
	INDIA_BORDER_LINES_PROJECTED = None
	BORDER_GEOMETRY = None

COUNTRY_NAME_KEYS = [
	"name",
	"NAME",
	"admin",
	"ADMIN",
	"name_long",
	"NAME_LONG",
	"country",
	"COUNTRY",
	"sovereignt",
	"SOVEREIGNT",
	"adm0_left",
	"ADM0_LEFT",
	"adm0_name",
	"ADM0_NAME",
	"adm0_a3",
	"ADM0_A3",
]


def _country_name(row) -> str:
	for key in COUNTRY_NAME_KEYS:
		if key in row and row[key] is not None:
			value = str(row[key]).strip()
			if value:
				return value
	return "Unknown"


def _to_float(value) -> Optional[float]:
	try:
		return float(value)
	except (TypeError, ValueError):
		return None


def get_geo_info(lat, lon) -> dict:
	default_result = {
		"distance_from_border": None,
		"nearest_country": None,
		"latitude": None,
		"longitude": None,
	}

	latitude = _to_float(lat)
	longitude = _to_float(lon)
	if latitude is None or longitude is None:
		return default_result
	if INDIA_NEIGHBORS_PROJECTED is None or BORDER_GEOMETRY is None:
		return default_result

	try:
		point = Point(longitude, latitude)
		point_projected = gpd.GeoSeries([point], crs=TARGET_CRS).to_crs(DISTANCE_CRS).iloc[0]

		# Distance from border (always use border lines)
		distance_meters = point_projected.distance(BORDER_GEOMETRY)
		distance_km = round(float(distance_meters) / 1000.0, 3)

		# Nearest country (never India)
		nearest_country_name = None
		nearest_country_distance = None
		for _, neighbor_row in INDIA_NEIGHBORS_PROJECTED.iterrows():
			neighbor_geometry = neighbor_row.geometry
			if neighbor_geometry is None or neighbor_geometry.is_empty:
				continue
			boundary_geometry = neighbor_geometry.boundary
			candidate_distance = float(point_projected.distance(boundary_geometry))
			if nearest_country_distance is None or candidate_distance < nearest_country_distance:
				nearest_country_distance = candidate_distance
				nearest_country_name = _country_name(neighbor_row)

		return {
			"distance_from_border": distance_km,
			"nearest_country": nearest_country_name,
			"latitude": latitude,
			"longitude": longitude,
		}
	except Exception:
		return default_result
