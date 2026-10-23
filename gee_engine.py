
import ee
import json
import streamlit as st
from PIL import Image
import requests
import io


def initialize_earth_engine():
    """Initialize Earth Engine using Streamlit Cloud secrets."""
    service_account_info = json.loads(
        st.secrets["GCP_SERVICE_ACCOUNT"]
    )

    credentials = ee.ServiceAccountCredentials(
        service_account_info["client_email"],
        key_data=json.dumps(service_account_info)
    )

    ee.Initialize(
        credentials=credentials,
        project="earthengine-512413"
    )


initialize_earth_engine()


def fetch_live_sentinel_tile(
    lat,
    lon,
    start_date="2025-01-01",
    end_date="2026-10-01",
    buffer_km=3
):
    """Fetch Sentinel-2 imagery from Google Earth Engine."""

    point = ee.Geometry.Point([lon, lat])
    region = point.buffer(buffer_km * 1000).bounds()

    s2_collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(
            ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20)
        )
        .median()
    )

    vis_params = {
        "bands": ["B4", "B3", "B2"],
        "min": 0,
        "max": 3000,
        "gamma": 1.4
    }

    url = s2_collection.getThumbURL({
        "region": region,
        "dimensions": 512,
        "format": "png",
        **vis_params
    })

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    img = Image.open(
        io.BytesIO(response.content)
    ).convert("RGB")

    return img
