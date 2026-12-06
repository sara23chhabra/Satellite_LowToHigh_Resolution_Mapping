"""
Bulk Sentinel-2 downloader for the Super-Resolution Mapping (SRM) project.

What this does:
- Defines several regions of interest (edit these to your own areas)
- Filters Sentinel-2 L2A imagery by date range and cloud cover
- Takes the least-cloudy median composite for each region
- Exports 4 bands (Blue, Green, Red, NIR) at native 10m resolution
  as GeoTIFFs to your Google Drive

Setup (one-time):
    pip install earthengine-api geemap
    python -c "import ee; ee.Authenticate()"   # opens a browser login once

Then just run:
    python download_sentinel2_gee.py

After it finishes, check the Earth Engine "Tasks" tab at
https://code.earthengine.google.com/tasks to watch progress,
or just wait — files land in your Google Drive under the
folder name given below.
"""

import ee

# ---- 1. Initialize (replace with your own GEE project id) ----
ee.Initialize(project="lowtohighsatelliteimage")

# ---- 2. Define your regions of interest ----
# Format: name -> [min_lon, min_lat, max_lon, max_lat]
# Pick a few varied areas: urban, farmland, mixed/coastal, etc.
REGIONS = {
    "delhi_urban":        [77.15, 28.55, 77.25, 28.65],   # dense grid-pattern city
    "punjab_farmland":    [75.80, 30.85, 75.90, 30.95],   # Ludhiana area, geometric crop fields
    "jaisalmer_desert":   [70.85, 26.85, 70.95, 26.95],   # Thar Desert, near-permanent clear skies
    "chilika_water":      [85.25, 19.65, 85.40, 19.75],   # Chilika Lake, Odisha - lagoon edges
    "corbett_forest":     [78.75, 29.45, 78.90, 29.55],   # Corbett National Park, dense forest
    "mumbai_coastal":     [72.82, 19.05, 72.92, 19.15],   # dense urban + coastline mix
}

# ---- 3. Search parameters ----
START_DATE = "2026-01-01"
END_DATE = "2026-03-31"       # pick a dry-season window for your area
MAX_CLOUD_PCT = 20            # % cloud cover filter
BANDS = ["B2", "B3", "B4", "B8"]  # Blue, Green, Red, NIR (all native 10m)
SCALE_M = 10                  # native Sentinel-2 resolution for these bands
DRIVE_FOLDER = "SRM_Sentinel2"  # folder created in your Google Drive

# ---- 4. Cloud mask using the Scene Classification Layer (SCL) ----
def mask_clouds(image):
    scl = image.select("SCL")
    # Keep only: vegetation(4), bare soil(5), water(6), unclassified(7)
    # Drop: cloud shadow(3), cloud medium(8), cloud high(9), cirrus(10), snow(11)
    good_pixels = scl.remap([4, 5, 6, 7], [1, 1, 1, 1], 0)
    return image.updateMask(good_pixels)


def build_composite(region_geom):
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region_geom)
        .filterDate(START_DATE, END_DATE)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
        .map(mask_clouds)
    )
    count = collection.size().getInfo()
    if count == 0:
        return None, 0
    composite = collection.median().select(BANDS)
    return composite, count


def export_region(name, bbox):
    region = ee.Geometry.Rectangle(bbox)
    composite, n_images = build_composite(region)

    if composite is None:
        print(f"[SKIP] {name}: no images found for given date range/cloud filter.")
        return

    print(f"[OK]   {name}: {n_images} images found, queuing export...")

    task = ee.batch.Export.image.toDrive(
        image=composite,
        description=f"S2_{name}",
        folder=DRIVE_FOLDER,
        fileNamePrefix=f"S2_{name}",
        region=region,
        scale=SCALE_M,
        crs="EPSG:4326",
        maxPixels=1e9,
    )
    task.start()
    print(f"       -> task started: {task.id}")


if __name__ == "__main__":
    print(f"Exporting {len(REGIONS)} region(s) to Drive folder '{DRIVE_FOLDER}'...\n")
    for name, bbox in REGIONS.items():
        export_region(name, bbox)

    print(
        "\nAll tasks queued. Track progress at "
        "https://code.earthengine.google.com/tasks\n"
        "Files will appear in your Google Drive once each task completes "
        "(usually a few minutes per region)."
    )
