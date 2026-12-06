"""
Sentinel-2 downloader, VERSION 2 (more regions, better projection).

What changed from version 1:
  1. 26 regions instead of 8: several per land-cover type.
  2. Each tile is exported in its own UTM projection (Sentinel-2's native grid)
     instead of latitude/longitude (EPSG:4326). The old export stretched the
     image east-west, which repeats some pixel columns. UTM keeps the original
     pixels.
  3. Files go to a NEW Drive folder, SRM_Sentinel2_v2, so nothing old is touched.

Everything else is the same: L2A data, bands B2/B3/B4/B8, January-March 2026,
under 20% cloud, SCL cloud mask, median composite, 10 m.

Run:
    python3 download_sentinel2_gee_v2.py

Then watch https://code.earthengine.google.com/tasks . When all tasks are
COMPLETED, download the files from the Drive folder SRM_Sentinel2_v2 into a
NEW folder on your Mac:
    ~/Documents/Sara/College/SRM/data/raw_tiles_v2/

NOTE: the coordinates were chosen from general knowledge of each place and
have not been checked on a map. After downloading, look at the tiles (the
collage figure) and drop any that do not show what the label says.
"""

import ee

ee.Initialize(project="lowtohighsatelliteimage")

# name -> [min_lon, min_lat, max_lon, max_lat]
REGIONS = {
    # ---- urban ----
    "delhi_urban":          [77.15, 28.55, 77.25, 28.65],   # same box as version 1
    "mumbai_coastal":       [72.82, 19.05, 72.92, 19.15],   # same box as version 1
    "bengaluru_urban":      [77.55, 12.93, 77.65, 13.03],   # approximate: v1 box not on file
    "hyderabad_urban":      [78.40, 17.35, 78.55, 17.50],
    "ahmedabad_urban":      [72.50, 22.95, 72.65, 23.10],
    "jaipur_urban":         [75.72, 26.85, 75.87, 27.00],
    "chennai_urban":        [80.15, 12.95, 80.30, 13.10],
    "ludhiana_urban":       [75.80, 30.85, 75.90, 30.95],   # v1 "punjab_farmland" box (it is mostly city)
    # ---- farmland ----
    "mandya_farmland":      [76.85, 12.48, 77.00, 12.60],   # approximate: v1 box not on file
    "punjab_farmland":      [75.95, 30.35, 76.10, 30.50],   # rural Punjab, between Sangrur and Patiala
    "haryana_farmland":     [76.75, 29.75, 76.90, 29.90],   # west of Karnal
    "godavari_farmland":    [81.75, 16.60, 81.90, 16.75],   # Godavari delta rice fields
    "up_farmland":          [80.20, 27.20, 80.35, 27.35],   # Ganga plain, Uttar Pradesh
    # ---- desert / dry land ----
    "jaisalmer_desert":     [70.85, 26.85, 70.95, 26.95],   # same box as version 1
    "bikaner_desert":       [72.80, 27.60, 72.95, 27.75],   # Thar dunes
    "barmer_desert":        [71.00, 25.90, 71.15, 26.05],
    # ---- forest ----
    "corbett_forest":       [78.75, 29.45, 78.90, 29.55],   # same box as version 1
    "westernghats_forest":  [75.10, 13.20, 75.25, 13.35],   # Kudremukh area
    "kanha_forest":         [80.55, 22.25, 80.70, 22.40],
    "melghat_forest":       [77.15, 21.40, 77.30, 21.55],
    "nagarhole_forest":     [76.10, 11.95, 76.25, 12.10],
    # ---- water / coast ----
    "chilika_water":        [85.25, 19.65, 85.40, 19.75],   # same box as version 1
    "vembanad_water":       [76.30,  9.55, 76.45,  9.70],   # Kerala backwaters
    "pulicat_water":        [80.15, 13.50, 80.30, 13.65],   # Pulicat lagoon
    "sundarbans_water":     [88.70, 21.85, 88.85, 22.00],   # mangroves and tidal channels
    "nagarjunasagar_water": [79.20, 16.50, 79.35, 16.65],   # reservoir
}

START_DATE = "2026-01-01"
END_DATE = "2026-03-31"
MAX_CLOUD_PCT = 20
BANDS = ["B2", "B3", "B4", "B8"]
SCALE_M = 10
DRIVE_FOLDER = "SRM_Sentinel2_v2"


def mask_clouds(image):
    scl = image.select("SCL")
    good = scl.remap([4, 5, 6, 7], [1, 1, 1, 1], 0)   # vegetation, bare soil, water, unclassified
    return image.updateMask(good)


def utm_epsg(bbox):
    """EPSG code of the UTM zone at the centre of the box (northern hemisphere)."""
    centre_lon = (bbox[0] + bbox[2]) / 2.0
    zone = int((centre_lon + 180) // 6) + 1
    return "EPSG:%d" % (32600 + zone)


def export_region(name, bbox):
    region = ee.Geometry.Rectangle(bbox)
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(START_DATE, END_DATE)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
        .map(mask_clouds)
    )
    count = collection.size().getInfo()
    if count == 0:
        print("[SKIP] %s: no images found." % name)
        return
    crs = utm_epsg(bbox)
    print("[OK]   %-22s %3d images, %s, queuing export..." % (name, count, crs))
    task = ee.batch.Export.image.toDrive(
        image=collection.median().select(BANDS),
        description="S2v2_%s" % name,
        folder=DRIVE_FOLDER,
        fileNamePrefix="S2_%s" % name,
        region=region,
        scale=SCALE_M,
        crs=crs,
        maxPixels=1e9,
    )
    task.start()


if __name__ == "__main__":
    print("Exporting %d regions to Drive folder '%s'...\n" % (len(REGIONS), DRIVE_FOLDER))
    for name, bbox in REGIONS.items():
        export_region(name, bbox)
    print("\nAll tasks queued. Track them at https://code.earthengine.google.com/tasks")
    print("When done, download the files into data/raw_tiles_v2/ on your Mac.")
