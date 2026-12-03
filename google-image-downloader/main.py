from pathlib import Path
from util.tiles_coordinate_calculator import get_tiles_in_city
from util.google_map_tiles_downloader import GoogleMapTilesDownloader

# ダウンロードする地域（"浦安市".etc）
CITY = "酒々井町"
ZOOM_LEVEL = 20

HDD_ROOT = Path("/Volumes/HDPH-UTV")
# SSD_ROOT = Path("/Volumes/T7 Touch")
OUTPUT_ROOT = HDD_ROOT / "Google/1_google-satellite-image"
CHECK_START = "all"
MAX_TILES = "99800"

def main():
    tiles = get_tiles_in_city(CITY, ZOOM_LEVEL)

    output_dir = OUTPUT_ROOT / f"{CITY}_downloading"
    downloader = GoogleMapTilesDownloader(str(output_dir))
    
    downloader.download_tiles(tiles, ZOOM_LEVEL, CHECK_START, MAX_TILES)

if __name__ == "__main__":
    main()