from pathlib import Path
from util.tiles_coordinate_calculator import get_tiles_in_city
from util.google_map_tiles_downloader import GoogleMapTilesDownloader

HDD_ROOT = Path("/Volumes/HDPH-UTV")
# SSD_ROOT = Path("/Volumes/T7 Touch")
OUTPUT_ROOT = HDD_ROOT / "Google/1_google-satellite-image"
CHECK_START = "all"
MAX_TILES = "99800"

def main():
    city_name = "酒々井町"
    zoom_level = 20
    
    tiles = get_tiles_in_city(city_name, zoom_level)

    output_dir = OUTPUT_ROOT / f"{city_name}_downloading"
    downloader = GoogleMapTilesDownloader(str(output_dir))
    
    downloader.download_tiles(tiles, zoom_level, CHECK_START, MAX_TILES)

if __name__ == "__main__":
    main()