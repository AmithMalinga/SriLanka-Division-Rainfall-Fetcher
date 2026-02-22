"""
================================================================================
  Sri Lanka Division Rainfall Fetcher
================================================================================
  Reads a CSV with 'division' and 'date' columns.
  For each row:
    1. Geocodes the division name → longitude, latitude (using Nominatim/OSM)
    2. Fetches daily precipitation from NASA POWER API
    3. Writes enriched results to output CSV

  Input CSV columns  : division, date  (date format: YYYY-MM-DD)
  Output CSV columns : division, date, latitude, longitude, rainfall_mm_per_day

  Usage:
    python rainfall_fetcher.py --input input.csv --output output.csv

  Dependencies:
    pip install pandas requests geopy tqdm
================================================================================
"""

import argparse
import time
import sys
import logging
from pathlib import Path

import pandas as pd
import requests
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
from tqdm import tqdm

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
NASA_API_BASE = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_PARAMETER = "PRECTOTCORR"        # Precipitation Corrected (mm/day)
NASA_COMMUNITY  = "RE"                # Renewable Energy community dataset
GEOCODE_DELAY   = 1.1                 # seconds between geocode requests (OSM ToS)
NASA_DELAY      = 0.5                 # seconds between NASA API requests
GEOCODE_RETRIES = 3

# ── Known Sri Lanka division coordinates (cache / fallback) ────────────────────
# Covers many common GN/DS divisions. The script will still try live geocoding
# first; this dict is used as a fallback when geocoding fails.
KNOWN_DIVISIONS: dict[str, tuple[float, float]] = {
    # format: "division name lowercase": (latitude, longitude)
    "colombo":          (6.9271,  79.8612),
    "kandy":            (7.2906,  80.6337),
    "galle":            (6.0535,  80.2210),
    "jaffna":           (9.6615,  80.0255),
    "trincomalee":      (8.5874,  81.2152),
    "batticaloa":       (7.7102,  81.6924),
    "anuradhapura":     (8.3114,  80.4037),
    "polonnaruwa":      (7.9403,  81.0188),
    "badulla":          (6.9934,  81.0550),
    "ratnapura":        (6.6828,  80.3992),
    "kurunegala":       (7.4867,  80.3647),
    "matara":           (5.9549,  80.5550),
    "hambantota":       (6.1241,  81.1185),
    "matale":           (7.4675,  80.6234),
    "nuwara eliya":     (6.9497,  80.7891),
    "kegalle":          (7.2513,  80.3464),
    "kalutara":         (6.5854,  79.9607),
    "gampaha":          (7.0917,  80.0000),
    "puttalam":         (8.0362,  79.8283),
    "mannar":           (8.9810,  79.9044),
    "vavuniya":         (8.7514,  80.4971),
    "mullaitivu":       (9.2671,  80.8128),
    "kilinochchi":      (9.3803,  80.4036),
    "ampara":           (7.2983,  81.6724),
    "moneragala":       (6.8728,  81.3494),
    "nuwara eliya":     (6.9497,  80.7891),
    "galewela":         (7.7500,  80.6000),
    "dambulla":         (7.8731,  80.6517),
    "sigiriya":         (7.9570,  80.7603),
    "negombo":          (7.2083,  79.8358),
    "panadura":         (6.7133,  79.9019),
    "moratuwa":         (6.7726,  79.8820),
    "dehiwala":         (6.8531,  79.8644),
    "nugegoda":         (6.8728,  79.8989),
    "homagama":         (6.8424,  80.0019),
    "avissawella":      (6.9487,  80.2181),
    "kaduwela":         (6.9372,  79.9886),
    "kolonnawa":        (6.9176,  79.9155),
    "kelaniya":         (6.9557,  79.9214),
    "wattala":          (6.9897,  79.8897),
    "ja-ela":           (7.0747,  79.8911),
    "katana":           (7.1194,  79.9153),
    "minuwangoda":      (7.1681,  79.9483),
    "divulapitiya":     (7.2231,  80.0333),
    "mirigama":         (7.2483,  80.1083),
    "attanagalla":      (7.1556,  80.0750),
    "dompe":            (7.0667,  80.0500),
    "biyagama":         (6.9547,  79.9742),
    "mahara":           (7.0153,  79.9767),
    "gampaha":          (7.0917,  80.0000),
    "katunayake":       (7.1694,  79.8861),
    "seeduwa":          (7.1422,  79.8867),
    "ekala":            (7.1000,  79.9167),
    "ragama":           (7.0342,  79.9242),
    "yatiyanthota":     (6.8167,  80.3833),
    "ruwanwella":       (6.9167,  80.2667),
    "hanwella":         (6.9000,  80.0833),
    "seethawaka":       (6.9333,  80.1333),
}


# ══════════════════════════════════════════════════════════════════════════════
#  GEOCODING
# ══════════════════════════════════════════════════════════════════════════════

class DivisionGeocoder:
    """Geocodes Sri Lanka division names → (lat, lon)."""

    def __init__(self):
        self.geolocator = Nominatim(
            user_agent="sri_lanka_rainfall_fetcher/1.0",
            timeout=10,
        )
        self._cache: dict[str, tuple[float, float] | None] = {}

    def geocode(self, division: str) -> tuple[float, float] | None:
        """Returns (latitude, longitude) or None if not found."""
        key = division.strip().lower()

        if key in self._cache:
            return self._cache[key]

        #Check known-divisions dictionary first
        if key in KNOWN_DIVISIONS:
            log.info(f"  [{division}] → using built-in coordinates")
            self._cache[key] = KNOWN_DIVISIONS[key]
            return KNOWN_DIVISIONS[key]

        # 2️⃣  Live geocoding via Nominatim (OpenStreetMap)
        queries = [
            f"{division}, Sri Lanka",
            f"{division} division, Sri Lanka",
            f"{division} district, Sri Lanka",
        ]
        for attempt, query in enumerate(queries, 1):
            for retry in range(GEOCODE_RETRIES):
                try:
                    time.sleep(GEOCODE_DELAY)
                    location = self.geolocator.geocode(query, country_codes="lk")
                    if location:
                        result = (location.latitude, location.longitude)
                        log.info(f"  [{division}] → ({result[0]:.4f}, {result[1]:.4f}) via '{query}'")
                        self._cache[key] = result
                        return result
                    break  # no result for this query, try next
                except (GeocoderTimedOut, GeocoderServiceError) as e:
                    if retry < GEOCODE_RETRIES - 1:
                        log.warning(f"  Geocoder error ({e}), retrying {retry+1}/{GEOCODE_RETRIES}...")
                        time.sleep(2 ** retry)
                    else:
                        log.error(f"  Geocoder failed after {GEOCODE_RETRIES} retries for '{query}'")

        log.warning(f"  [{division}] → NOT FOUND (will be blank in output)")
        self._cache[key] = None
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  NASA POWER API
# ══════════════════════════════════════════════════════════════════════════════

def fetch_nasa_rainfall(lat: float, lon: float, date_str: str) -> float | None:
    """
    Fetches daily precipitation (mm/day) from NASA POWER API.

    Args:
        lat      : latitude
        lon      : longitude
        date_str : date in YYYYMMDD format

    Returns:
        precipitation in mm/day, or None on error
    """
    params = {
        "parameters": NASA_PARAMETER,
        "community":  NASA_COMMUNITY,
        "longitude":  round(lon, 4),
        "latitude":   round(lat, 4),
        "start":      date_str,
        "end":        date_str,
        "format":     "JSON",
    }

    for attempt in range(3):
        try:
            time.sleep(NASA_DELAY)
            resp = requests.get(NASA_API_BASE, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            rainfall = data["properties"]["parameter"][NASA_PARAMETER][date_str]
            # NASA uses -999 as fill/missing value
            if rainfall == -999.0:
                log.warning(f"  NASA returned fill value (-999) for ({lat}, {lon}) on {date_str}")
                return None
            return round(rainfall, 4)
        except requests.exceptions.HTTPError as e:
            log.error(f"  NASA HTTP error: {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)
        except (KeyError, ValueError) as e:
            log.error(f"  NASA response parse error: {e}")
            return None
        except requests.exceptions.RequestException as e:
            log.error(f"  NASA request error: {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)

    return None


# ══════════════════════════════════════════════════════════════════════════════
#  DATE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def parse_date(date_val) -> str | None:
    """
    Parses a date value and returns a string in YYYYMMDD format for the NASA API.
    Accepts: YYYY-MM-DD, DD/MM/YYYY, DD-MM-YYYY, YYYYMMDD, pandas Timestamp, etc.
    """
    if pd.isna(date_val):
        return None

    if isinstance(date_val, pd.Timestamp):
        return date_val.strftime("%Y%m%d")

    date_str = str(date_val).strip()

    formats = [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d-%m-%Y",
        "%Y%m%d",
        "%Y/%m/%d",
        "%d.%m.%Y",
    ]
    for fmt in formats:
        try:
            return pd.to_datetime(date_str, format=fmt).strftime("%Y%m%d")
        except ValueError:
            continue

    # Last resort: let pandas auto-detect
    try:
        return pd.to_datetime(date_str).strftime("%Y%m%d")
    except Exception:
        log.error(f"  Cannot parse date: '{date_val}'")
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def process_csv(input_path: str, output_path: str,
                division_col: str = "division",
                date_col: str = "date") -> None:
    """
    Main processing function.

    Args:
        input_path   : path to input CSV
        output_path  : path to write output CSV
        division_col : name of the division column in input CSV
        date_col     : name of the date column in input CSV
    """
    # ── Load input ─────────────────────────────────────────────────────────────
    input_file = Path(input_path)
    if not input_file.exists():
        log.error(f"Input file not found: {input_path}")
        sys.exit(1)

    log.info(f"Reading input: {input_path}")
    df = pd.read_csv(input_path)

    # Normalize column names (strip whitespace, lowercase)
    df.columns = [c.strip() for c in df.columns]

    # Auto-detect columns if needed
    col_aliases = {
        "division":  ["division", "gn_division", "gn division", "gnivision",
                      "ds_division", "ds division", "area", "location", "name"],
        "date":      ["date", "incident_date", "event_date", "day", "recorded_date"],
    }

    def find_col(target_name: str, aliases: list[str]) -> str:
        if target_name in df.columns:
            return target_name
        for alias in aliases:
            for col in df.columns:
                if col.strip().lower() == alias:
                    return col
        return target_name  # will raise a clear error below

    division_col = find_col(division_col, col_aliases["division"])
    date_col     = find_col(date_col,     col_aliases["date"])

    if division_col not in df.columns:
        log.error(f"Could not find division column. Available: {list(df.columns)}")
        log.error("Use --division-col to specify the correct column name.")
        sys.exit(1)

    if date_col not in df.columns:
        log.error(f"Could not find date column. Available: {list(df.columns)}")
        log.error("Use --date-col to specify the correct column name.")
        sys.exit(1)

    log.info(f"Found columns → division: '{division_col}', date: '{date_col}'")
    log.info(f"Total rows: {len(df)}")

    # ── Add output columns ─────────────────────────────────────────────────────
    df["latitude"]          = None
    df["longitude"]         = None
    df["rainfall_mm_per_day"] = None

    geocoder = DivisionGeocoder()

    # ── Process each row ───────────────────────────────────────────────────────
    log.info("Starting processing...")
    print()

    for idx in tqdm(range(len(df)), desc="Processing rows", unit="row"):
        row = df.iloc[idx]
        division = str(row[division_col]).strip()
        raw_date = row[date_col]

        log.info(f"Row {idx+1}/{len(df)}: '{division}' on {raw_date}")

        # 1️⃣  Geocode division
        coords = geocoder.geocode(division)
        if coords is None:
            log.warning(f"  Skipping row {idx+1} — could not geocode '{division}'")
            continue

        lat, lon = coords
        df.at[idx, "latitude"]  = lat
        df.at[idx, "longitude"] = lon

        # 2️⃣  Parse date
        nasa_date = parse_date(raw_date)
        if nasa_date is None:
            log.warning(f"  Skipping row {idx+1} — invalid date '{raw_date}'")
            continue

        # 3️⃣  Fetch NASA rainfall
        rainfall = fetch_nasa_rainfall(lat, lon, nasa_date)
        df.at[idx, "rainfall_mm_per_day"] = rainfall

        if rainfall is not None:
            log.info(f"  ✓ Rainfall: {rainfall} mm/day")
        else:
            log.warning(f"  ✗ Rainfall data unavailable")

    print()

    # ── Save output ────────────────────────────────────────────────────────────
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    # ── Summary ────────────────────────────────────────────────────────────────
    total     = len(df)
    geocoded  = df["latitude"].notna().sum()
    with_rain = df["rainfall_mm_per_day"].notna().sum()

    print("=" * 60)
    print("  PROCESSING COMPLETE")
    print("=" * 60)
    print(f"  Total rows          : {total}")
    print(f"  Geocoded            : {geocoded}  ({geocoded/total*100:.1f}%)")
    print(f"  Rainfall fetched    : {with_rain}  ({with_rain/total*100:.1f}%)")
    print(f"  Output saved to     : {output_path}")
    print("=" * 60)


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Fetch longitude, latitude & NASA POWER rainfall for Sri Lanka divisions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rainfall_fetcher.py --input input.csv --output output.csv
  python rainfall_fetcher.py --input data.csv --output results.csv --division-col GN_Division --date-col Incident_Date

Input CSV must have at least two columns:
  - A division/location name column  (default: 'division')
  - A date column                    (default: 'date', format: YYYY-MM-DD)
        """,
    )
    parser.add_argument("--input",        "-i", required=True,        help="Path to input CSV file")
    parser.add_argument("--output",       "-o", default="output.csv", help="Path to output CSV file (default: output.csv)")
    parser.add_argument("--division-col",        default="division",   help="Column name for division names (default: 'division')")
    parser.add_argument("--date-col",            default="date",       help="Column name for dates (default: 'date')")

    args = parser.parse_args()

    process_csv(
        input_path   = args.input,
        output_path  = args.output,
        division_col = args.division_col,
        date_col     = args.date_col,
    )


if __name__ == "__main__":
    main()
