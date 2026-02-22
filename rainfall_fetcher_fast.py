"""
================================================================================
  Sri Lanka Division Rainfall Fetcher  (FAST / RESUMABLE VERSION)
================================================================================
  Optimisations over the basic version:
    • De-duplication  : each unique division name is geocoded ONCE
    • Disk cache      : geocode results saved to geocode_cache.json —
                        safe to restart; already-resolved names are skipped
    • Concurrent NASA : up to 8 parallel threads for NASA API calls
    • Progress bar    : shows a live progress bar

  Input CSV columns  : division, date  (date format: YYYY-MM-DD or YYYY/MM/DD)
  Output CSV columns : division, date, latitude, longitude, rainfall_mm_per_day

  Usage:
    python rainfall_fetcher_fast.py --input input.csv --output output.csv
    python rainfall_fetcher_fast.py --input input.csv --output output.csv --workers 10

  Dependencies:
    pip install pandas requests geopy tqdm
================================================================================
"""

import argparse
import json
import sys
import time
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError
from tqdm import tqdm

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
NASA_API_BASE   = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_PARAMETER  = "PRECTOTCORR"
NASA_COMMUNITY  = "RE"
GEOCODE_DELAY   = 1.2          # Nominatim ToS: max 1 req/sec
NASA_DELAY      = 0.3          # polite delay between NASA requests
GEOCODE_RETRIES = 3
GEOCODE_CACHE_FILE = "geocode_cache.json"

# ── Coordinate rounding (NASA grid is ~0.5° so 2 dp is more than enough) ──────
COORD_ROUND = 4

# ── Fallback built-in map for common Sri Lanka locations ─────────────────────
KNOWN: dict[str, tuple[float, float]] = {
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
    "ampara":           (7.2983,  81.6724),
    "moneragala":       (6.8728,  81.3494),
    "hatton":           (6.9012,  80.5997),
    "nawalapitiya":     (7.0549,  80.5399),
    "gampola":          (7.1676,  80.5721),
    "peradeniya":       (7.2676,  80.5985),
    "ella":             (6.8667,  81.0460),
    "bandarawela":      (6.8303,  80.9934),
    "haputale":         (6.7686,  80.9553),
    "haputhale":        (6.7686,  80.9553),
    "welimada":         (6.9000,  80.9170),
    "passara":          (6.9167,  81.3333),
    "badulla":          (6.9934,  81.0550),
    "diyatalawa":       (6.8025,  80.9908),
    "koslanda":         (6.7217,  80.8856),
    "haldummulla":      (6.7167,  80.8167),
    "beragala":         (6.7667,  80.8167),
    "pelmadulla":       (6.6500,  80.5167),
    "ratnapura":        (6.6828,  80.3992),
    "embilipitiya":     (6.3440,  80.8456),
    "kahawatta":        (6.5167,  80.5667),
    "balangoda":        (6.6500,  80.7000),
    "belihuloya":       (6.7167,  80.7000),
    "rathnapura":       (6.6828,  80.3992),
    "rakwana":          (6.2833,  80.6167),
    "ayagama":          (6.3500,  80.4000),
    "thalawakele":      (6.9333,  80.6500),
    "thalawakale":      (6.9333,  80.6500),
    "norwood":          (6.9833,  80.6167),
    "maskeliya":        (6.8000,  80.6000),
    "agrapatana":       (7.0167,  80.6333),
    "agarapatana":      (7.0167,  80.6333),
    "nuwara eliya":     (6.9497,  80.7891),
    "ramboda":          (7.0667,  80.6833),
    "pussellawa":       (7.1167,  80.6500),
    "nawalapitiya":     (7.0549,  80.5399),
    "watawala":         (6.9167,  80.5333),
    "yatiyanthota":     (6.8167,  80.3833),
    "avissawella":      (6.9487,  80.2181),
    "dehiovita":        (6.9000,  80.3333),
    "aranayaka":        (7.1333,  80.2333),
    "mawanella":        (7.2533,  80.4515),
    "wattegama":        (7.3500,  80.6833),
    "dambulla":         (7.8731,  80.6517),
    "galewela":         (7.7500,  80.6000),
    "ilukkumbura":      (7.5500,  80.7667),
    "hunnasgiriya":     (7.3833,  80.8167),
    "walapane":         (7.1833,  80.7500),
    "ulapane":          (7.2333,  80.6333),
    "ginigathhena":     (6.9167,  80.4500),
    "ginigathena":      (6.9167,  80.4500),
    "deraniyagala":     (6.9239,  80.3367),
    "ruwanwella":       (6.9167,  80.2667),
    "ambalangoda":      (6.2347,  80.0500),
    "hikkaduwa":        (6.1422,  80.1011),
    "bentota":          (6.4225,  79.9958),
    "negombo":          (7.2083,  79.8358),
    "katunayake":       (7.1694,  79.8861),
    "kelaniya":         (6.9557,  79.9214),
    "panadura":         (6.7133,  79.9019),
    "moratuwa":         (6.7726,  79.8820),
    "kegall town":      (7.2513,  80.3464),
    "kegall":           (7.2513,  80.3464),
    "mawathagama":      (7.3833,  80.5333),
    "kurunegala":       (7.4867,  80.3647),
    "polgahawela":      (7.3333,  80.2833),
    "alawwa":           (7.4000,  80.2333),
    "wariyapola":       (7.5333,  80.2167),
    "nikaweratiya":     (7.7333,  80.1167),
    "kuliyapitiya":     (7.4667,  80.0500),
    "maho":             (7.9167,  80.2500),
    "galgamuwa":        (8.0167,  80.5167),
}


# ══════════════════════════════════════════════════════════════════════════════
#  DISK-BACKED GEOCODE CACHE
# ══════════════════════════════════════════════════════════════════════════════

class GeoCache:
    """Thread-safe JSON cache stored on disk so reruns skip geocoding."""

    def __init__(self, path: str = GEOCODE_CACHE_FILE):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, list[float] | None] = {}
        self._load()

    def _load(self):
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
                log.info(f"Loaded geocode cache: {len(self._data)} entries from {self.path}")
            except Exception as e:
                log.warning(f"Could not load cache ({e}), starting fresh.")

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    def get(self, key: str):
        with self._lock:
            return self._data.get(key, "MISS")   # distinguish None (not found) from MISS

    def set(self, key: str, value):
        with self._lock:
            self._data[key] = value
            self._save()


# ══════════════════════════════════════════════════════════════════════════════
#  GEOCODER
# ══════════════════════════════════════════════════════════════════════════════

class DivisionGeocoder:
    def __init__(self, cache: GeoCache):
        self.cache = cache
        self._glock = threading.Lock()   # Nominatim is not thread-safe for calls
        self.geolocator = Nominatim(user_agent="sri_lanka_rf_fetcher/2.0", timeout=12)

    def geocode(self, division: str) -> tuple[float, float] | None:
        key = division.strip().lower()

        # 1️⃣ Check disk cache
        cached = self.cache.get(key)
        if cached != "MISS":
            return tuple(cached) if cached else None

        # 2️⃣ Check built-in table
        if key in KNOWN:
            result = KNOWN[key]
            self.cache.set(key, list(result))
            return result

        # 3️⃣ Live Nominatim lookup (serialised via lock)
        # Clean up the name: remove content in parentheses and take the first part of comma-separated names
        clean_name = division.split('(')[0].split(',')[0].strip()
        
        queries = [f"{clean_name}, Sri Lanka"]
        if clean_name != division.strip():
            queries.insert(0, f"{division.split('(')[0].strip()}, Sri Lanka")

        # Fallback queries only for very short strings or if first fails
        second_tier = [
            f"{clean_name} division, Sri Lanka",
            f"{clean_name} district, Sri Lanka",
        ]

        # Combine but keep it lean (max 3-4 queries total)
        all_queries = queries + second_tier

        for query in all_queries:
            for retry in range(GEOCODE_RETRIES):
                try:
                    with self._glock:
                        time.sleep(GEOCODE_DELAY)
                        location = self.geolocator.geocode(query, country_codes="lk")
                    if location:
                        result = (round(location.latitude, COORD_ROUND),
                                  round(location.longitude, COORD_ROUND))
                        self.cache.set(key, list(result))
                        log.info(f"  GEOCODE  '{division}' → {result} (via '{query}')")
                        return result
                    break   # no result, try next query
                except (GeocoderTimedOut, GeocoderServiceError) as e:
                    if retry < GEOCODE_RETRIES - 1:
                        time.sleep(2 ** retry)
                    else:
                        log.warning(f"  GEOCODE  '{division}' timed-out on '{query}'")

        log.warning(f"  GEOCODE  '{division}' → NOT FOUND")
        self.cache.set(key, None)
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  NASA POWER
# ══════════════════════════════════════════════════════════════════════════════

_nasa_session = requests.Session()
_nasa_session.headers.update({"Accept": "application/json"})

def fetch_nasa_rainfall(lat: float, lon: float, date_str: str) -> float | None:
    """Fetch daily precipitation (mm/day). Returns None on error/-999."""
    params = dict(
        parameters=NASA_PARAMETER,
        community=NASA_COMMUNITY,
        longitude=round(lon, COORD_ROUND),
        latitude=round(lat, COORD_ROUND),
        start=date_str,
        end=date_str,
        format="JSON",
    )
    for attempt in range(3):
        try:
            time.sleep(NASA_DELAY)
            r = _nasa_session.get(NASA_API_BASE, params=params, timeout=30)
            r.raise_for_status()
            val = r.json()["properties"]["parameter"][NASA_PARAMETER][date_str]
            return None if val == -999.0 else round(float(val), 4)
        except requests.exceptions.HTTPError as e:
            log.debug(f"  NASA HTTP {e} for ({lat},{lon}) {date_str}")
            if attempt < 2:
                time.sleep(2 ** attempt)
        except Exception as e:
            log.debug(f"  NASA error {e}")
            return None
    return None


# ══════════════════════════════════════════════════════════════════════════════
#  DATE PARSING
# ══════════════════════════════════════════════════════════════════════════════

def parse_date(raw) -> str | None:
    """Returns YYYYMMDD string or None."""
    if pd.isna(raw):
        return None
    if isinstance(raw, pd.Timestamp):
        return raw.strftime("%Y%m%d")
    s = str(raw).strip()
    for fmt in ["%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y",
                "%d-%m-%Y", "%Y%m%d", "%d.%m.%Y"]:
        try:
            return pd.to_datetime(s, format=fmt).strftime("%Y%m%d")
        except ValueError:
            pass
    try:
        return pd.to_datetime(s).strftime("%Y%m%d")
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def process_csv(input_path: str, output_path: str,
                division_col: str = "division",
                date_col: str = "date",
                workers: int = 8) -> None:

    input_file = Path(input_path)
    if not input_file.exists():
        log.error(f"Input file not found: {input_path}")
        sys.exit(1)

    log.info(f"Reading {input_path} …")
    
    # Robust CSV reading for messy files where division names might contain unquoted commas
    rows = []
    with open(input_path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        # Check if header is valid; it might also be messy
        for line in f:
            line = line.strip()
            if not line: continue
            
            # If line has more commas than expected, assume the last part is the date
            # and everything before it is the division name
            parts = line.split(",")
            if len(parts) > 2:
                # Merge all parts except the last one as the division
                div = ",".join(parts[:-1]).strip().strip('"')
                dt = parts[-1].strip()
                rows.append({header[0]: div, header[1]: dt})
            elif len(parts) == 2:
                rows.append({header[0]: parts[0].strip().strip('"'), 
                             header[1]: parts[1].strip()})
    
    df = pd.DataFrame(rows)
    df.columns = [c.strip() for c in df.columns]

    # Auto-detect column names
    aliases_div  = ["division","gn_division","gn division","ds_division","area","location","name"]
    aliases_date = ["date","incident_date","event_date","day","recorded_date"]

    def find_col(target, aliases):
        if target in df.columns:
            return target
        for a in aliases:
            for c in df.columns:
                if c.strip().lower() == a:
                    return c
        return target

    division_col = find_col(division_col, aliases_div)
    date_col     = find_col(date_col,     aliases_date)

    if division_col not in df.columns:
        log.error(f"Column '{division_col}' not found. Available: {list(df.columns)}")
        sys.exit(1)
    if date_col not in df.columns:
        log.error(f"Column '{date_col}' not found. Available: {list(df.columns)}")
        sys.exit(1)

    log.info(f"division col='{division_col}'  date col='{date_col}'  rows={len(df)}")

    # Pre-parse dates
    df["nasa_date"] = df[date_col].apply(parse_date)

    # ── Phase 1: Geocode unique division names (serialised, cached) ────────────
    unique_divs = df[division_col].dropna().unique()
    log.info(f"\nPhase 1: Geocoding {len(unique_divs)} unique division names …")

    cache    = GeoCache(GEOCODE_CACHE_FILE)
    geocoder = DivisionGeocoder(cache)
    geo_map: dict[str, tuple[float, float] | None] = {}

    for div in tqdm(unique_divs, desc="Geocoding", unit="div"):
        geo_map[div] = geocoder.geocode(div)

    # Map back to dataframe
    def get_lat(d):
        r = geo_map.get(d)
        return r[0] if r else None
    def get_lon(d):
        r = geo_map.get(d)
        return r[1] if r else None

    df["latitude"]  = df[division_col].map(get_lat)
    df["longitude"] = df[division_col].map(get_lon)

    # ── Phase 2: Fetch rainfall (parallel) ───────────────────────────────────
    # Build list of unique (lat, lon, date) keys so we don't call NASA twice
    df["rainfall_mm_per_day"] = None

    valid_mask = df["latitude"].notna() & df["nasa_date"].notna()
    log.info(f"\nPhase 2: Fetching rainfall for {valid_mask.sum()} valid rows "
             f"({len(df) - valid_mask.sum()} skipped — no coords/date)…")

    # Build unique (lat, lon, date) → value map
    unique_queries = (
        df.loc[valid_mask, ["latitude", "longitude", "nasa_date"]]
        .drop_duplicates()
        .itertuples(index=False)
    )
    unique_list = list(unique_queries)
    rain_cache: dict[tuple, float | None] = {}

    def _fetch_one(row):
        key = (row.latitude, row.longitude, row.nasa_date)
        val = fetch_nasa_rainfall(row.latitude, row.longitude, row.nasa_date)
        return key, val

    log.info(f"  Unique (location, date) pairs: will fetch via {workers} workers")
    with ThreadPoolExecutor(max_workers=workers) as exe:
        futs = {exe.submit(_fetch_one, r): r for r in unique_list}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="NASA API", unit="req"):
            key, val = fut.result()
            rain_cache[key] = val

    # Fill dataframe
    def get_rain(row):
        if pd.isna(row["latitude"]) or pd.isna(row["nasa_date"]):
            return None
        return rain_cache.get((row["latitude"], row["longitude"], row["nasa_date"]))

    df["rainfall_mm_per_day"] = df.apply(get_rain, axis=1)

    # ── Save ──────────────────────────────────────────────────────────────────
    drop_cols = ["nasa_date"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    total     = len(df)
    geocoded  = df["latitude"].notna().sum()
    with_rain = df["rainfall_mm_per_day"].notna().sum()
    print()
    print("=" * 62)
    print("  DONE")
    print("=" * 62)
    print(f"  Total rows          : {total}")
    print(f"  Geocoded            : {geocoded}  ({geocoded/total*100:.1f}%)")
    print(f"  Rainfall fetched    : {with_rain}  ({with_rain/total*100:.1f}%)")
    print(f"  Output              : {output_path}")
    print("=" * 62)


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="Fast Sri Lanka rainfall fetcher")
    p.add_argument("--input",        "-i", required=True)
    p.add_argument("--output",       "-o", default="output.csv")
    p.add_argument("--division-col",       default="division")
    p.add_argument("--date-col",           default="date")
    p.add_argument("--workers",      "-w", type=int, default=8,
                   help="Parallel workers for NASA API calls (default: 8)")
    args = p.parse_args()
    process_csv(args.input, args.output, args.division_col, args.date_col, args.workers)


if __name__ == "__main__":
    main()
