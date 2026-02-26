"""
hurricanes_data_cleaning_filtering

Filter HURDAT2 Atlantic storms for those passing within 100 miles of Harris County.
Truncate at landfall + 4 timesteps; output filtered_hurdat2_for_GAN.npz and
filtered_hurdat2_dataframe.csv for GAN training and scenario generation.

MAGNN - Power Distribution System Recovery (RESS, submitted).
"""

import os
import pandas as pd
import numpy as np
from shapely.geometry import Point, Polygon

#######################################################
# 1. Harris County bounding box
#######################################################
maxX = -94.92101
maxY = 30.189343
minX = -95.960043
minY = 29.490168

# Create bounding box polygon for Harris County
harris_bbox = Polygon([
    (minX, minY),
    (minX, maxY),
    (maxX, maxY),
    (maxX, minY)
])

# 100 miles ~ 160,934 meters (1 mile ~ 1609.34 m)
buffer_degs = 100 / 69.0 * 2   # ~ 1.449275...
harris_buffered = harris_bbox.buffer(buffer_degs)

#######################################################
# 2. Latitude/Longitude Parsing Helpers
#######################################################
def parse_lat(value_str):
    """
    Converts e.g. '14.3N' -> +14.3 or '14.3S' -> -14.3.
    Falls back to float(...) otherwise.
    """
    value_str = value_str.strip()
    if value_str.endswith('N'):
        return float(value_str[:-1])
    elif value_str.endswith('S'):
        return -float(value_str[:-1])
    else:
        return float(value_str)

def parse_lon(value_str):
    """
    Converts e.g. '94.8W' -> -94.8 or '50.6E' -> +50.6.
    Falls back to float(...) otherwise.
    """
    value_str = value_str.strip()
    if value_str.endswith('W'):
        return -float(value_str[:-1])
    elif value_str.endswith('E'):
        return float(value_str[:-1])
    else:
        return float(value_str)

#######################################################
# 3. Load & Parse HURDAT2 (Comma-Delimited with BOM)
#######################################################
def load_hurdat2_data(csv_path):
    """
    Parses a HURDAT2 file that is actually comma-delimited,
    possibly with a UTF-8 BOM on the first line.
    
    Example first line might be:
      '﻿AL011851,            UNNAMED,14,,,,,,,,,,,,,,,,,,'
    
    Returns a list of storms, each storm is:
      {
        'storm_id': str,
        'storm_name': str,
        'data': [
           {
             'date': str,
             'time': str,
             'record_type': str,  # e.g. 'L' for landfall
             'status': str,       # e.g. 'HU', 'TS'
             'lat': float,
             'lon': float,
             'wind_kts': int,
             'pressure_mb': float or None,
             'is_landfall': bool
           },
           ...
        ]
      }
    """

    storms = []
    current_storm = None

    with open(csv_path, 'r', encoding='utf-8') as f:
        for line in f:
            # 1) Remove any BOM
            #    The BOM is '\ufeff', so let's strip that.
            line = line.replace('\ufeff', '')
            line_stripped = line.strip()
            if not line_stripped:
                continue

            # 2) Split by commas
            parts = line_stripped.split(',')

            # Clean up extra spaces in each token
            parts = [p.strip() for p in parts if p.strip()]

            if not parts:
                continue

            # 3) Detect if this is a storm header line:
            #    Typically the first token is like 'AL011851'
            #    If it starts with AL, we treat it as a header
            if parts[0].startswith("AL"):
                # If we were tracking a storm, finalize it
                if current_storm is not None:
                    storms.append(current_storm)

                storm_id = parts[0]              # e.g. 'AL011851'
                if len(parts) > 1:
                    storm_name = parts[1]        # e.g. 'UNNAMED'
                else:
                    storm_name = "UNKNOWN"

                # Create new storm
                current_storm = {
                    'storm_id': storm_id,
                    'storm_name': storm_name,
                    'data': []
                }
                continue

            # 4) Otherwise, it's presumably a data line
            #    e.g. [ '18510625', '0', '', '', 'HU', '28.0N', '94.8W', '80' ... ]
            #    or maybe there's a record_type or blank columns

            # Make sure we have at least date/time/lat/lon (some storms have many trailing commas)
            # Typically you might see [date, time, record_type/status, lat, lon, wind, pres, ...]
            if len(parts) < 5:
                # Not enough columns to parse
                continue

            date_val = parts[0]    # e.g. '18510625'
            time_val = parts[1]    # e.g. '0', '600', etc.

            # We have to figure out where status is vs. record_type
            # In many HURDAT2 lines, record_type might be blank. Or you might see 'L' for landfall.
            # We'll guess parts[2] could be record_type or status. If it's 1 char alpha, treat as record_type
            record_type = ''
            status = ''
            lat_str = ''
            lon_str = ''
            wind_str = '-999'
            pres_str = '-999'

            # We'll parse columns carefully:
            # date (0), time (1), potentially record_type(2), potentially status(3), lat(4), lon(5), wind(6), pressure(7)...

            # A robust approach is to check if parts[2] has length 1 and is alpha => record_type
            # Then status is parts[3], lat is parts[4], lon is parts[5], wind is parts[6], pres is parts[7]
            # If not, parts[2] is status, lat=parts[3], lon=parts[4], wind=parts[5], pres=parts[6]
            # We'll do that logic:
            
            # We need to ensure we don't go out of range, so let's store them more safely:
            c2 = parts[2] if len(parts) > 2 else ''
            c3 = parts[3] if len(parts) > 3 else ''
            c4 = parts[4] if len(parts) > 4 else ''
            c5 = parts[5] if len(parts) > 5 else ''
            c6 = parts[6] if len(parts) > 6 else '-999'
            c7 = parts[7] if len(parts) > 7 else '-999'

            # Check if c2 is a single alpha char (like 'L')
            if len(c2) == 1 and c2.isalpha():
                # c2 = record_type, c3 = status, c4=lat, c5=lon, c6=wind, c7=pressure
                record_type = c2
                status = c3
                lat_str = c4
                lon_str = c5
                wind_str = c6
                pres_str = c7
            else:
                # c2 = status, c3=lat, c4=lon, c5=wind, c6=pressure
                record_type = ''
                status = c2
                lat_str = c3
                lon_str = c4
                wind_str = c5
                pres_str = c6

            # Parse lat/lon
            try:
                lat = parse_lat(lat_str)
            except ValueError:
                lat = 0.0

            try:
                lon = parse_lon(lon_str)
            except ValueError:
                lon = 0.0

            # Parse wind
            try:
                wind_kts = int(wind_str)
                if wind_kts < 0:
                    wind_kts = 0
            except ValueError:
                wind_kts = 0

            # Parse pressure
            try:
                pressure_mb = float(pres_str)
                if pressure_mb < 0:
                    pressure_mb = None
            except ValueError:
                pressure_mb = None

            is_landfall = (record_type == 'L')

            record = {
                'date': date_val,
                'time': time_val,
                'record_type': record_type,
                'status': status,
                'lat': lat,
                'lon': lon,
                'wind_kts': wind_kts,
                'pressure_mb': pressure_mb,
                'is_landfall': is_landfall
            }

            if current_storm is not None:
                current_storm['data'].append(record)

    # If there's a storm in progress, append it
    if current_storm is not None:
        storms.append(current_storm)

    return storms


#######################################################
# 4. Filter & Truncate
#######################################################
def filter_and_truncate_storms(storms, harris_poly_buffer):
    """
    Keep only storms that pass within 100 miles of Harris County.
    Then truncate at first landfall + 4 time steps (24h) if landfall exists.
    """
    filtered_storms = []

    for storm in storms:
        data_points = storm['data']

        # Check if any point is within the 100-mile buffer
        intersects_harris = any(
            Point(dp['lon'], dp['lat']).within(harris_poly_buffer)
            for dp in data_points
        )
        if not intersects_harris:
            continue

        # Identify the first landfall
        i_landfall = None
        for i, dp in enumerate(data_points):
            if dp['is_landfall']:
                i_landfall = i
                break
        
        if i_landfall is not None:
            end_idx = min(i_landfall + 4, len(data_points) - 1)
            truncated_data = data_points[:end_idx+1]
        else:
            truncated_data = data_points
        
        new_storm = {
            'storm_id': storm['storm_id'],
            'storm_name': storm['storm_name'],
            'data': truncated_data
        }
        filtered_storms.append(new_storm)
    
    return filtered_storms


#######################################################
# 5. Convert to Array Format (for GAN training)
#######################################################
def storms_to_padded_arrays(storms):
    """
    Convert each storm's track into a fixed-length array by padding.
    We'll store [lat, lon, wind_kts, pressure_mb] as features.
    Returns:
        X: np.array of shape (num_storms, T_max, 4)
        lengths: np.array of shape (num_storms,) with actual lengths
        storm_ids: list of storm IDs in order
        storm_names: list of storm names in order
    """
    # Find the max length
    max_len = max(len(s['data']) for s in storms)

    num_storms = len(storms)
    # We'll store 4 features: lat, lon, wind, pressure
    X = np.zeros((num_storms, max_len, 4), dtype=np.float32)
    lengths = np.zeros(num_storms, dtype=np.int32)
    storm_ids = []
    storm_names = []

    for i, st in enumerate(storms):
        track = st['data']
        lengths[i] = len(track)
        storm_ids.append(st['storm_id'])
        storm_names.append(st['storm_name'])

        for t, dp in enumerate(track):
            X[i, t, 0] = dp['lat']
            X[i, t, 1] = dp['lon']
            # For wind, if missing (-999) store 0 or some sentinel
            wind_val = dp['wind_kts'] if dp['wind_kts'] >= 0 else 0.0
            X[i, t, 2] = wind_val
            # For pressure, if None, store 0 or some sentinel
            pres_val = dp['pressure_mb'] if dp['pressure_mb'] is not None else 0.0
            X[i, t, 3] = pres_val

    return X, lengths, storm_ids, storm_names


#######################################################
# 6. Main
#######################################################
def main():
    _this_dir = os.path.dirname(os.path.abspath(__file__))
    _codes_dir = os.path.dirname(_this_dir)
    _base = os.path.dirname(_codes_dir)
    # 1. Load storms from your CSV
    csv_path = os.path.join(_base, "inputs", "Data", "HURDAT2_Atlantic.csv")
    storms = load_hurdat2_data(csv_path)
    print(f"Loaded {len(storms)} storms from CSV.")

    # 2. Filter & truncate for Harris County (100-mile buffer), up to landfall+4
    filtered_storms = filter_and_truncate_storms(storms, harris_buffered)
    print(f"{len(filtered_storms)} storms remain after filtering & truncation.")

    # 3. Convert the final storm tracks into padded arrays
    X, lengths, storm_ids, storm_names = storms_to_padded_arrays(filtered_storms)
    print(f"Data array shape: {X.shape}")
    print("Example track (first storm, first 5 timesteps):")
    print(X[0, :5, :])
    print("Lengths:", lengths[:5])

    # 4. Save everything to .npz (or any other format you prefer)
    out_file = os.path.join(_base, "inputs", "Data", "filtered_hurdat2_for_GAN.npz")
    np.savez(
        out_file,
        X=X,
        lengths=lengths,
        storm_ids=storm_ids,
        storm_names=storm_names
    )
    print(f"Saved final data to {out_file}.")

    # 5. (Optional) also create a DataFrame for inspection or record-keeping
    #    This merges all storms/tracks into one table (still variable length though).
    #    But the .npz is typically handier for direct ML model ingestion.
    rows = []
    for st in filtered_storms:
        for dp in st['data']:
            rows.append({
                'storm_id': st['storm_id'],
                'storm_name': st['storm_name'],
                'date': dp['date'],
                'time': dp['time'],
                'lat': dp['lat'],
                'lon': dp['lon'],
                'wind_kts': dp['wind_kts'],
                'pressure_mb': dp['pressure_mb'],
                'status': dp['status'],
                'is_landfall': dp['is_landfall']
            })
    final_df = pd.DataFrame(rows)
    final_df.to_csv(os.path.join(_base, "inputs", "Data", "filtered_hurdat2_dataframe.csv"), index=False)
    print("\nSample DataFrame rows:\n", final_df.head(15))


if __name__ == "__main__":
    main()
