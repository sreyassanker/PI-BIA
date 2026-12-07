#!/usr/bin/env python3
"""
compile_ground_truth.py
=======================
Compiles verified Northern Hemisphere (lat >= 35 deg N) ground-truth benchmark
catalogs and GIS shapefiles directly from primary planetary literature tables:

1. Dundas et al. (2021), JGR Planets, 126, e2020JE006617, Table S4
   (data/ground_truth/sources/dundas2021_table_s4.csv; USGS Data Release doi:10.5066/P9Y8FR1R):
   - Confirmed ice-exposing impacts (n = 37: 36 'Yes' + 1 'Yes (CTX)' Site 6;
     note Site 27 has D_icy = 'Uncertain', yielding n = 36 craters with numeric
     excavation upper bounds d_exc_icy = 0.084 * D_icy_min_m per Melosh 1989 / Dundas 2021).
   - Confirmed non-icy impacts (n = 71 'No' sites; giving lower bounds
     d_exc_nonicy = 0.084 * D_nonicy_max_m).
   - Ambiguous 'Possible' (n = 13) and 'Probable' (n = 4) Northern Hemisphere sites
     are excluded from hard binary labels and archived separately for auditability.
2. Dundas et al. (2021), Table 1: Direct crater-morphology depths to the strong
   subsurface layer (flat-floor / bench inversion via Quaide & Oberbeck 1968; Bart 2014)
   at 5 northern icy impact clusters (Sites 1, 7, 11, 18, 48).
3. Smith et al. (2009), Science, 325, 58-62 & Mellon et al. (2009), JGR Planets, 114, E00E07:
   Phoenix Mars Lander robotic arm trenching in-situ anchor (68.2188 N, 234.2508 E;
   Snow White depth 0.05 m, site-wide range 0.03-0.18 m).

All coordinates use IAU2000 planetocentric latitude (deg N) and east longitude (0-360 deg E).
Shapefile PRJ uses spherical Mars radius R = 3,396,000.0 m matching NASA PDS MOLA & TES labels.

Usage:
    python3 scripts/02_preprocessing/compile_ground_truth.py
"""

import csv
import json
import os
from typing import Dict, List

import shapefile

# Spherical reference matching MGS MOLA MEGDR & TES TIMAP PDS3 IMAGE_MAP_PROJECTION labels
MARS_PRJ = (
    'GEOGCS["GCS_Mars_2000",'
    'DATUM["D_Mars_2000",'
    'SPHEROID["Mars_2000_IAU_IAG",3396000.0,0.0]],'
    'PRIMEM["Reference_Meridian",0.0],'
    'UNIT["Degree",0.0174532925199433]]'
)

SOURCE_TABLE_S4 = "data/ground_truth/sources/dundas2021_table_s4.csv"
EXCAVATION_FACTOR = 0.084  # Melosh (1989); Dundas et al. (2014, 2021): ~0.1 * 0.84 * D

# Dundas et al. (2021a), JGR Planets, 126, e2020JE006617 (doi:10.1029/2020JE006617),
# Table 1 ("Depths to Strong Layer at Impact Sites with Icy Color"):
# N is the number of flat-floored/benched craters with weak-over-strong morphology
# measurements (not necessarily the same craters as D_icy in Table S4):
#   - Site 1  (46.35 N, 176.89 E): N = 6, mean = 0.42 m, range = 0.28-0.58 m
#   - Site 7  (44.22 N, 164.20 E): N = 5, mean = 0.47 m, range = 0.26-0.55 m
#   - Site 11 (50.51 N, 265.2  E): N = 3, mean = 0.42 m, range = 0.32-0.62 m
#   - Site 18 (39.11 N, 190.25 E): N = 2, mean = 0.90 m, range = 0.69-1.1  m
#   - Site 48 (47.43 N, 112.01 E): N = 2, mean = 0.50 m, range = 0.40-0.60 m
DUNDAS2021_TABLE1: Dict[str, dict] = {
    "Site 1": {"direct_depth_m": 0.42, "direct_depth_range": "0.28-0.58", "direct_depth_N": 6},   # 46.35 N, 176.89 E
    "Site 7": {"direct_depth_m": 0.47, "direct_depth_range": "0.26-0.55", "direct_depth_N": 5},   # 44.22 N, 164.20 E
    "Site 11": {"direct_depth_m": 0.42, "direct_depth_range": "0.32-0.62", "direct_depth_N": 3},  # 50.51 N, 265.2  E
    "Site 18": {"direct_depth_m": 0.90, "direct_depth_range": "0.69-1.1", "direct_depth_N": 2},   # 39.11 N, 190.25 E
    "Site 48": {"direct_depth_m": 0.50, "direct_depth_range": "0.40-0.60", "direct_depth_N": 2},  # 47.43 N, 112.01 E
}

# Verified USGS Mars 1:5M Quadrangle mapping for deterministic regional labeling
def usgs_quadrangle(lat: float, lon: float) -> str:
    lon_w = lon % 360.0
    if lat >= 65.0:
        return "MC-01 Mare Boreum"
    if lat >= 30.0:
        if lon_w < 60.0:
            return "MC-05 Ismenius Lacus"
        if lon_w < 120.0:
            return "MC-06 Casius"
        if lon_w < 180.0:
            return "MC-07 Cebrenia"
        if lon_w < 240.0:
            return "MC-02 Diacria"
        if lon_w < 300.0:
            return "MC-03 Arcadia"
        return "MC-04 Mare Acidalium"
    return "Low-Latitude"


def parse_diameters(raw: str) -> List[float]:
    val = (raw or "").strip()
    if val in ("", "x", "Uncertain"):
        return []
    return [float(tok.strip()) for tok in val.split(";") if tok.strip()]


def compile_benchmark_ground_truth():
    print("Building verified Northern Hemisphere (>=35 deg N) ground truth catalogs and shapefiles...")
    if not os.path.exists(SOURCE_TABLE_S4):
        raise FileNotFoundError(
            f"Missing primary Table S4 source at {SOURCE_TABLE_S4}."
        )

    os.makedirs("data/ground_truth/fresh_ice_impacts", exist_ok=True)
    os.makedirs("data/ground_truth/dry_impact_controls", exist_ok=True)
    os.makedirs("data/ground_truth/excluded_ambiguous_impacts", exist_ok=True)
    os.makedirs("data/ground_truth/phoenix_insitu", exist_ok=True)
    os.makedirs("data/shapefiles", exist_ok=True)

    with open(SOURCE_TABLE_S4, "r", encoding="utf-8", newline="") as f:
        s4_rows = list(csv.DictReader(f))

    ice_impacts: List[dict] = []
    dry_impacts: List[dict] = []
    excluded_ambiguous: List[dict] = []

    for row in s4_rows:
        site_id = row["Site ID"].strip()
        lat = float(row["Latitude"])
        lon = float(row["Longitude"])
        if lat < 35.0:
            continue

        status = row["Ice exposure?"].strip()
        d_icy_list = parse_diameters(row["D_icy"])
        d_nonicy_list = parse_diameters(row["D_nonicy"])
        hirise_id = row["Reference HiRISE image"].strip()
        crism_ice = row["CRISM ice?"].strip()
        notes = "" if row["Notes"].strip() == "x" else row["Notes"].strip()
        region = usgs_quadrangle(lat, lon)
        in_arcadia_cube = (37.0 <= lat <= 50.0) and (180.0 <= lon <= 205.0)

        if status in ("Yes", "Yes (CTX)"):
            d_icy_min = min(d_icy_list) if d_icy_list else None
            d_exc_icy = round(EXCAVATION_FACTOR * d_icy_min, 4) if d_icy_min is not None else None
            d_nonicy_max = max(d_nonicy_list) if d_nonicy_list else None
            d_exc_nonicy = round(EXCAVATION_FACTOR * d_nonicy_max, 4) if d_nonicy_max is not None else None

            t1 = DUNDAS2021_TABLE1.get(site_id, {})
            direct_depth_m = t1.get("direct_depth_m")
            direct_depth_range = t1.get("direct_depth_range", "")
            direct_depth_n = t1.get("direct_depth_N")

            src_parts = ["Dundas et al. (2021) Table S4"]
            if t1:
                src_parts.append("Dundas et al. (2021) Table 1")
            if status == "Yes (CTX)":
                src_parts.append("Dundas et al. (2014) Table 1 (CTX discovery)")
            if site_id in ("Site 37", "Site 38"):
                note_lvf = "Protonilus Mensae lineated valley fill (LVF) blocky ice"
                notes = f"{notes}; {note_lvf}".strip("; ")
            if site_id == "Site 27":
                note_unc = "Diameter listed as Uncertain in Table S4; excluded from excavation depth bounds"
                notes = f"{notes}; {note_unc}".strip("; ")

            ice_impacts.append({
                "site_id": site_id,
                "lat": lat,
                "lon": lon,
                "D_icy_min_m": d_icy_min,
                "d_exc_icy_m": d_exc_icy,
                "D_icy_all_m": row["D_icy"].strip(),
                "D_nonicy_max_m": d_nonicy_max,
                "d_exc_nonicy_m": d_exc_nonicy,
                "D_nonicy_all_m": "" if row["D_nonicy"].strip() == "x" else row["D_nonicy"].strip(),
                "direct_depth_m": direct_depth_m,
                "direct_depth_range": direct_depth_range,
                "direct_depth_N": direct_depth_n,
                "ice_confirmed": "Yes",
                "ice_exposure_status": status,
                "crism_ice": crism_ice,
                "hirise_id": hirise_id,
                "region": region,
                "in_arcadia_cube": str(in_arcadia_cube),
                "notes": notes,
                "source": "; ".join(src_parts),
            })

        elif status == "No":
            d_nonicy_max = max(d_nonicy_list) if d_nonicy_list else None
            d_exc_nonicy = round(EXCAVATION_FACTOR * d_nonicy_max, 4) if d_nonicy_max is not None else None
            dry_impacts.append({
                "site_id": site_id,
                "lat": lat,
                "lon": lon,
                "D_nonicy_max_m": d_nonicy_max,
                "d_exc_nonicy_m": d_exc_nonicy,
                "D_nonicy_all_m": row["D_nonicy"].strip(),
                "ice_confirmed": "No",
                "ice_exposure_status": status,
                "crism_ice": crism_ice,
                "hirise_id": hirise_id,
                "region": region,
                "in_arcadia_cube": str(in_arcadia_cube),
                "notes": notes,
                "source": "Dundas et al. (2021) Table S4",
            })

        elif status in ("Possible", "Probable"):
            d_nonicy_max = max(d_nonicy_list) if d_nonicy_list else None
            excluded_ambiguous.append({
                "site_id": site_id,
                "lat": lat,
                "lon": lon,
                "ice_exposure_status": status,
                "D_nonicy_max_m": d_nonicy_max if d_nonicy_max is not None else "",
                "D_nonicy_all_m": row["D_nonicy"].strip(),
                "hirise_id": hirise_id,
                "crism_ice": crism_ice,
                "region": region,
                "notes": notes,
                "exclusion_reason": "Ambiguous (Possible/Probable) in Dundas et al. (2021) Table S4; excluded from hard binary labels",
            })

    # Verify exact expected Table S4 counts
    assert len(ice_impacts) == 37, f"Expected 37 northern confirmed ice sites, got {len(ice_impacts)}"
    assert len(dry_impacts) == 71, f"Expected 71 northern confirmed non-icy sites, got {len(dry_impacts)}"
    assert len(excluded_ambiguous) == 17, f"Expected 17 excluded Possible/Probable northern sites, got {len(excluded_ambiguous)}"

    # Phoenix Lander in-situ ground truth (Smith et al. 2009; Mellon et al. 2009)
    phoenix_data = {
        "mission": "Phoenix Mars Lander",
        "landing_site": "Vastitas Borealis (Green Valley)",
        "coordinates": {"latitude_deg_N": 68.2188, "longitude_deg_E": 234.2508},
        "physical_ground_truth": {
            "ice_table_depth_m": 0.05,
            "ice_table_depth_cm": 5.0,
            "ice_table_depth_range_m": "0.03-0.18",
            "ice_table_depth_range_cm": "3-18",
            "ice_characteristics": (
                "Pure, dense water ice table excavated in Snow White trench (0.05 m nominal) "
                "with site-wide polygon relief variation across trenches spanning 0.03-0.18 m"
            ),
        },
        "publication": {
            "citation": (
                "Smith, P.H., et al. (2009), Science, 325, 58-62; "
                "Mellon, M.T., et al. (2009), JGR Planets, 114, E00E07, doi:10.1029/2009JE003417"
            )
        },
        "role": "Absolute in-situ physical ground-truth anchor",
    }

    # Write CSV catalogs
    def write_csv(path: str, rows: List[dict]):
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for r in rows:
                out = {k: ("" if v is None else v) for k, v in r.items()}
                writer.writerow(out)

    ice_csv = "data/ground_truth/fresh_ice_impacts/dundas_ice_exposing_impacts.csv"
    dry_csv = "data/ground_truth/dry_impact_controls/control_dry_impacts.csv"
    excl_csv = "data/ground_truth/excluded_ambiguous_impacts/dundas2021_possible_probable_north.csv"
    phx_json = "data/ground_truth/phoenix_insitu/phoenix_trench_ground_truth.json"

    write_csv(ice_csv, ice_impacts)
    write_csv(dry_csv, dry_impacts)
    write_csv(excl_csv, excluded_ambiguous)

    with open(phx_json, "w", encoding="utf-8") as f:
        json.dump(phoenix_data, f, indent=2)
        f.write("\n")

    # Write GeoJSON for confirmed ice sites
    geojson = {
        "type": "FeatureCollection",
        "name": "Dundas2021_Northern_Confirmed_Ice_Impacts",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]},
                "properties": s,
            }
            for s in ice_impacts
        ],
    }
    with open("data/ground_truth/fresh_ice_impacts/dundas_ice_exposing_impacts.geojson", "w", encoding="utf-8") as f:
        json.dump(geojson, f, indent=2)
        f.write("\n")

    # Generate GIS Shapefiles with Mars 2000 sphere R = 3,396,000.0 m
    w_ice = shapefile.Writer("data/shapefiles/dundas_fresh_ice_impacts", shapeType=shapefile.POINT)
    w_ice.field("site_id", "C", size=16)
    w_ice.field("lat", "F", size=10, decimal=4)
    w_ice.field("lon", "F", size=10, decimal=4)
    w_ice.field("d_icy_min", "F", size=10, decimal=2)
    w_ice.field("d_exc_icy", "F", size=10, decimal=4)
    w_ice.field("d_non_max", "F", size=10, decimal=2)
    w_ice.field("d_exc_non", "F", size=10, decimal=4)
    w_ice.field("dir_depth", "F", size=10, decimal=2)
    w_ice.field("dir_range", "C", size=16)
    w_ice.field("ice_conf", "C", size=10)
    w_ice.field("hirise_id", "C", size=40)
    w_ice.field("region", "C", size=24)
    w_ice.field("source", "C", size=80)
    for s in ice_impacts:
        w_ice.point(s["lon"], s["lat"])
        w_ice.record(
            s["site_id"],
            s["lat"],
            s["lon"],
            s["D_icy_min_m"],
            s["d_exc_icy_m"],
            s["D_nonicy_max_m"],
            s["d_exc_nonicy_m"],
            s["direct_depth_m"],
            s["direct_depth_range"],
            s["ice_exposure_status"],
            s["hirise_id"],
            s["region"],
            s["source"][:80],
        )
    w_ice.close()
    with open("data/shapefiles/dundas_fresh_ice_impacts.prj", "w", encoding="utf-8") as f:
        f.write(MARS_PRJ)

    w_dry = shapefile.Writer("data/shapefiles/dry_impact_controls", shapeType=shapefile.POINT)
    w_dry.field("site_id", "C", size=16)
    w_dry.field("lat", "F", size=10, decimal=4)
    w_dry.field("lon", "F", size=10, decimal=4)
    w_dry.field("d_non_max", "F", size=10, decimal=2)
    w_dry.field("d_exc_non", "F", size=10, decimal=4)
    w_dry.field("ice_conf", "C", size=10)
    w_dry.field("hirise_id", "C", size=40)
    w_dry.field("region", "C", size=24)
    w_dry.field("source", "C", size=80)
    for s in dry_impacts:
        w_dry.point(s["lon"], s["lat"])
        w_dry.record(
            s["site_id"],
            s["lat"],
            s["lon"],
            s["D_nonicy_max_m"],
            s["d_exc_nonicy_m"],
            s["ice_confirmed"],
            s["hirise_id"],
            s["region"],
            s["source"][:80],
        )
    w_dry.close()
    with open("data/shapefiles/dry_impact_controls.prj", "w", encoding="utf-8") as f:
        f.write(MARS_PRJ)

    w_bound = shapefile.Writer("data/shapefiles/arcadia_planitia_boundary", shapeType=shapefile.POLYGON)
    w_bound.field("name", "C", size=50)
    w_bound.field("extent_type", "C", size=40)
    w_bound.field("lat_min", "F", size=10, decimal=2)
    w_bound.field("lat_max", "F", size=10, decimal=2)
    w_bound.field("lon_min", "F", size=10, decimal=2)
    w_bound.field("lon_max", "F", size=10, decimal=2)
    w_bound.poly([[[180.0, 37.0], [205.0, 37.0], [205.0, 50.0], [180.0, 50.0], [180.0, 37.0]]])
    w_bound.record("Arcadia Planitia Study Sector", "Analysis Corridor Boundary", 37.0, 50.0, 180.0, 205.0)
    w_bound.close()
    with open("data/shapefiles/arcadia_planitia_boundary.prj", "w", encoding="utf-8") as f:
        f.write(MARS_PRJ)

    n_numeric_icy = sum(1 for s in ice_impacts if s["D_icy_min_m"] is not None)
    n_colocated = sum(1 for s in ice_impacts if s["D_nonicy_max_m"] is not None)
    n_direct = sum(1 for s in ice_impacts if s["direct_depth_m"] is not None)
    print(f"Verified ground truth catalogs and shapefiles generated:")
    print(f"  * Confirmed ice-exposing impacts (>=35 N): {len(ice_impacts)} ({n_numeric_icy} numeric D_icy, 1 Uncertain [Site 27], 1 CTX [Site 6])")
    print(f"  * Cluster co-located non-icy bounds:       {n_colocated} ice sites also constrain D_nonicy_max_m")
    print(f"  * Direct crater-morphology depths:         {n_direct} (Dundas 2021 Table 1) + 1 Phoenix in-situ anchor")
    print(f"  * Confirmed non-icy controls (>=35 N):     {len(dry_impacts)} (Dundas 2021 Table S4 'No')")
    print(f"  * Excluded Possible/Probable archived:     {len(excluded_ambiguous)} ({excl_csv})")
    print(f"  * Total binary benchmark craters + Phoenix:{len(ice_impacts) + len(dry_impacts) + 1}")
    print(f"  * Shapefile PRJ sphere radius:             3396000.0 m (matching MOLA/TES PDS3 labels)")


if __name__ == "__main__":
    compile_benchmark_ground_truth()
