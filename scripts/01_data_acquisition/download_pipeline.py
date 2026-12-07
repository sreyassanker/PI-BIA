#!/usr/bin/env python3
"""
download_pipeline.py
====================
Official NASA PDS / ASU Mars Space Flight Facility / CaltechDATA ingestion pipeline.

Downloads and verifies calibrated planetary remote sensing & independent validation products:
1. MGS MOLA MEGDR topography (64 ppd northern hemispheres W/E + 16 ppd global)
2. 2001 Mars Odyssey GRS Neutron Spectrometer (NS) Averaged Neutron Data (ODY-M-GRS-5-AND-V2.0)
   northern-summer frost-free tables (Ls = 105-180 deg) across Mars Years yr01-yr11
3. MGS TES Nightside & Dayside Thermal Inertia + interpolation masks (MGS-M-TES-5-TIMAP-V1.0, 20 ppd)
4. ASU MGS TES Bolometric Lambert Albedo (8 ppd), TES Annual Mean Surface Temperature (8 ppd),
   and ASU 100-m THEMIS Quantitative Thermal Inertia over Arcadia Planitia (64 ppd & 16 ppd)
5. Piqueux et al. (2019) MCS/THEMIS independent ice-table depth grid (CaltechDATA doi:10.22002/D1.1316)

Usage:
    python3 scripts/01_data_acquisition/download_pipeline.py
    python3 scripts/01_data_acquisition/download_pipeline.py --verify-only
"""

import argparse
import hashlib
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from typing import Dict, Optional

DEFAULT_HEADERS = {
    "User-Agent": "PI-BIA-DataCurator/2.0 (NASA-PDS-Ingestion; +https://github.com/sreyassanker/PI-BIA)"
}

PDS_MOLA_BASE = "https://pds-geosciences.wustl.edu/mgs/mgs-m-mola-5-megdr-l3-v1/mgsl_300x"
PDS_GRS_BASE = "https://pds-geosciences.wustl.edu/ody/ody-m-grs-5-and-v2/odgn2_xxxx"
PDS_TES_BASE = "https://pds-geosciences.wustl.edu/mgs/mgs-m-tes-5-timap-v1/mgst_9001/data"
ASU_WMS_BASE = "http://ms-mars.mars.asu.edu/alb32"
CALTECH_BASE = "https://data.caltech.edu/records/ym7fc-x0r93/files"

# Northern summer Ls intervals across yr01-yr11 (105-180 deg; yr04 only has ls150_165 & ls165_180 on PDS)
GRS_SUMMER_LS_WINDOWS = ["105_120", "120_135", "135_150", "150_165", "165_180"]
GRS_MARS_YEARS = [f"{y:02d}" for y in range(1, 12)]


def build_grs_summer_registry() -> Dict[str, dict]:
    reg: Dict[str, dict] = {
        "grs_cols_fmt": {
            "url": f"{PDS_GRS_BASE}/label/avg_neutron_data_cols.fmt",
            "dest": "data/raw/odyssey_grs/avg_neutron_data_cols.fmt",
            "expected_bytes": None,
            "group": "grs",
            "description": "Odyssey GRS AND PDS3 column format definition",
        },
        # Retain single-interval reference file solely for empirical winter-frost bias diagnostic comparison
        "grs_and_04_000_015": {
            "url": f"{PDS_GRS_BASE}/yr04/yr04_ls000_015/and_04_000_015.dat",
            "dest": "data/raw/odyssey_grs/and_04_000_015.dat",
            "expected_bytes": 114048,
            "group": "grs_frost_diag",
            "description": "Odyssey GRS Yr04 Ls 0-15 deg (frost-affected baseline for diagnostic comparison only)",
        },
        "grs_and_04_000_015_lbl": {
            "url": f"{PDS_GRS_BASE}/yr04/yr04_ls000_015/and_04_000_015.lbl",
            "dest": "data/raw/odyssey_grs/and_04_000_015.lbl",
            "expected_bytes": None,
            "group": "grs_frost_diag",
            "description": "Odyssey GRS Yr04 Ls 0-15 deg PDS3 Label",
        },
    }
    for yr in GRS_MARS_YEARS:
        for ls_win in GRS_SUMMER_LS_WINDOWS:
            if yr == "04" and ls_win in ("105_120", "120_135", "135_150"):
                continue  # Absent in Odyssey GRS PDS archive during MY29 yr04 gap
            stem = f"and_{yr}_{ls_win}"
            dir_url = f"{PDS_GRS_BASE}/yr{yr}/yr{yr}_ls{ls_win}"
            reg[f"grs_{stem}_dat"] = {
                "url": f"{dir_url}/{stem}.dat",
                "dest": f"data/raw/odyssey_grs/summer_yr01_yr11/{stem}.dat",
                "expected_bytes": 114048,
                "group": "grs",
                "description": f"Odyssey GRS-NS Summer AND Yr{yr} Ls {ls_win.replace('_', '-')} deg",
            }
            reg[f"grs_{stem}_lbl"] = {
                "url": f"{dir_url}/{stem}.lbl",
                "dest": f"data/raw/odyssey_grs/summer_yr01_yr11/{stem}.lbl",
                "expected_bytes": None,
                "group": "grs",
                "description": f"Odyssey GRS-NS Summer AND Label Yr{yr} Ls {ls_win.replace('_', '-')} deg",
            }
    return reg


DATASET_REGISTRY: Dict[str, dict] = {
    # 1. MOLA MEGDR 64 ppd (Western & Eastern Northern Hemispheres) + 16 ppd Global
    "mola_north_west_64": {
        "url": f"{PDS_MOLA_BASE}/meg064/megt90n180gb.img",
        "dest": "data/raw/mola/megt90n180gb.img",
        "expected_bytes": 132710400,
        "group": "mola",
        "description": "MGS MOLA 64 ppd Northern Hemisphere (180-360E, 0-90N)",
    },
    "mola_north_west_64_lbl": {
        "url": f"{PDS_MOLA_BASE}/meg064/megt90n180gb.lbl",
        "dest": "data/raw/mola/megt90n180gb.lbl",
        "expected_bytes": None,
        "group": "mola",
        "description": "MGS MOLA 64 ppd (180-360E) PDS3 Label",
    },
    "mola_north_east_64": {
        "url": f"{PDS_MOLA_BASE}/meg064/megt90n000gb.img",
        "dest": "data/raw/mola/megt90n000gb.img",
        "expected_bytes": 132710400,
        "group": "mola",
        "description": "MGS MOLA 64 ppd Northern Hemisphere (0-180E, 0-90N)",
    },
    "mola_north_east_64_lbl": {
        "url": f"{PDS_MOLA_BASE}/meg064/megt90n000gb.lbl",
        "dest": "data/raw/mola/megt90n000gb.lbl",
        "expected_bytes": None,
        "group": "mola",
        "description": "MGS MOLA 64 ppd (0-180E) PDS3 Label",
    },
    "mola_global_16": {
        "url": f"{PDS_MOLA_BASE}/meg016/megt90n000eb.img",
        "dest": "data/raw/mola/megt90n000eb.img",
        "expected_bytes": 33177600,
        "group": "mola",
        "description": "MGS MOLA Global Topography (16 ppd, ~3.7 km/pix)",
    },
    "mola_global_16_lbl": {
        "url": f"{PDS_MOLA_BASE}/meg016/megt90n000eb.lbl",
        "dest": "data/raw/mola/megt90n000eb.lbl",
        "expected_bytes": None,
        "group": "mola",
        "description": "MGS MOLA Global 16 ppd PDS3 Label",
    },
    # 2. MGS TES Thermal Inertia (Putzig & Mellon, 2007; 20 ppd)
    "tes_ti_night": {
        "url": f"{PDS_TES_BASE}/global_ti_night_2007.img",
        "dest": "data/raw/tes_timap/global_ti_night_2007.img",
        "expected_bytes": 51840000,
        "group": "tes_timap",
        "description": "MGS TES Nightside Thermal Inertia (20 ppd, Putzig & Mellon 2007)",
    },
    "tes_ti_night_lbl": {
        "url": f"{PDS_TES_BASE}/global_ti_night_2007.lbl",
        "dest": "data/raw/tes_timap/global_ti_night_2007.lbl",
        "expected_bytes": None,
        "group": "tes_timap",
        "description": "MGS TES Nightside Thermal Inertia PDS3 Label",
    },
    "tes_ti_msk_night": {
        "url": f"{PDS_TES_BASE}/global_ti_msk_night_2007.img",
        "dest": "data/raw/tes_timap/global_ti_msk_night_2007.img",
        "expected_bytes": 25920000,
        "group": "tes_timap",
        "description": "MGS TES Nightside Thermal Inertia Interpolation Mask (20 ppd)",
    },
    "tes_ti_msk_night_lbl": {
        "url": f"{PDS_TES_BASE}/global_ti_msk_night_2007.lbl",
        "dest": "data/raw/tes_timap/global_ti_msk_night_2007.lbl",
        "expected_bytes": None,
        "group": "tes_timap",
        "description": "MGS TES Nightside Mask PDS3 Label",
    },
    "tes_ti_day": {
        "url": f"{PDS_TES_BASE}/global_ti_day_2007.img",
        "dest": "data/raw/tes_timap/global_ti_day_2007.img",
        "expected_bytes": 51840000,
        "group": "tes_timap",
        "description": "MGS TES Dayside Thermal Inertia (20 ppd, Putzig & Mellon 2007)",
    },
    "tes_ti_day_lbl": {
        "url": f"{PDS_TES_BASE}/global_ti_day_2007.lbl",
        "dest": "data/raw/tes_timap/global_ti_day_2007.lbl",
        "expected_bytes": None,
        "group": "tes_timap",
        "description": "MGS TES Dayside Thermal Inertia PDS3 Label",
    },
    "tes_ti_msk_day": {
        "url": f"{PDS_TES_BASE}/global_ti_msk_day_2007.img",
        "dest": "data/raw/tes_timap/global_ti_msk_day_2007.img",
        "expected_bytes": 25920000,
        "group": "tes_timap",
        "description": "MGS TES Dayside Thermal Inertia Interpolation Mask (20 ppd)",
    },
    "tes_ti_msk_day_lbl": {
        "url": f"{PDS_TES_BASE}/global_ti_msk_day_2007.lbl",
        "dest": "data/raw/tes_timap/global_ti_msk_day_2007.lbl",
        "expected_bytes": None,
        "group": "tes_timap",
        "description": "MGS TES Dayside Mask PDS3 Label",
    },
    "tes_ti_datainfo": {
        "url": f"{PDS_TES_BASE}/datainfo.txt",
        "dest": "data/raw/tes_timap/datainfo.txt",
        "expected_bytes": None,
        "group": "tes_timap",
        "description": "MGS TES TIMAP DATAINFO documentation",
    },
    # 3. ASU JMARS Numeric VICAR Grids (8 ppd global TES + 64/16 ppd Arcadia THEMIS TI)
    "asu_tes_albedo_8ppd": {
        "url": (
            f"{ASU_WMS_BASE}?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1"
            "&LAYERS=TES_Lambert_Albedo_numeric&SRS=EPSG:4326"
            "&BBOX=-180,-90,180,90&WIDTH=2880&HEIGHT=1440&FORMAT=image/vicar"
        ),
        "dest": "data/raw/asu_tes/tes_lambert_albedo_8ppd.vic",
        "expected_bytes": 16600320,
        "vicar_shape": (1440, 2880),
        "group": "asu",
        "description": "ASU MGS TES Bolometric Lambert Albedo (8 ppd global numeric VICAR)",
    },
    "asu_tes_tmean_8ppd": {
        "url": (
            f"{ASU_WMS_BASE}?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1"
            "&LAYERS=mars_yearly_avg_temperature_v1.0&SRS=EPSG:4326"
            "&BBOX=-180,-90,180,90&WIDTH=2880&HEIGHT=1440&FORMAT=image/vicar"
        ),
        "dest": "data/raw/asu_tes/mars_yearly_avg_temperature_8ppd.vic",
        "expected_bytes": 16600320,
        "vicar_shape": (1440, 2880),
        "group": "asu",
        "description": "ASU MGS TES Annual Mean Surface Temperature (8 ppd global numeric VICAR, K)",
    },
    "asu_themis_ti_arcadia_64ppd": {
        "url": (
            f"{ASU_WMS_BASE}?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1"
            "&LAYERS=thm_ti_100m_32bit&SRS=EPSG:4326"
            "&BBOX=-180,37,-155,50&WIDTH=1600&HEIGHT=832&FORMAT=image/vicar"
        ),
        "dest": "data/raw/asu_themis/arcadia_thm_ti_64ppd.vic",
        "expected_bytes": 5331200,
        "vicar_shape": (832, 1600),
        "group": "asu",
        "description": "ASU THEMIS 100m Quantitative Thermal Inertia over Arcadia (64 ppd VICAR)",
    },
    "asu_themis_ti_arcadia_16ppd": {
        "url": (
            f"{ASU_WMS_BASE}?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1"
            "&LAYERS=thm_ti_100m_32bit&SRS=EPSG:4326"
            "&BBOX=-180,37,-155,50&WIDTH=400&HEIGHT=208&FORMAT=image/vicar"
        ),
        "dest": "data/raw/asu_themis/arcadia_thm_ti_16ppd.vic",
        "expected_bytes": 334400,
        "vicar_shape": (208, 400),
        "group": "asu",
        "description": "ASU THEMIS 100m Quantitative Thermal Inertia over Arcadia (16 ppd VICAR)",
    },
    # 4. External Independent Validation Grid: Piqueux et al. (2019), doi:10.22002/D1.1316
    "piqueux_lat": {
        "url": f"{CALTECH_BASE}/Lat.ascii?download=1",
        "dest": "data/raw/piqueux2019/Lat.ascii",
        "expected_bytes": 2660,
        "md5": "9b70d4b2f0297594ce7e02494cf8564b",
        "group": "piqueux2019",
        "description": "Piqueux et al. (2019) MCS Ice Depth Grid Latitudes",
    },
    "piqueux_lon": {
        "url": f"{CALTECH_BASE}/Lon.ascii?download=1",
        "dest": "data/raw/piqueux2019/Lon.ascii",
        "expected_bytes": 4820,
        "md5": "c60b8ff5f8b0bc603c92967862ad7431",
        "group": "piqueux2019",
        "description": "Piqueux et al. (2019) MCS Ice Depth Grid Longitudes",
    },
    "piqueux_dm": {
        "url": f"{CALTECH_BASE}/d_m.ascii?download=1",
        "dest": "data/raw/piqueux2019/d_m.ascii",
        "expected_bytes": 2434482,
        "md5": "080dd616a822fa74f20f4c923a1d79f1",
        "group": "piqueux2019",
        "description": "Piqueux et al. (2019) MCS Ice Table Depth (m) Out-of-Training Comparison Grid",
    },
    "piqueux_ti": {
        "url": f"{CALTECH_BASE}/TI_SI.ascii?download=1",
        "dest": "data/raw/piqueux2019/TI_SI.ascii",
        "expected_bytes": 2484261,
        "md5": "267810eb52f6c053dd2adefe4dc2010a",
        "group": "piqueux2019",
        "description": "Piqueux et al. (2019) MCS Surficial Regolith Thermal Inertia TI* (SI)",
    },
    "piqueux_notes": {
        "url": f"{CALTECH_BASE}/Notes.txt?download=1",
        "dest": "data/raw/piqueux2019/Notes.txt",
        "expected_bytes": 1926,
        "md5": "931c03a665d02755470be11becf7841b",
        "group": "piqueux2019",
        "description": "Piqueux et al. (2019) CaltechDATA README Notes",
    },
}
DATASET_REGISTRY.update(build_grs_summer_registry())


def get_ssl_context() -> ssl.SSLContext:
    """Use default verified system SSL context; fall back to certifi CA bundle only if needed."""
    ctx = ssl.create_default_context()
    try:
        import certifi
        # Keep system CAs first; if certifi exists it can be used on SSLCertVerificationError
        ctx._certifi_ca = certifi.where()  # type: ignore[attr-defined]
    except ImportError:
        pass
    return ctx


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_vicar(path: str, expected_shape: tuple) -> bool:
    with open(path, "rb") as f:
        head = f.read(8192)
    m = re.match(rb"LBLSIZE=(\d+)", head)
    if not m:
        return False
    lblsize = int(m.group(1))
    nl, ns = expected_shape
    return os.path.getsize(path) == lblsize + nl * ns * 4


def download_file(
    url: str,
    dest_path: str,
    expected_bytes: Optional[int] = None,
    expected_md5: Optional[str] = None,
    vicar_shape: Optional[tuple] = None,
    max_retries: int = 5,
    chunk_size: int = 65536,
    quiet: bool = False,
) -> bool:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if os.path.exists(dest_path):
        current_size = os.path.getsize(dest_path)
        size_ok = (expected_bytes is None and current_size > 0) or (current_size == expected_bytes)
        md5_ok = (expected_md5 is None) or (_md5(dest_path) == expected_md5)
        vic_ok = (vicar_shape is None) or _validate_vicar(dest_path, vicar_shape)
        if size_ok and md5_ok and vic_ok:
            if not quiet:
                print(f"[EXISTS] {dest_path} ({current_size:,} bytes). Skipping.")
            return True

    ctx = get_ssl_context()
    tmp_path = dest_path + ".part"

    for attempt in range(1, max_retries + 1):
        try:
            if not quiet:
                print(f"[DOWNLOAD] Attempt {attempt}/{max_retries}: {url}")
            req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
            try:
                resp_cm = urllib.request.urlopen(req, timeout=120, context=ctx)
            except urllib.error.URLError as ssl_err:
                if isinstance(getattr(ssl_err, "reason", None), ssl.SSLCertVerificationError):
                    import certifi
                    ctx = ssl.create_default_context(cafile=certifi.where())
                    resp_cm = urllib.request.urlopen(req, timeout=120, context=ctx)
                else:
                    raise

            with resp_cm as response:
                with open(tmp_path, "wb") as f_out:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        f_out.write(chunk)

            final_size = os.path.getsize(tmp_path)
            if expected_bytes is not None and final_size != expected_bytes:
                print(f"[WARNING] Size mismatch for {dest_path}: {final_size} vs {expected_bytes}")
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                continue
            if expected_md5 is not None and _md5(tmp_path) != expected_md5:
                print(f"[WARNING] MD5 mismatch for {dest_path}")
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                continue
            if vicar_shape is not None and not _validate_vicar(tmp_path, vicar_shape):
                print(f"[WARNING] Invalid VICAR header/payload for {dest_path}")
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                continue

            os.replace(tmp_path, dest_path)
            if not quiet:
                print(f"[SUCCESS] {dest_path} ({final_size:,} bytes)")
            return True
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
            print(f"[ERROR] Attempt {attempt} ({dest_path}): {e}")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 16))
    return False


def verify_all_datasets() -> bool:
    print("\nDATASET VERIFICATION")
    all_ok = True
    ok_count = 0
    for key, info in DATASET_REGISTRY.items():
        path = info["dest"]
        exp = info.get("expected_bytes")
        md5_exp = info.get("md5")
        vic_shape = info.get("vicar_shape")
        if not os.path.exists(path):
            print(f"  MISSING: {path}")
            all_ok = False
            continue
        actual = os.path.getsize(path)
        if exp is not None and actual != exp:
            print(f"  SIZE MISMATCH: {path}: {actual:,} vs {exp:,}")
            all_ok = False
            continue
        if actual == 0:
            print(f"  EMPTY FILE: {path}")
            all_ok = False
            continue
        if md5_exp is not None and _md5(path) != md5_exp:
            print(f"  MD5 MISMATCH: {path}")
            all_ok = False
            continue
        if vic_shape is not None and not _validate_vicar(path, vic_shape):
            print(f"  INVALID VICAR: {path}")
            all_ok = False
            continue
        ok_count += 1
        if info["group"] != "grs" or key == "grs_cols_fmt":
            print(f"  Confirmed: {path} ({actual:,} bytes)")
    print(f"  Verified {ok_count}/{len(DATASET_REGISTRY)} registered planetary archive files.")
    return all_ok


def main():
    parser = argparse.ArgumentParser(description="Download verified NASA PDS, ASU, and CaltechDATA datasets.")
    parser.add_argument(
        "--target",
        choices=["all", "mola", "grs", "tes_timap", "asu", "piqueux2019"],
        default="all",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        all_ok = verify_all_datasets()
        sys.exit(0 if all_ok else 1)

    targets = (
        list(DATASET_REGISTRY.keys())
        if args.target == "all"
        else [k for k, v in DATASET_REGISTRY.items() if v["group"] == args.target]
    )
    for key in targets:
        item = DATASET_REGISTRY[key]
        ok = download_file(
            item["url"],
            item["dest"],
            expected_bytes=item.get("expected_bytes"),
            expected_md5=item.get("md5"),
            vicar_shape=item.get("vicar_shape"),
            quiet=args.quiet,
        )
        if not ok:
            print(f"[FATAL] Failed to download {key} ({item['url']})", file=sys.stderr)
            sys.exit(1)

    if args.target == "all":
        all_ok = verify_all_datasets()
        sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
