#!/usr/bin/env bash
# ==============================================================================
# Master Pipeline Execution Script
# "Physics-informed censored Bayesian spatial fusion of shallow ground ice in Arcadia Planitia, Mars"
# Author: Sreyas S. S. (Amity Institute of Geoinformatics and Remote Sensing, Amity University, Noida; sreyassanker001@gmail.com)
# Target: Advances in Space Research (Elsevier / COSPAR) Submission
# ==============================================================================

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Stage 1: Verify Python environment and package dependencies
echo -e "${CYAN}[Stage 1/6] Checking Python runtime and scientific dependencies...${NC}"
python3 -c "
import sys
required = ['numpy', 'scipy', 'sklearn', 'matplotlib', 'shapefile', 'pandas', 'openpyxl', 'PIL', 'certifi']
missing = []
for pkg in required:
    try:
        __import__(pkg)
    except ImportError:
        missing.append(pkg)
if missing:
    print(f'Error: Missing packages {missing}. Install via: pip install -r requirements.txt', file=sys.stderr)
    sys.exit(1)
print(f'Python {sys.version.split()[0]} and all required libraries confirmed.')
"

# Stage 2: Verify registered raw NASA PDS, ASU, and CaltechDATA archives
echo -e "\n${YELLOW}[Stage 2/6] Verifying raw planetary remote sensing archives...${NC}"
python3 scripts/01_data_acquisition/download_pipeline.py --verify-only

# Stage 3: Compile N=109 ground truth, build 64/16 ppd cubes, and run 7-check integrity suite
echo -e "\n${YELLOW}[Stage 3/6] Compiling ground truth catalogs, building spatial cubes, and verifying integrity...${NC}"
python3 scripts/02_preprocessing/compile_ground_truth.py
python3 scripts/02_preprocessing/build_processed_cube.py
python3 scripts/01_data_acquisition/verify_datasets.py

# Stage 4: Fit the fixed joint censored model and run exposure validation/sensitivity analyses.
echo -e "\n${YELLOW}[Stage 4/6] Fitting the joint censored model and running exposure/spatial audits...${NC}"
python3 scripts/03_modeling/train_model.py
python3 scripts/03_modeling/run_ablation_and_audit.py
python3 scripts/03_modeling/publication_audit.py

# Stage 5: Export Source Data CSVs and consolidated master Excel workbook (required before Figs 3-6)
echo -e "\n${YELLOW}[Stage 5/6] Exporting publication Source Data CSVs and master workbook...${NC}"
python3 scripts/04_visualization/export_source_data.py

# Stage 6: Render publication figures (TrueType PDFs + 24-bit RGB PNGs mirrored to asr-submission/)
echo -e "\n${YELLOW}[Stage 6/6] Rendering publication figures (Figures 1-6)...${NC}"
for fig in fig1_study_area fig2_methodology_architecture fig3_empirical_validation fig4_arcadia_inversion_composite fig5_landing_sites_and_topography fig6_top_sites_scorecard; do
    python3 "scripts/04_visualization/${fig}.py"
done

echo -e "\n${GREEN}================================================================================${NC}"
echo -e "${GREEN}  PIPELINE COMPLETE — ALL DELIVERABLES GENERATED SUCCESSFULLY!        ${NC}"
echo -e "${GREEN}================================================================================${NC}"
echo "Primary Deliverables:"
echo "  • Publication Figures: ${CYAN}figures/fig1..6.{png,pdf}${NC} & ${CYAN}asr-submission/Figure_1..6.png${NC}"
echo "  • Source Data:         ${CYAN}data/source_data/${NC} (11 CSV tables + SourceData_Master.xlsx)"
echo "  • Ground Truth GIS:    ${CYAN}data/shapefiles/${NC} & ${CYAN}data/ground_truth/${NC}"
echo "  • Processed Outputs:   ${CYAN}data/processed/arcadia_inversion_results.npz${NC}, ${CYAN}evaluation_metrics.json${NC}, ${CYAN}ablation_audit_results.json${NC}, ${CYAN}publication_audit_results.json${NC}"
echo -e "${GREEN}================================================================================${NC}\n"
