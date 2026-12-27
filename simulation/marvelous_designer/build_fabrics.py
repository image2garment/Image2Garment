"""Build Marvelous Designer fabric files (.jfab) from a CSV with the 18 fabric parameters.

    python build_fabrics.py --csv image2garment.csv --template template.jfab --out fabrics/image2garment

Writes one file per row, named after its `garment` column. A CSV with a single row and no such column (one fixed
material for all garments) gives <csv name>.jfab. The template is any fabric exported from Marvelous Designer as
.jfab: it supplies the fields that the 18 parameters do not cover.
"""
import argparse
import csv
import json
import math
from pathlib import Path

# CSV column -> field in the .jfab. The fields without _v2 (fBvK, fBuK, ...) are the older bending and shear format,
# which Marvelous Designer recomputes itself.
COLUMN_TO_JFAB_FIELD = {
    "Stretch_Warp_Stiffness_gs2": "fSuK",
    "Stretch_Weft_Stiffness_gs2": "fSvK",
    "Shear_Left_Stiffness_gs2": "fLeftShearK_v2",
    "Shear_Right_Stiffness_gs2": "fRightShearK_v2",
    "Bending_Warp_Stiffness_gmm2s2": "fBvK_v2",
    "Bending_Weft_Stiffness_gmm2s2": "fBuK_v2",
    "Bending_Bias_Left_Stiffness_gmm2s2": "fBLeftShearK_v2",
    "Bending_Bias_Right_Stiffness_gmm2s2": "fBRightShearK_v2",
    "Buckling_Stiffness_Warp": "fBucklingStiffnessV",
    "Buckling_Stiffness_Weft": "fBucklingStiffnessU",
    "Buckling_Stiffness_Bias_Left": "fBucklingStiffnessLeftShear",
    "Buckling_Stiffness_Bias_Right": "fBucklingStiffnessH",
    "Buckling_Ratio_Warp": "fBvLR",
    "Buckling_Ratio_Weft": "fBuLR",
    "Buckling_Ratio_Bias_Left": "fBLeftShearLR",
    "Buckling_Ratio_Bias_Right": "fBhLR",
    "Thickness_mm": "fThickness",
}
GSM_TO_DENSITY = 1e-6  # Weight_gsm (g/m^2) -> fDensity (g/mm^2)
FRICTION = 0.03  # the same for every fabric
INTERNAL_DAMPING = 0.0001  # the same for every fabric


def build_fabric(template_text: str, row: dict, path) -> None:
    fabric = json.loads(template_text)
    physics = fabric["mapPhysical"]
    for column in [*COLUMN_TO_JFAB_FIELD, "Weight_gsm"]:
        if not math.isfinite(float(row.get(column) or "nan")):
            raise SystemExit(f"{path}: {column} is missing or not a number")
    for column, field in COLUMN_TO_JFAB_FIELD.items():
        physics[field] = float(row[column])
    physics["fDensity"] = float(row["Weight_gsm"]) * GSM_TO_DENSITY
    physics["fIDS"] = INTERNAL_DAMPING
    physics["fFriction"] = FRICTION
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fabric, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--id-column", default="garment")
    args = parser.parse_args()

    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    names = [row.get(args.id_column) for row in rows]
    if len(rows) == 1 and not names[0]:
        names = [args.csv.stem]
    if not rows or not all(names) or len(set(names)) != len(names):
        raise SystemExit(f"{args.csv}: needs a `{args.id_column}` column with a unique name in every row")

    template = args.template.read_text(encoding="utf-8")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, row in zip(names, rows):
        build_fabric(template, row, args.out / f"{name}.jfab")
    print(f"{len(rows)} fabrics written to {args.out}")


if __name__ == "__main__":
    main()
