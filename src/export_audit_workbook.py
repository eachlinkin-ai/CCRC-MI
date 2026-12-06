from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path


NODE_EXE = Path(os.environ.get("NODE_EXE", "node"))
NODE_MODULES = Path(os.environ.get("NODE_MODULES", "node_modules"))


SHEET_FILES = {
    "Summary": "summary.csv",
    "Baseline_Manifest": "baseline_manifest.csv",
    "Model_Fidelity_Cards": "model_fidelity_cards.csv",
    "Model_LOSO": "model_loso.csv",
    "Risk_Calibration": "risk_calibration.csv",
    "Selective_Prediction": "selective_prediction.csv",
    "Counterfactual_Validity": "counterfactual_validity.csv",
    "Model_Tiers": "model_tiers.csv",
    "Reliability_Map": "reliability_map.csv",
    "Stability_Model_Labels": "stability_model_labels.csv",
    "Stability_Group_CI": "stability_group_bootstrap_ci.csv",
    "Stability_LOMO_Detail": "stability_lomo_detail.csv",
    "Three_Layer_Model_Scores": "three_layer_model_scores.csv",
    "Three_Layer_Components": "three_layer_evidence_components.csv",
    "Three_Layer_Group_Stats": "three_layer_group_stats.csv",
    "Three_Layer_Claim_Checks": "three_layer_claim_checks.csv",
    "Paper_Core_Claims": "paper_core_claims.csv",
    "Matched_Pair_Summary": "matched_pair_summary.csv",
    "Dose_Response": "dose_response_curves.csv",
    "Saliency_Band_Relevance": "saliency_band_relevance.csv",
    "Topomap_Alignment": "topomap_alignment.csv",
    "Case_Studies": "case_studies.csv",
    "External_Validation": "external_validation_protocol.csv",
    "External_Data_Provenance": "external_data_provenance.csv",
    "Artifact_Injection_Summary": "external_artifact_injection_summary.csv",
    "Artifact_Injection_Groups": "external_artifact_injection_group_stats.csv",
    "Artifact_Injection_Contrasts": "external_artifact_injection_contrasts.csv",
    "Artifact_Injection_Contrasts_CI": "external_artifact_injection_contrasts_ci.csv",
    "Artifact_Injection_Main12_CI": "external_artifact_injection_main12_ci.csv",
    "Artifact_Injection_Trial": "external_artifact_injection_trial.csv",
    "PhysioNet_Provenance": "external_physionet_provenance.csv",
    "PhysioNet_Model_LOSO": "external_physionet_model_loso.csv",
    "PhysioNet_Model_Summary": "external_physionet_model_summary.csv",
    "PhysioNet_Group_Stats": "external_physionet_group_stats.csv",
    "PhysioNet_Model_Consistency": "external_physionet_model_consistency.csv",
    "PhysioNet_Rank_Consistency": "external_physionet_rank_consistency.csv",
    "PhysioNet_Bootstrap_CI": "external_physionet_bootstrap_ci.csv",
    "PhysioNet_Subjects": "external_physionet_subject_summary.csv",
    "PhysioNet_Trial_Audit": "external_physionet_trial_audit.csv",
    "Clean_MI_QC_Manifest": "clean_mi_qc_trial_manifest.csv",
    "Clean_MI_QC_Model": "clean_mi_qc_model_summary.csv",
    "Clean_MI_QC_Group": "clean_mi_qc_group_stats.csv",
    "Clean_MI_QC_Sensitivity": "clean_mi_qc_sensitivity.csv",
    "Audit_Usefulness": "audit_usefulness.csv",
    "Audit_Claim_Summary": "audit_claim_summary.csv",
    "Audit_Validity_Tests": "audit_validity_tests.csv",
    "Risk_Bin_Analysis": "risk_bin_analysis.csv",
    "Artifact_Groups": "artifact_groups.csv",
    "Artifact_Group_Stats": "artifact_group_statistics.csv",
    "Trial_Risk": "trial_risk_scores_xlsx.csv",
    "Protocol_Checks": "protocol_checks.csv",
}


def _ensure_node_modules_link(work_dir: Path) -> None:
    link = work_dir / "node_modules"
    if link.exists():
        return
    try:
        os.symlink(NODE_MODULES, link, target_is_directory=True)
    except OSError:
        subprocess.check_call([
            "powershell",
            "-NoProfile",
            "-Command",
            f"New-Item -ItemType Junction -Path '{link}' -Target '{NODE_MODULES}' | Out-Null",
        ])


def _write_builder(work_dir: Path) -> Path:
    builder = work_dir / "build_audit_workbook.mjs"
    sheet_entries = ",\n".join(
        f'  ["{sheet}", "{csv}"]' for sheet, csv in SHEET_FILES.items()
    )
    builder.write_text(f"""
import fs from "node:fs/promises";
import path from "node:path";
import {{ SpreadsheetFile, Workbook }} from "@oai/artifact-tool";

const outDir = process.argv[2];
const workbook = Workbook.create();
const sheetFiles = [
{sheet_entries}
];

for (const [sheetName, csvName] of sheetFiles) {{
  const csvPath = path.join(outDir, csvName);
  try {{
    const csvText = await fs.readFile(csvPath, "utf8");
    await workbook.fromCSV(csvText, {{ sheetName }});
  }} catch (err) {{
    const sheet = workbook.worksheets.add(sheetName);
    sheet.getRange("A1:B2").values = [["status", "message"], ["missing", String(err.message || err)]];
  }}
}}

for (const [sheetName] of sheetFiles) {{
  const sheet = workbook.worksheets.getItem(sheetName);
  sheet.showGridLines = false;
  try {{ sheet.freezePanes.freezeRows(1); }} catch {{}}
  const used = sheet.getUsedRange(true);
  if (used) {{
    const header = sheet.getRange("A1:Z1");
    header.format = {{
      fill: "#1F4E78",
      font: {{ bold: true, color: "#FFFFFF" }},
      wrapText: true,
      horizontalAlignment: "center",
    }};
    used.format.borders = {{ preset: "outside", style: "thin", color: "#D9E2F3" }};
    used.format.autofitColumns();
  }}
}}

const summary = workbook.worksheets.getItem("Summary");
summary.getRange("A1:Z1").format.fill = "#0F766E";

await fs.mkdir(path.join(outDir, "previews"), {{ recursive: true }});
for (const [sheetName] of sheetFiles) {{
  try {{
    const preview = await workbook.render({{ sheetName, autoCrop: "all", scale: 1, format: "png" }});
    await fs.writeFile(
      path.join(outDir, "previews", `${{sheetName}}.png`),
      new Uint8Array(await preview.arrayBuffer())
    );
  }} catch (err) {{
    await fs.writeFile(path.join(outDir, "previews", `${{sheetName}}.render_error.txt`), String(err.message || err));
  }}
}}

const errors = await workbook.inspect({{
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\\\?|#N/A",
  options: {{ useRegex: true, maxResults: 300 }},
  summary: "final formula error scan",
}});
await fs.writeFile(path.join(outDir, "workbook_error_scan.ndjson"), errors.ndjson);

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(path.join(outDir, "audit_results.xlsx"));
""".lstrip(), encoding="utf-8")
    return builder


def export_workbook(output_dir: str | Path) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trial_sheet = out_dir / SHEET_FILES["Trial_Risk"]
    if trial_sheet.exists() and trial_sheet.stat().st_size > 10_000_000:
        return export_workbook_openpyxl(
            out_dir,
            fallback_reason=f"large Trial_Risk sheet ({trial_sheet.stat().st_size} bytes)",
        )
    _ensure_node_modules_link(out_dir)
    builder = _write_builder(out_dir)
    node = NODE_EXE if NODE_EXE.exists() else Path("node")
    env = os.environ.copy()
    env["NODE_OPTIONS"] = f"{env.get('NODE_OPTIONS', '')} --max-old-space-size=8192".strip()
    try:
        subprocess.check_call([str(node), str(builder), str(out_dir)], cwd=str(out_dir), env=env)
        return out_dir / "audit_results.xlsx"
    except (subprocess.CalledProcessError, MemoryError) as exc:
        return export_workbook_openpyxl(out_dir, fallback_reason=str(exc))


def _styled_header_cells(ws, values: list[str]):
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Alignment, Font, PatternFill

    fill = PatternFill(fill_type="solid", fgColor="1F4E78")
    font = Font(bold=True, color="FFFFFF")
    align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cells = []
    for value in values:
        cell = WriteOnlyCell(ws, value=value)
        cell.fill = fill
        cell.font = font
        cell.alignment = align
        cells.append(cell)
    return cells


def export_workbook_openpyxl(output_dir: str | Path, *, fallback_reason: str = "") -> Path:
    """Memory-safe workbook fallback for large audit runs.

    The artifact-tool renderer is convenient for previews, but it can exceed
    Node heap limits on the full 18-model trial sheet. This writer preserves
    the required XLSX sheets using openpyxl's streaming mode.
    """
    from openpyxl import Workbook

    out_dir = Path(output_dir)
    wb = Workbook(write_only=True)
    for sheet_name, csv_name in SHEET_FILES.items():
        ws = wb.create_sheet(title=sheet_name[:31])
        csv_path = out_dir / csv_name
        if not csv_path.exists():
            ws.append(_styled_header_cells(ws, ["status", "message"]))
            ws.append(["missing", f"{csv_name} not found"])
            continue
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                ws.append(_styled_header_cells(ws, ["status", "message"]))
                ws.append(["empty", f"{csv_name} is empty"])
                continue
            ws.append(_styled_header_cells(ws, header))
            for row in reader:
                ws.append(row)

    output = out_dir / "audit_results.xlsx"
    wb.save(output)
    scan = {
        "mode": "openpyxl_streaming_fallback",
        "fallback_reason": fallback_reason,
        "formula_error_scan": "not_applicable_csv_values_only",
    }
    (out_dir / "workbook_error_scan.ndjson").write_text(json.dumps(scan, ensure_ascii=False) + "\n", encoding="utf-8")
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(exist_ok=True)
    (preview_dir / "README.rendering.txt").write_text(
        "Workbook was exported with openpyxl streaming fallback because Node artifact rendering exceeded heap memory. "
        "PNG sheet previews were not regenerated for this large 18-model workbook.\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    print(export_workbook(args.output_dir))


if __name__ == "__main__":
    main()
