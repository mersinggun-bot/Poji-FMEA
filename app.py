import os
import re
import io
import json
import time
import zipfile
import xml.etree.ElementTree as ET
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side

st.set_page_config(page_title="AWM E-SOP to PojiFMEA Generator", layout="wide")

PRIMARY_MODEL = "gemini-3.5-flash-lite"

# --- Pydantic Schemas ---
class PFMEARow(BaseModel):
    process_step: str = Field(description="Process Step / Function including step code, sequence, operation, JIG No, and Parts No")
    requirements: str = Field(description="Critical product/process requirements and diagram callouts")
    failure_mode: str = Field(description="Potential Failure Mode (what could go wrong at this step)")
    failure_effect: str = Field(description="Potential Effects of Failure on the assembly or end customer")
    severity: int = Field(description="Severity score from 1 to 10 (1=no effect, 5=moderate rework/degradation, 7-8=loss of primary function/line stop, 9-10=safety/regulatory hazard)")
    classification: str = Field(description="Special characteristic classification if applicable (e.g., 'CC' for Critical/Safety, 'SC' for Significant/Fit-Function, or '' if standard)")
    failure_cause: str = Field(description="Potential Causes of Failure (operator error, machine/jig issue, material)")
    occurrence: int = Field(description="Occurrence score from 1 to 10 (1=nearly impossible, 2-3=low/isolated, 4-6=moderate/occasional, 7-10=high/frequent)")
    prevention_controls: str = Field(description="Current Process Controls (Prevention) such as WI, E-SOP, operator training, or mechanical jig pin")
    detection_controls: str = Field(description="Current Process Controls (Detection) such as operator visual check, self-check, or manual gauge")
    detection: int = Field(description="Detection score from 1 to 10 (1=almost certain auto-stop, 2-4=good fixture/gauge check, 5-7=visual/manual check, 8-10=hard to detect visually)")
    recommended_actions: str = Field(description="Low-cost, practical Recommended Actions ONLY (e.g., Update WI/E-SOP with visual callout, add simple mechanical stopper/pokayoke pin, one-point lesson, first-piece buy-off). NEVER suggest expensive sensors, vision cameras, barcode scanners, or automated machines.")

class PFMEAResponse(BaseModel):
    rows: list[PFMEARow]

class BatchStepItem(BaseModel):
    step_id: str = Field(description="The exact step ID provided in the input (e.g., S0001)")
    process_step: str = Field(description="Clean Process Step / Function text")
    requirements: str = Field(description="Critical product/process requirements")
    failure_mode: str = Field(description="Potential Failure Mode")
    failure_effect: str = Field(description="Potential Effects of Failure")
    severity: int = Field(description="Severity score from 1 to 10")
    classification: str = Field(description="Classification ('CC', 'SC', or '' if standard)")
    failure_cause: str = Field(description="Potential Causes of Failure")
    occurrence: int = Field(description="Occurrence score from 1 to 10")
    prevention_controls: str = Field(description="Current Process Controls (Prevention)")
    detection_controls: str = Field(description="Current Process Controls (Detection)")
    detection: int = Field(description="Detection score from 1 to 10")
    recommended_actions: str = Field(description="Low-cost, practical Recommended Actions ONLY (e.g., Update WI/E-SOP, simple mechanical jig pin/stopper, operator briefing, first-piece check). NEVER suggest sensors, vision systems, scanners, or costly automation.")

class BatchPFMEAResponse(BaseModel):
    items: list[BatchStepItem]

# --- Exact Company PFMEA Columns ---
COLUMNS = [
    "Process Step / Function",
    "Requirements",
    "Potential Failure Mode",
    "Potential Effects of Failure",
    "Severity",
    "Classification",
    "Potential Causes of Failure",
    "Occurrence",
    "Current Process Controls (Prevention)",
    "Current Process Controls (Detection)",
    "Detection",
    "RPN",
    "Recommended Actions",
    "Responsibility & Target Completion Date",
    "Actions Taken & Completion Date",
    "New Severity",
    "New Occurrence",
    "New Detection",
    "New RPN",
]

if "pfmea_df" not in st.session_state:
    st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)

if "awm_steps" not in st.session_state:
    st.session_state.awm_steps = {}

if "zip_bytes" not in st.session_state:
    st.session_state.zip_bytes = None

if "selected_step_idx" not in st.session_state:
    st.session_state.selected_step_idx = 0

if "batch_excel_bytes" not in st.session_state:
    st.session_state.batch_excel_bytes = None

if "batch_status_msg" not in st.session_state:
    st.session_state.batch_status_msg = ""

# --- Helper: Parse AWM E-SOP ZIP Package using built-in xml.etree ---
def parse_awm_zip(zip_bytes: bytes):
    steps_found = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        all_files = zf.namelist()

        image_lookup = {}
        for f in all_files:
            lower_f = f.lower()
            if lower_f.endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif")):
                base = os.path.basename(f).lower()
                image_lookup[base] = f

        data_file = None
        for f in all_files:
            base = os.path.basename(f).lower()
            if base == "awm_data" or base.startswith("awm_data."):
                data_file = f
                break

        if not data_file:
            return steps_found

        raw_bytes = zf.read(data_file)
        xml_text = raw_bytes.decode("utf-8", errors="ignore").strip()
        xml_text = xml_text.lstrip("\ufeff")

        root = ET.fromstring(xml_text)

        current_section = ""
        step_counter = 0

        for step_tag in root.findall(".//step"):
            seq_no = step_tag.attrib.get("no", "")
            stepinfo = step_tag.find("stepinfo")

            dspno = ""
            name = ""
            steptime = ""
            extra_items = []

            if stepinfo is not None:
                dspno_el = stepinfo.find("dspno")
                name_el = stepinfo.find("name")
                time_el = stepinfo.find("steptime")

                dspno = (dspno_el.text or "").strip() if dspno_el is not None else ""
                name = (name_el.text or "").strip() if name_el is not None else ""
                steptime = (time_el.text or "").strip() if time_el is not None else ""

                for item_el in stepinfo.findall("item"):
                    val = (item_el.text or "").strip()
                    if val:
                        extra_items.append(val)

            if name.startswith("***") and name.endswith("***"):
                current_section = name.strip("* ").strip()
                continue

            if not dspno and not name:
                continue

            parts_list = []
            for up in step_tag.findall(".//usepart"):
                els = [(e.text or "").strip() for e in up.findall("element") if (e.text or "").strip()]
                if els:
                    parts_list.append(" | ".join(els))

            details_list = []
            for det in step_tag.findall(".//detail"):
                det_text = "".join(det.itertext()).strip()
                if det_text:
                    details_list.append(det_text)

            img_zip_paths = []
            for tag_name in ("playname", "image"):
                for el in step_tag.findall(f".//{tag_name}"):
                    img_name = (el.text or "").strip()
                    if img_name and img_name.lower() in image_lookup:
                        matched = image_lookup[img_name.lower()]
                        if matched not in img_zip_paths:
                            img_zip_paths.append(matched)

            lines = []
            if current_section:
                lines.append(f"Process Section: {current_section}")
            if dspno:
                lines.append(f"Step Code: {dspno}")
            if seq_no:
                lines.append(f"Sequence No: {seq_no}")
            if name:
                lines.append(f"Work / Operation: {name}")
            if steptime:
                lines.append(f"Standard Time: {steptime}")
            if extra_items:
                lines.append("JIG / Tool / Torque Info: " + " | ".join(extra_items))
            if parts_list:
                lines.append("Parts Used:\n- " + "\n- ".join(parts_list))
            if details_list:
                lines.append("Work Instruction Details:\n" + "\n".join(details_list))

            step_counter += 1
            step_id = dspno if dspno else f"Seq {seq_no}"
            section_prefix = f"[{current_section}] " if current_section else ""
            label = f"{step_counter:03d}. {step_id} — {section_prefix}{name}"

            if label in steps_found:
                label = f"{label} (Seq {seq_no})"

            steps_found[label] = {
                "step_id": step_id,
                "section": current_section,
                "dspno": dspno,
                "seq_no": seq_no,
                "name": name,
                "has_parts": len(parts_list) > 0,
                "raw_text": "\n".join(lines),
                "img_zip_paths": img_zip_paths,
            }

    return steps_found

# --- Helper: Resize Image for Fast Upload ---
def prepare_image_fast(pil_img: Image.Image, max_dim: int = 1024) -> Image.Image:
    img = pil_img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return img

# --- Helper: Retry Wrapper for 503 / 429 ---
def call_gemini_with_retry(client, contents, schema_cls, max_retries: int = 5):
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=PRIMARY_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=0.2,
                ),
            )
        except Exception as e:
            err_str = str(e)
            is_transient = ("503" in err_str) or ("429" in err_str) or ("UNAVAILABLE" in err_str) or ("RESOURCE_EXHAUSTED" in err_str)
            if is_transient and attempt < max_retries - 1:
                wait_sec = 4 * (2 ** attempt)
                time.sleep(wait_sec)
                continue
            raise e

# --- Helper: Clamp & Calculate S/O/D/RPN ---
def clamp_rating(val, default=5):
    try:
        num = int(val)
        return max(1, min(10, num))
    except Exception:
        return default

# --- Shared Rules for Scoring & Low-Cost Actions ---
SCORING_AND_BUDGET_RULES = '''
SCORING & CLASSIFICATION RULES (MANDATORY FOR EVERY ROW):
- `severity` (1-10): Realistic AIAG PFMEA severity (e.g., 7-8 for functional failure/line stop, 5-6 for rework/cosmetic/fit issue, 9-10 only for safety/fire/electrical shock hazards).
- `classification`: Enter 'SC' if Severity is 7-8 (Significant Characteristic affecting fit/function), 'CC' if Severity is 9-10 (Critical/Safety Characteristic), or '' (empty string) for standard items (Severity 1-6).
- `occurrence` (1-10): Realistic likelihood based on current manual/jig controls (typically 2 to 5).
- `detection` (1-10): Realistic detection rating based on current visual/manual checks (typically 4 to 7 for visual/operator self-check, 2-3 if physical jig prevents wrong fit).

STRICT ZERO/LOW-BUDGET RECOMMENDED ACTIONS RULE:
- NEVER recommend expensive equipment, automation, sensors, optical/vision cameras, barcode/QR scanners, laser systems, PLC interlocks, or new automated testers.
- ONLY recommend zero-cost or very low-cost shop-floor actions such as:
  * Adding clear warning callouts, arrows, or photos in the E-SOP / Work Instruction (WI)
  * Adding simple mechanical fool-proofing (e.g., physical stopper pin, guide block, color-coded tape/marker on jig)
  * Operator One-Point Lesson (OPL) / daily line briefing reminder
  * First-piece buy-off check or self-check template/mark
'''

# --- Helper: Single Step Call ---
def generate_pfmea_single(api_key: str, step_text: str, image_obj=None, engineer_level: str = "Senior Engineer"):
    clean_key = api_key.strip()
    client = genai.Client(api_key=clean_key)

    if engineer_level == "Senior Engineer":
        persona_instruction = '''
        You are a senior Manufacturing & Quality Process Engineer creating a thorough, audit-ready Process FMEA (PFMEA) in English.
        3. Generate 2 to 3 realistic, deeply specific Potential Failure Modes tailored to the exact nuances of this step (e.g., exact missing component/chemical, wrong quantity, mis-positioning on jig, improper seating/screwing torque).
        4. Provide detailed, step-specific Potential Effects of Failure, Potential Causes of Failure, Current Process Controls (Prevention), Current Process Controls (Detection), and low-cost Recommended Actions.
        '''
    else:
        persona_instruction = '''
        You are a standard line Manufacturing Engineer creating a practical, routine Process FMEA (PFMEA) in English.
        3. Generate 1 to 2 straightforward, standard Potential Failure Modes for this step using common shop-floor templates (e.g., for screw fastening use standard 'Missing screw / Loose screw'; for PCB breaking use standard 'PCB crack / Damaged edge'; for general assembly use 'Wrong part / Improper seating'). Keep descriptions short and standard rather than overly detailed.
        4. Provide concise, standard Potential Effects of Failure, Potential Causes of Failure, Current Process Controls (Prevention), Current Process Controls (Detection), and basic low-cost Recommended Actions (e.g., 'Update WI callout', 'Operator visual self-check').
        '''

    prompt = f'''
    {persona_instruction}
    Analyze the provided Assembly-Work Manager (AWM) E-SOP step information and/or diagram image.

    Extract & Draft:
    1. Process Step / Function: Include the Step Code, Sequence No, Work operation, Part Numbers/Names, JIG No, and Torque specs if shown.
    2. Requirements: Exact assembly specs, quantities, and any callout instructions (e.g., yellow callout boxes on CAD diagrams).

    {SCORING_AND_BUDGET_RULES}
    '''

    contents = [prompt]
    if step_text:
        contents.append(f"E-SOP Extracted Data:\n{step_text}")
    if image_obj is not None:
        contents.append(prepare_image_fast(image_obj))

    response = call_gemini_with_retry(client, contents, PFMEAResponse)
    data = json.loads(response.text)

    new_rows = []
    for idx, item in enumerate(data.get("rows", [])):
        sev = clamp_rating(item.get("severity"), 6)
        occ = clamp_rating(item.get("occurrence"), 3)
        det = clamp_rating(item.get("detection"), 5)
        rpn = sev * occ * det

        new_rows.append({
            "Process Step / Function": item["process_step"] if idx == 0 else "",
            "Requirements": item["requirements"] if idx == 0 else "",
            "Potential Failure Mode": item["failure_mode"],
            "Potential Effects of Failure": item["failure_effect"],
            "Severity": sev,
            "Classification": item.get("classification", ""),
            "Potential Causes of Failure": item["failure_cause"],
            "Occurrence": occ,
            "Current Process Controls (Prevention)": item["prevention_controls"],
            "Current Process Controls (Detection)": item["detection_controls"],
            "Detection": det,
            "RPN": rpn,
            "Recommended Actions": item.get("recommended_actions", ""),
            "Responsibility & Target Completion Date": "",
            "Actions Taken & Completion Date": "",
            "New Severity": None,
            "New Occurrence": None,
            "New Detection": None,
            "New RPN": None,
        })
    return pd.DataFrame(new_rows)

# --- Helper: Build Formatted Excel with Dynamic Formulas & Physical Vertical Cell Merging ---
def build_formatted_excel(df: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    export_df = df.fillna("")
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name="PFMEA")
        ws = writer.sheets["PFMEA"]

        thin_side = Side(style="thin", color="808080")
        cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

        # Style header row
        header_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
        header_font = Font(bold=True, size=10)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
            cell.border = cell_border
        ws.row_dimensions[1].height = 32

        # Center-align numeric & classification columns (E, F, H, K, L, P, Q, R, S)
        center_cols = {5, 6, 8, 11, 12, 16, 17, 18, 19}

        # Style data cells & inject live Excel formulas
        max_row = ws.max_row
        max_col = ws.max_column
        for r in range(2, max_row + 1):
            for c in range(1, max_col + 1):
                cell = ws.cell(row=r, column=c)
                if c in center_cols:
                    cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="center")
                else:
                    cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="left")
                cell.border = cell_border

            # Convert numeric strings to actual integers so Excel formulas calculate cleanly
            for num_col in (5, 8, 11, 16, 17, 18):
                val = ws.cell(row=r, column=num_col).value
                if val not in (None, ""):
                    try:
                        ws.cell(row=r, column=num_col).value = int(float(val))
                    except Exception:
                        pass

            # Column F (6): Dynamic Classification formula based on Severity (E)
            ws.cell(row=r, column=6).value = f'=IF(ISNUMBER(E{r}),IF(E{r}>=9,"CC",IF(E{r}>=7,"SC","")),"")'

            # Column L (12): Dynamic RPN formula = Severity (E) * Occurrence (H) * Detection (K)
            ws.cell(row=r, column=12).value = f'=IF(COUNT(E{r},H{r},K{r})=3,E{r}*H{r}*K{r},"")'

            # Column S (19): Dynamic New RPN formula = New Severity (P) * New Occurrence (Q) * New Detection (R)
            ws.cell(row=r, column=19).value = f'=IF(COUNT(P{r},Q{r},R{r})=3,P{r}*Q{r}*R{r},"")'

        # Physically merge Column A (Process Step / Function) and Column B (Requirements)
        if max_row >= 2:
            group_start = 2
            for r in range(3, max_row + 2):
                val_a = ws.cell(row=r, column=1).value if r <= max_row else "NEW_GROUP"
                if val_a not in (None, ""):
                    group_end = r - 1
                    if group_end > group_start:
                        ws.merge_cells(start_row=group_start, start_column=1, end_row=group_end, end_column=1)
                        ws.merge_cells(start_row=group_start, start_column=2, end_row=group_end, end_column=2)
                    group_start = r

        # Set clean column widths for all 19 columns
        col_widths = {
            1: 36,  # Process Step / Function
            2: 32,  # Requirements
            3: 28,  # Potential Failure Mode
            4: 28,  # Potential Effects of Failure
            5: 10,  # Severity
            6: 13,  # Classification
            7: 32,  # Potential Causes of Failure
            8: 11,  # Occurrence
            9: 36,  # Current Process Controls (Prevention)
            10: 36, # Current Process Controls (Detection)
            11: 11, # Detection
            12: 10, # RPN
            13: 38, # Recommended Actions
            14: 26, # Responsibility & Target Completion Date
            15: 26, # Actions Taken & Completion Date
            16: 12, # New Severity
            17: 13, # New Occurrence
            18: 12, # New Detection
            19: 11, # New RPN
        }
        for col_idx, width in col_widths.items():
            col_letter = ws.cell(row=1, column=col_idx).column_letter
            ws.column_dimensions[col_letter].width = width

    return output.getvalue()

# --- Resolve API Key ---
secret_api_key = ""
try:
    if "GEMINI_API_KEY" in st.secrets:
        secret_api_key = st.secrets["GEMINI_API_KEY"].strip()
except Exception:
    pass

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Settings")
    if secret_api_key:
        st.success("✅ API Key loaded from Secrets")
        override_key = st.text_input("Override API Key (Optional)", type="password")
        api_key = override_key.strip() if override_key.strip() else secret_api_key
    else:
        api_key = st.text_input("Google Gemini API Key", type="password", help="Get a key from Google AI Studio").strip()

    st.caption(f"Model: `{PRIMARY_MODEL}`")
    st.divider()

    engineer_level = st.radio(
        "FMEA Detail Level",
        options=["Senior Engineer", "Engineer"],
        index=0,
        help="Senior Engineer: Detailed, unique analysis for every step. Engineer: Simpler, standardized answers that reuse the same FMEA for repeated operations (e.g., PCB Breaking, Fasten Screw)."
    )
    st.divider()

    if st.button("🗑️ Clear Single-Step Table"):
        st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)
        st.rerun()

# --- Main UI ---
st.title("🏭 AWM E-SOP → PojiFMEA Generator (English)")

tab_zip, tab_image = st.tabs(["📦 Option 1: Upload E-SOP ZIP Package", "🖼️ Option 2: Upload AWM Screenshot"])

# ==========================================
# TAB 1: E-SOP ZIP PACKAGE (BATCH + SINGLE)
# ==========================================
with tab_zip:
    uploaded_zip = st.file_uploader(
        "Upload your E-SOP ZIP folder (containing AWM_TOP.html & template/data/awm_data)",
        type=["zip"]
    )

    if uploaded_zip is not None:
        raw_zip = uploaded_zip.read()
        if st.session_state.zip_bytes != raw_zip:
            st.session_state.zip_bytes = raw_zip
            with st.spinner("Parsing awm_data XML & indexing diagrams..."):
                st.session_state.awm_steps = parse_awm_zip(raw_zip)
                st.session_state.selected_step_idx = 0
                st.session_state.batch_excel_bytes = None
                st.session_state.batch_status_msg = ""

    if st.session_state.awm_steps:
        step_labels = list(st.session_state.awm_steps.keys())
        total_steps = len(step_labels)
        st.success(f"✅ Indexed **{total_steps}** assembly steps from `awm_data`.")

        # --- SECTION A: BATCH GENERATE DIRECT TO MERGED EXCEL ---
        st.subheader("🚀 Batch Generate PFMEA to Excel")
        b_col1, b_col2, b_col3 = st.columns([1, 1, 2])
        with b_col1:
            start_step = st.number_input("Start Step # (1-based)", min_value=1, max_value=total_steps, value=1, step=1)
        with b_col2:
            end_step = st.number_input("End Step # (1-based)", min_value=1, max_value=total_steps, value=total_steps, step=1)
        with b_col3:
            st.write("")
            st.write("")
            skip_no_parts = st.checkbox(
                "Skip transition/check steps without parts (faster & cleaner)",
                value=False
            )

        selected_slice = step_labels[start_step - 1 : end_step]
        if skip_no_parts:
            selected_slice = [lbl for lbl in selected_slice if st.session_state.awm_steps[lbl]["has_parts"]]

        BATCH_SIZE = 10
        num_batches = max(1, (len(selected_slice) + BATCH_SIZE - 1) // BATCH_SIZE)
        est_seconds = num_batches * 5
        est_mins, est_secs = divmod(est_seconds, 60)
        est_str = f"~{est_mins}m {est_secs}s" if est_mins > 0 else f"~{est_secs}s"

        st.info(
            f"Ready to process **{len(selected_slice)} steps** in **{num_batches} batch(es)** under **{engineer_level}** mode "
            f"(Estimated time: **{est_str}**). Excel file includes live formulas for **Classification**, **RPN**, and **New RPN**."
        )

        if st.button("⚡ Start Batch Generation", type="primary", disabled=(len(selected_slice) == 0)):
            if not api_key:
                st.error("Please configure your Google Gemini API Key first.")
            else:
                client = genai.Client(api_key=api_key)
                progress_bar = st.progress(0)
                status_box = st.empty()

                all_batch_rows = []
                start_time = time.time()
                stopped_early = False

                for b_idx in range(num_batches):
                    chunk_labels = selected_slice[b_idx * BATCH_SIZE : (b_idx + 1) * BATCH_SIZE]
                    first_id = st.session_state.awm_steps[chunk_labels[0]]["step_id"]
                    last_id = st.session_state.awm_steps[chunk_labels[-1]]["step_id"]

                    elapsed = time.time() - start_time
                    if b_idx > 0:
                        avg_per_batch = elapsed / b_idx
                        rem_sec = int(avg_per_batch * (num_batches - b_idx))
                        rem_m, rem_s = divmod(rem_sec, 60)
                        eta_text = f"ETA: ~{rem_m}m {rem_s}s remaining" if rem_m > 0 else f"ETA: ~{rem_s}s remaining"
                    else:
                        eta_text = f"Est. total: {est_str}"

                    pct = int((b_idx / num_batches) * 100)
                    progress_bar.progress(pct)
                    status_box.info(
                        f"⏳ Processing **Batch {b_idx + 1}/{num_batches}** ({first_id} to {last_id}) — **{pct}%** | {eta_text}"
                    )

                    steps_payload = []
                    for lbl in chunk_labels:
                        info = st.session_state.awm_steps[lbl]
                        steps_payload.append(f"=== STEP_ID: {info['step_id']} ===\n{info['raw_text']}")

                    if engineer_level == "Senior Engineer":
                        batch_role_prompt = f'''
                        You are a senior Manufacturing & Quality Process Engineer creating a comprehensive Process FMEA (PFMEA) in English.
                        Below are {len(chunk_labels)} consecutive steps from an Assembly-Work Manager (AWM) E-SOP.

                        For EACH step provided:
                        1. Use the exact `step_id` shown after `STEP_ID:`.
                        2. Create 2 to 3 realistic, deeply specific Potential Failure Modes tailored to that exact step (e.g., exact missing part/chemical, wrong quantity, mis-positioning on jig, improper seating/screwing).
                        3. Provide thorough, step-specific English entries for:
                           - `process_step`: Step code, sequence, operation, part numbers, JIG/Torque info
                           - `requirements`: Assembly specifications and quantities
                           - `failure_mode`: Specific failure mode for this step
                           - `failure_effect`: Detailed impact on the assembly or end customer
                           - `severity`: Integer 1-10
                           - `classification`: 'CC', 'SC', or ''
                           - `failure_cause`: Specific root cause (operator, jig, machine, material)
                           - `occurrence`: Integer 1-10
                           - `prevention_controls`: Current prevention controls (WI, mechanical jig pin, daily check)
                           - `detection_controls`: Current detection controls (visual inspection, self-check)
                           - `detection`: Integer 1-10
                           - `recommended_actions`: Zero/low-cost practical actions ONLY (e.g., Add callout/photo in WI/E-SOP, simple mechanical guide/stopper on jig, OPL briefing)
                        '''
                    else:
                        batch_role_prompt = f'''
                        You are a standard line Manufacturing Engineer creating a practical, routine Process FMEA (PFMEA) in English.
                        Below are {len(chunk_labels)} consecutive steps from an Assembly-Work Manager (AWM) E-SOP.

                        For EACH step provided:
                        1. Use the exact `step_id` shown after `STEP_ID:`.
                        2. Create 1 to 2 concise, standard Potential Failure Modes per step.
                        3. IMPORTANT - REUSE STANDARD ANSWERS FOR REPEATED PROCESSES: If multiple steps perform similar routine operations (such as multiple 'PCB Breaking', 'Fasten Screw', 'Cable Connection', 'Label Sticking', or 'Visual Check' steps), reuse the exact same standardized `failure_mode`, `failure_effect`, `severity`, `classification`, `failure_cause`, `occurrence`, `prevention_controls`, `detection_controls`, `detection`, and `recommended_actions` across those similar steps instead of writing unique variations.
                        4. Keep the wording short, simple, and shop-floor standard:
                           - `process_step`: Step code, sequence, operation, part numbers
                           - `requirements`: Basic assembly requirement
                           - `failure_mode`: Standard failure mode (e.g., Missing screw, PCB crack, Wrong part)
                           - `failure_effect`: Simple impact (e.g., Part loose, Functional failure, NG assembly)
                           - `severity`: Integer 1-10
                           - `classification`: 'CC', 'SC', or ''
                           - `failure_cause`: Common cause (e.g., Operator miss, Improper handling)
                           - `occurrence`: Integer 1-10
                           - `prevention_controls`: Standard prevention (e.g., Follow WI / E-SOP, Operator training)
                           - `detection_controls`: Standard detection (e.g., Operator self-check, Visual inspection)
                           - `detection`: Integer 1-10
                           - `recommended_actions`: Simple zero/low-cost action (e.g., Add visual note in WI, Remind operator during briefing, First-piece check)
                        '''

                    batch_prompt = f'''
                    {batch_role_prompt}

                    {SCORING_AND_BUDGET_RULES}

                    E-SOP STEPS DATA:
                    {chr(10).join(steps_payload)}
                    '''

                    try:
                        resp = call_gemini_with_retry(client, [batch_prompt], BatchPFMEAResponse, max_retries=5)
                        parsed = json.loads(resp.text)
                        items = parsed.get("items", [])

                        seen_step_ids = set()
                        for item in items:
                            sid = item.get("step_id", "").strip()
                            is_first_for_step = sid not in seen_step_ids
                            if sid:
                                seen_step_ids.add(sid)

                            sev = clamp_rating(item.get("severity"), 6)
                            occ = clamp_rating(item.get("occurrence"), 3)
                            det = clamp_rating(item.get("detection"), 5)
                            rpn = sev * occ * det

                            all_batch_rows.append({
                                "Process Step / Function": item["process_step"] if is_first_for_step else "",
                                "Requirements": item["requirements"] if is_first_for_step else "",
                                "Potential Failure Mode": item["failure_mode"],
                                "Potential Effects of Failure": item["failure_effect"],
                                "Severity": sev,
                                "Classification": item.get("classification", ""),
                                "Potential Causes of Failure": item["failure_cause"],
                                "Occurrence": occ,
                                "Current Process Controls (Prevention)": item["prevention_controls"],
                                "Current Process Controls (Detection)": item["detection_controls"],
                                "Detection": det,
                                "RPN": rpn,
                                "Recommended Actions": item.get("recommended_actions", ""),
                                "Responsibility & Target Completion Date": "",
                                "Actions Taken & Completion Date": "",
                                "New Severity": None,
                                "New Occurrence": None,
                                "New Detection": None,
                                "New RPN": None,
                            })

                        if b_idx < num_batches - 1:
                            time.sleep(1.2)

                    except Exception as e:
                        st.error(f"Stopped at Batch {b_idx + 1} ({first_id}–{last_id}) after auto-retries: {e}")
                        stopped_early = True
                        break

                if all_batch_rows:
                    total_elapsed = int(time.time() - start_time)
                    el_m, el_s = divmod(total_elapsed, 60)
                    el_str = f"{el_m}m {el_s}s" if el_m > 0 else f"{el_s}s"

                    batch_df = pd.DataFrame(all_batch_rows, columns=COLUMNS)
                    st.session_state.batch_excel_bytes = build_formatted_excel(batch_df)
                    if stopped_early:
                        progress_bar.progress(int(((b_idx) / num_batches) * 100))
                        status_box.warning(
                            f"⚠️ Partial Excel saved ({len(all_batch_rows)} rows up to {first_id}). Download below, then resume from the next step."
                        )
                        st.session_state.batch_status_msg = (
                            f"Partial Excel Ready ({len(all_batch_rows)} rows saved before server pause; live Excel formulas & merged cells applied)."
                        )
                    else:
                        progress_bar.progress(100)
                        status_box.success(f"🎉 Completed all {len(selected_slice)} steps in {el_str} ({engineer_level} mode)!")
                        st.session_state.batch_status_msg = (
                            f"Excel File Ready! ({len(all_batch_rows)} failure mode rows generated in {el_str} [{engineer_level}]; live formulas & merged cells included)."
                        )

        if st.session_state.batch_excel_bytes is not None:
            dl_col1, dl_col2 = st.columns([2, 1])
            with dl_col1:
                st.success(st.session_state.batch_status_msg)
            with dl_col2:
                file_suffix = "Senior" if engineer_level == "Senior Engineer" else "Standard"
                st.download_button(
                    label="⬇️ Download Batch PFMEA (.xlsx)",
                    data=st.session_state.batch_excel_bytes,
                    file_name=f"PFMEA_Batch_{file_suffix}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True,
                )

        # --- SECTION B: SINGLE STEP PREVIEW & DIAGRAM VISION ---
        st.divider()
        with st.expander("🔍 Single-Step Inspector & Diagram Vision Mode", expanded=False):
            if st.session_state.selected_step_idx >= len(step_labels):
                st.session_state.selected_step_idx = 0

            nav_col1, nav_col2, nav_col3 = st.columns([1, 4, 1])
            with nav_col1:
                if st.button("⬅️ Previous Step", use_container_width=True, disabled=(st.session_state.selected_step_idx == 0)):
                    st.session_state.selected_step_idx -= 1
                    st.rerun()
            with nav_col3:
                if st.button("Next Step ➡️", use_container_width=True, disabled=(st.session_state.selected_step_idx >= len(step_labels) - 1)):
                    st.session_state.selected_step_idx += 1
                    st.rerun()
            with nav_col2:
                chosen_label = st.selectbox(
                    "Select Process Step:",
                    step_labels,
                    index=st.session_state.selected_step_idx,
                    label_visibility="collapsed"
                )
                new_idx = step_labels.index(chosen_label)
                if new_idx != st.session_state.selected_step_idx:
                    st.session_state.selected_step_idx = new_idx
                    st.rerun()

            step_info = st.session_state.awm_steps[chosen_label]
            selected_step_text = step_info["raw_text"]
            selected_step_image = None

            prev_col1, prev_col2 = st.columns([1, 1])
            with prev_col1:
                st.caption("Extracted Step Details:")
                st.text_area("Step Content", value=selected_step_text, height=210, disabled=True, label_visibility="collapsed")
            with prev_col2:
                if step_info["img_zip_paths"] and st.session_state.zip_bytes:
                    st.caption("Step Diagram Preview:")
                    with zipfile.ZipFile(io.BytesIO(st.session_state.zip_bytes), "r") as zf:
                        img_data = zf.read(step_info["img_zip_paths"][0])
                        selected_step_image = Image.open(io.BytesIO(img_data))
                        st.image(selected_step_image, use_container_width=True)
                else:
                    st.info("No CAD diagram image attached to this step.")

            fast_text_only = st.checkbox("⚡ Fast Text-Only Mode (skip sending diagram image)", value=False)

            if st.button("⚡ Generate PFMEA for Selected Step", key="gen_single_zip"):
                if not api_key:
                    st.error("Please configure your Google Gemini API Key first.")
                else:
                    with st.spinner(f"Analyzing {chosen_label} ({engineer_level} mode)..."):
                        try:
                            img_to_send = None if fast_text_only else selected_step_image
                            generated_df = generate_pfmea_single(api_key, selected_step_text, img_to_send, engineer_level)
                            st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Gemini API Error: {e}")

# ==========================================
# TAB 2: SCREENSHOT UPLOAD MODE
# ==========================================
with tab_image:
    st.info("Tip: Press **Win + Shift + S** on your AWM screen, upload the screenshot below, and click Generate.")
    uploaded_img = st.file_uploader("Upload AWM Step Screenshot (.png, .jpg)", type=["png", "jpg", "jpeg"])
    extra_notes = st.text_input("Optional extra context (e.g., Step number or special requirement)")

    if uploaded_img:
        img_preview = Image.open(uploaded_img)
        st.image(img_preview, caption="Uploaded AWM Screen", width=650)

        if st.button("⚡ Generate PFMEA from Screenshot", type="primary"):
            if not api_key:
                st.error("Please configure your Google Gemini API Key first.")
            else:
                with st.spinner(f"Reading AWM screen and drafting PFMEA rows ({engineer_level} mode)..."):
                    try:
                        generated_df = generate_pfmea_single(api_key, extra_notes, img_preview, engineer_level)
                        st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                        st.rerun()
                    except Exception as e:
                        st.error(f"Gemini API Error: {e}")

# ==========================================
# SINGLE-STEP WORKSPACE TABLE (ONLY IF USED)
# ==========================================
if not st.session_state.pfmea_df.empty:
    st.divider()
    st.subheader("📋 Single-Step PFMEA Workspace")

    column_config = {
        "Severity": st.column_config.NumberColumn("Severity", min_value=1, max_value=10, step=1),
        "Classification": st.column_config.TextColumn("Classification (Auto)", disabled=True),
        "Occurrence": st.column_config.NumberColumn("Occurrence", min_value=1, max_value=10, step=1),
        "Detection": st.column_config.NumberColumn("Detection", min_value=1, max_value=10, step=1),
        "RPN": st.column_config.NumberColumn("RPN (Auto)", disabled=True),
        "New Severity": st.column_config.NumberColumn("New Severity", min_value=1, max_value=10, step=1),
        "New Occurrence": st.column_config.NumberColumn("New Occurrence", min_value=1, max_value=10, step=1),
        "New Detection": st.column_config.NumberColumn("New Detection", min_value=1, max_value=10, step=1),
        "New RPN": st.column_config.NumberColumn("New RPN (Auto)", disabled=True),
    }

    edited_df = st.data_editor(
        st.session_state.pfmea_df,
        column_config=column_config,
        num_rows="dynamic",
        use_container_width=True,
        height=350,
    )

    def calc_classification(sev):
        if pd.notna(sev):
            s = int(sev)
            if s >= 9:
                return "CC"
            elif s >= 7:
                return "SC"
        return ""

    def calc_rpn(row, s_c, o_c, d_c):
        if pd.notna(row[s_c]) and pd.notna(row[o_c]) and pd.notna(row[d_c]):
            return int(row[s_c] * row[o_c] * row[d_c])
        return None

    edited_df["Classification"] = edited_df["Severity"].apply(calc_classification)
    edited_df["RPN"] = edited_df.apply(lambda r: calc_rpn(r, "Severity", "Occurrence", "Detection"), axis=1)
    edited_df["New RPN"] = edited_df.apply(lambda r: calc_rpn(r, "New Severity", "New Occurrence", "New Detection"), axis=1)
    st.session_state.pfmea_df = edited_df

    # Build TSV with live Excel formulas for Copy-Paste (Ctrl+V)
    export_lines = []
    for idx, row in edited_df.iterrows():
        vals = []
        for col_name in COLUMNS:
            if col_name == "RPN":
                vals.append("=RC[-7]*RC[-4]*RC[-1]")
            elif col_name == "New RPN":
                vals.append('=IF(COUNT(RC[-3]:RC[-1])=3,RC[-3]*RC[-2]*RC[-1],"")')
            elif col_name == "Classification":
                vals.append('=IF(ISNUMBER(RC[-1]),IF(RC[-1]>=9,"CC",IF(RC[-1]>=7,"SC","")),"")')
            else:
                v = row[col_name]
                vals.append("" if pd.isna(v) else str(v).replace("\t", " ").replace("\n", " "))
        export_lines.append("\t".join(vals))

    tsv_string = json.dumps("\n".join(export_lines))

    col_copy, col_dl = st.columns([1, 1])
    with col_copy:
        components.html(
            f'''
            <button onclick='navigator.clipboard.writeText({tsv_string}).then(() => {{
                this.innerText = "✅ Copied with Formulas! Press Ctrl+V in Excel";
                setTimeout(() => this.innerText = "📋 Copy Rows for Excel (Ctrl+V)", 3000);
            }})' style="
                background-color: #1f77b4;
                color: white;
                border: none;
                padding: 10px 18px;
                border-radius: 6px;
                font-size: 15px;
                font-weight: 600;
                cursor: pointer;
                width: 100%;
            ">📋 Copy Rows for Excel (Ctrl+V)</button>
            ''',
            height=50,
        )

    with col_dl:
        single_excel_bytes = build_formatted_excel(edited_df)
        st.download_button(
            label="⬇️ Download Single-Step PFMEA (.xlsx)",
            data=single_excel_bytes,
            file_name="PFMEA_SingleStep_Merged.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
