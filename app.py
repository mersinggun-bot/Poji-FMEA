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
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from google import genai
from google.genai import types

st.set_page_config(page_title="AWM E-SOP to PFMEA Generator", layout="wide")

# --- Model Configuration (Updated per Gemini API message) ---
PRIMARY_MODEL = "gemini-3.5-flash-lite"

# --- Pydantic Schemas for Strict Excel Column Output ---
class PFMEARow(BaseModel):
    process_step: str = Field(description="Process Step / Function including step code, operation, JIG No, and Parts No")
    requirements: str = Field(description="Critical product/process requirements and diagram callouts")
    failure_mode: str = Field(description="Potential Failure Mode (what could go wrong at this step)")
    failure_effect: str = Field(description="Potential Effects of Failure on the assembly or end customer")
    failure_cause: str = Field(description="Potential Causes of Failure (operator error, machine/jig issue, material)")
    prevention_controls: str = Field(description="Current Process Controls (Prevention) such as Pokayoke, WI, or jig design")
    detection_controls: str = Field(description="Current Process Controls (Detection) such as visual check, sensor, or inspection")

class PFMEAResponse(BaseModel):
    rows: list[PFMEARow]

class BatchStepPFMEA(BaseModel):
    step_code: str = Field(description="The exact step code from the input (e.g., S0001)")
    process_step: str = Field(description="Process Step / Function including step code, operation, JIG No, and Parts No")
    requirements: str = Field(description="Critical product/process requirements")
    failure_modes: list[PFMEARow] = Field(description="2 to 3 specific failure modes for this exact step")

class BatchPFMEAResponse(BaseModel):
    steps: list[BatchStepPFMEA]

# --- Session State Initialization ---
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
]

if "pfmea_df" not in st.session_state:
    st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)

if "awm_steps" not in st.session_state:
    st.session_state.awm_steps = []

if "step_index" not in st.session_state:
    st.session_state.step_index = 0

if "batch_excel_bytes" not in st.session_state:
    st.session_state.batch_excel_bytes = None

if "batch_summary" not in st.session_state:
    st.session_state.batch_summary = None

# --- Helper: Get API Key Safely ---
def get_api_key(sidebar_key: str) -> str:
    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip()
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()

# --- Helper: Parse AWM XML inside Uploaded ZIP ---
def parse_awm_zip(uploaded_zip) -> list[dict]:
    steps_list = []
    with zipfile.ZipFile(uploaded_zip, "r") as zf:
        all_names = zf.namelist()
        data_candidates = [
            n for n in all_names
            if os.path.basename(n).lower().startswith("awm_data")
            and not n.endswith("/")
        ]
        if not data_candidates:
            return steps_list

        xml_bytes = zf.read(data_candidates[0])
        xml_text = xml_bytes.decode("utf-8", errors="ignore")
        root = ET.fromstring(xml_text)

        image_lookup = {}
        for n in all_names:
            if not n.endswith("/") and n.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif")):
                image_lookup[os.path.basename(n).lower()] = n

        current_section = ""
        for step_el in root.findall(".//step"):
            seq_no = step_el.attrib.get("no", "")
            stepinfo = step_el.find("stepinfo")
            dspno = ""
            name = ""
            items = []

            if stepinfo is not None:
                dsp_el = stepinfo.find("dspno")
                name_el = stepinfo.find("name")
                dspno = (dsp_el.text or "").strip() if dsp_el is not None else ""
                name = (name_el.text or "").strip() if name_el is not None else ""
                for it in stepinfo.findall("item"):
                    if it.text and it.text.strip():
                        items.append(it.text.strip())

            # Detect section headers like ***** PCB BREAKING *****
            if not dspno and name.startswith("***"):
                current_section = name.strip("* ").strip()
                continue

            if not dspno and not name:
                continue

            parts = []
            for up in step_el.findall(".//usepart"):
                elems = [
                    (el.text or "").strip()
                    for el in up.findall("element")
                    if el.text and el.text.strip()
                ]
                if elems:
                    parts.append(" | ".join(elems))

            details = []
            detail_el = step_el.find("detail")
            if detail_el is not None:
                for sub in detail_el.iter():
                    if sub.text and sub.text.strip():
                        details.append(sub.text.strip())

            img_bytes = None
            img_name = ""
            for pn in step_el.findall(".//playname"):
                if pn.text and pn.text.strip():
                    candidate = os.path.basename(pn.text.strip()).lower()
                    if candidate in image_lookup:
                        img_name = candidate
                        img_bytes = zf.read(image_lookup[candidate])
                        break

            code_str = dspno if dspno else f"Seq {seq_no}"
            sec_prefix = f"[{current_section}] " if current_section else ""
            label = f"{code_str} — {sec_prefix}{name}"

            summary_lines = []
            if current_section:
                summary_lines.append(f"Section: {current_section}")
            summary_lines.append(f"Step Code: {code_str} (Seq {seq_no})")
            summary_lines.append(f"Operation: {name}")
            if parts:
                summary_lines.append("Parts Used:\n- " + "\n- ".join(parts))
            if items:
                summary_lines.append("Specs / JIG / Torque:\n- " + "\n- ".join(items))
            if details:
                summary_lines.append("Work Details:\n- " + "\n- ".join(details))

            steps_list.append({
                "label": label,
                "code": code_str,
                "seq": seq_no,
                "section": current_section,
                "name": name,
                "has_parts": len(parts) > 0,
                "raw_text": "\n".join(summary_lines),
                "img_bytes": img_bytes,
                "img_name": img_name,
            })

    return steps_list

# --- Helper: Resize Image for Fast Upload ---
def prepare_image_for_api(img_obj, max_dim=1024):
    if img_obj is None:
        return None
    w, h = img_obj.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img_obj = img_obj.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return img_obj

# --- Helper: Call Gemini API (Single Step) ---
def generate_single_step_pfmea(api_key: str, step_text: str, image_obj=None) -> pd.DataFrame:
    client = genai.Client(api_key=api_key)

    prompt = """
    You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.
    Analyze the provided Assembly-Work Manager (AWM) E-SOP step information and/or diagram.

    Extract:
    1. Process Step / Function: Include the Step code, operation name, Part Numbers/Names, JIG No, and Torque specs if shown.
    2. Requirements: Exact assembly specs, quantities, and any callout instructions (e.g., yellow callout boxes on CAD diagrams).
    3. Generate 2 to 3 realistic, specific Potential Failure Modes for this exact step.
    4. Provide concise Potential Effects of Failure, Potential Causes of Failure, Prevention Controls, and Detection Controls in clear English.
    """

    contents = [prompt]
    if step_text:
        contents.append(f"E-SOP Step Data:\n{step_text}")
    if image_obj is not None:
        contents.append(prepare_image_for_api(image_obj))

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=PRIMARY_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PFMEAResponse,
                    temperature=0.2,
                ),
            )
            data = json.loads(response.text)
            new_rows = []
            for item in data.get("rows", []):
                new_rows.append({
                    "Process Step / Function": item["process_step"],
                    "Requirements": item["requirements"],
                    "Potential Failure Mode": item["failure_mode"],
                    "Potential Effects of Failure": item["failure_effect"],
                    "Severity": None,
                    "Classification": "",
                    "Potential Causes of Failure": item["failure_cause"],
                    "Occurrence": None,
                    "Current Process Controls (Prevention)": item["prevention_controls"],
                    "Current Process Controls (Detection)": item["detection_controls"],
                    "Detection": None,
                    "RPN": None,
                })
            return pd.DataFrame(new_rows)
        except Exception as e:
            err_str = str(e)
            if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and attempt < 2:
                time.sleep(8)
                continue
            raise RuntimeError(f"Gemini API Error: {err_str}")

# --- Helper: Call Gemini API (Batch of Steps) ---
def generate_batch_steps_pfmea(api_key: str, batch_steps: list[dict]) -> list[dict]:
    client = genai.Client(api_key=api_key)

    combined_steps_text = "\n\n---\n\n".join(
        [f"STEP {idx+1} ({s['code']}):\n{s['raw_text']}" for idx, s in enumerate(batch_steps)]
    )

    prompt = f"""
    You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.
    Analyze the following {len(batch_steps)} Assembly-Work Manager (AWM) E-SOP steps.

    For EACH step provided:
    1. Keep the exact `step_code` (e.g., S0001).
    2. `process_step`: Format cleanly as "{batch_steps[0]['code']} (Seq ...): Operation | Part No: ...".
    3. `requirements`: Exact assembly specs, quantities, JIG, or torque requirements.
    4. Generate 2 to 3 specific, practical `failure_modes` for that step, each with clear failure_effect, failure_cause, prevention_controls, and detection_controls in concise engineering English.

    E-SOP Steps Input:
    {combined_steps_text}
    """

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=PRIMARY_MODEL,
                contents=[prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=BatchPFMEAResponse,
                    temperature=0.2,
                ),
            )
            data = json.loads(response.text)
            rows_out = []
            for step_obj in data.get("steps", []):
                p_step = step_obj.get("process_step", "")
                req = step_obj.get("requirements", "")
                fms = step_obj.get("failure_modes", [])
                for idx, fm in enumerate(fms):
                    rows_out.append({
                        "Process Step / Function": p_step if idx == 0 else "",
                        "Requirements": req if idx == 0 else "",
                        "Potential Failure Mode": fm.get("failure_mode", ""),
                        "Potential Effects of Failure": fm.get("failure_effect", ""),
                        "Severity": None,
                        "Classification": "",
                        "Potential Causes of Failure": fm.get("failure_cause", ""),
                        "Occurrence": None,
                        "Current Process Controls (Prevention)": fm.get("prevention_controls", ""),
                        "Current Process Controls (Detection)": fm.get("detection_controls", ""),
                        "Detection": None,
                        "RPN": None,
                        "_group_id": f"{step_obj.get('step_code', '')}_{p_step}",
                    })
            return rows_out
        except Exception as e:
            err_str = str(e)
            if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and attempt < 2:
                time.sleep(10)
                continue
            raise RuntimeError(f"Gemini API Error: {err_str}")

# --- Helper: Build Clean Excel with Merged Step Cells ---
def build_formatted_excel(df: pd.DataFrame) -> bytes:
    clean_df = df.copy()
    group_ids = clean_df["_group_id"].tolist() if "_group_id" in clean_df.columns else [None] * len(clean_df)
    if "_group_id" in clean_df.columns:
        clean_df = clean_df.drop(columns=["_group_id"])

    clean_df = clean_df.fillna("")
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        clean_df.to_excel(writer, index=False, sheet_name="PFMEA")
        ws = writer.sheets["PFMEA"]

        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=10)
        body_font = Font(size=10)
        thin_side = Side(style="thin", color="BFBFBF")
        cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

        # Style Header Row
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border
        ws.row_dimensions[1].height = 28

        # Style Body Rows
        for row_idx in range(2, len(clean_df) + 2):
            for col_idx in range(1, len(clean_df.columns) + 1):
                c = ws.cell(row=row_idx, column=col_idx)
                c.font = body_font
                c.border = cell_border
                c.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)

        # Merge Columns A (1) and B (2) vertically for grouped failure modes of the same step
        if any(group_ids):
            start_row = 2
            while start_row <= len(group_ids) + 1:
                curr_gid = group_ids[start_row - 2]
                end_row = start_row
                while (
                    end_row + 1 <= len(group_ids) + 1
                    and curr_gid is not None
                    and group_ids[end_row - 1] == curr_gid
                ):
                    end_row += 1

                if end_row > start_row:
                    ws.merge_cells(start_row=start_row, start_column=1, end_row=end_row, end_column=1)
                    ws.merge_cells(start_row=start_row, start_column=2, end_row=end_row, end_column=2)
                start_row = end_row + 1

        # Set readable column widths
        col_widths = {
            "A": 36,
            "B": 32,
            "C": 28,
            "D": 28,
            "E": 10,
            "F": 14,
            "G": 30,
            "H": 12,
            "I": 32,
            "J": 32,
            "K": 11,
            "L": 10,
        }
        for col_letter, width in col_widths.items():
            ws.column_dimensions[col_letter].width = width

        ws.freeze_panes = "A2"

    return output.getvalue()

# --- Sidebar Settings ---
with st.sidebar:
    st.header("⚙️ Settings")
    sidebar_api_key = st.text_input(
        "Google Gemini API Key (optional if set in Secrets)",
        type="password",
    )
    st.caption(f"Active AI Model: `{PRIMARY_MODEL}`")

    if st.button("🗑️ Reset Single-Step Table"):
        st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)
        st.rerun()

# --- Main Interface ---
st.title("🏭 AWM E-SOP → PFMEA Generator (English)")

tab_zip, tab_img = st.tabs(["📦 Option 1: Upload E-SOP ZIP Package", "🖼️ Option 2: Upload AWM Screenshot"])

# ==========================================
# TAB 1: E-SOP ZIP Package (Batch + Single)
# ==========================================
with tab_zip:
    uploaded_zip = st.file_uploader("Upload your zipped E-SOP folder (e.g., ep163 esop.zip)", type=["zip"])
    if uploaded_zip is not None:
        if st.button("📂 Load All Steps from ZIP", type="primary"):
            with st.spinner("Parsing awm_data XML & diagrams..."):
                steps = parse_awm_zip(uploaded_zip)
                if steps:
                    st.session_state.awm_steps = steps
                    st.session_state.step_index = 0
                    st.success(f"Loaded {len(steps)} assembly steps!")
                else:
                    st.error("Could not find awm_data XML inside the uploaded ZIP.")

    if st.session_state.awm_steps:
        steps = st.session_state.awm_steps
        st.divider()

        gen_mode = st.radio(
            "Choose Generation Mode:",
            [
                "🚀 Batch Generate (All Steps or Custom Range → Direct Excel Download)",
                "🎯 Single Step Mode (Inspect Diagram & Edit Live)",
            ],
            horizontal=True,
        )

        # --- MODE A: BATCH GENERATE ---
        if gen_mode.startswith("🚀"):
            st.subheader("🚀 Batch Generate PFMEA to Excel")

            col_r1, col_r2, col_r3 = st.columns([1, 1, 2])
            with col_r1:
                start_idx = st.number_input("Start Step # (1-based)", min_value=1, max_value=len(steps), value=1)
            with col_r2:
                end_idx = st.number_input("End Step # (1-based)", min_value=1, max_value=len(steps), value=len(steps))
            with col_r3:
                skip_no_parts = st.checkbox(
                    "Skip transition/check steps without parts (faster & cleaner)",
                    value=False,
                )

            selected_slice = steps[int(start_idx) - 1 : int(end_idx)]
            if skip_no_parts:
                selected_slice = [s for s in selected_slice if s["has_parts"]]

            batch_size = 15
            total_batches = max(1, (len(selected_slice) + batch_size - 1) // batch_size)
            est_seconds = total_batches * 4
            st.info(
                f"Ready to process **{len(selected_slice)} steps** in **{total_batches} batch(es)** "
                f"(Estimated time: **~{est_seconds // 60}m {est_seconds % 60}s**). "
                f"Each step's cells will be merged vertically in Excel."
            )

            if st.button("⚡ Start Batch Generation", type="primary"):
                api_key = get_api_key(sidebar_api_key)
                if not api_key:
                    st.error("Missing GEMINI_API_KEY. Please add it in Streamlit Secrets or the left sidebar.")
                elif not selected_slice:
                    st.warning("No steps selected in this range.")
                else:
                    progress_bar = st.progress(0)
                    status_box = st.empty()
                    all_batch_rows = []
                    start_time = time.time()
                    had_error = False

                    for b_idx in range(total_batches):
                        chunk = selected_slice[b_idx * batch_size : (b_idx + 1) * batch_size]
                        first_code = chunk[0]["code"]
                        last_code = chunk[-1]["code"]

                        elapsed = time.time() - start_time
                        if b_idx > 0:
                            avg_per_batch = elapsed / b_idx
                            rem_sec = int(avg_per_batch * (total_batches - b_idx))
                            eta_str = f"Est. remaining: ~{rem_sec // 60}m {rem_sec % 60}s"
                        else:
                            eta_str = f"Est. total: ~{est_seconds // 60}m {est_seconds % 60}s"

                        pct = int((b_idx / total_batches) * 100)
                        progress_bar.progress(pct)
                        status_box.info(
                            f"⏳ Processing Batch {b_idx + 1}/{total_batches} ({first_code} to {last_code}) — {pct}% | {eta_str}"
                        )

                        try:
                            chunk_rows = generate_batch_steps_pfmea(api_key, chunk)
                            all_batch_rows.extend(chunk_rows)
                        except Exception as e:
                            status_box.error(f"Stopped at Batch {b_idx + 1} ({first_code}–{last_code}): {e}")
                            had_error = True
                            break

                    if all_batch_rows:
                        progress_bar.progress(100)
                        total_elapsed = int(time.time() - start_time)
                        batch_df = pd.DataFrame(all_batch_rows)
                        excel_bytes = build_formatted_excel(batch_df)
                        st.session_state.batch_excel_bytes = excel_bytes
                        st.session_state.batch_summary = {
                            "steps_count": len(selected_slice),
                            "rows_count": len(batch_df),
                            "elapsed": f"{total_elapsed // 60}m {total_elapsed % 60}s",
                            "partial": had_error,
                        }
                        if not had_error:
                            status_box.success(
                                f"✅ Completed in {total_elapsed // 60}m {total_elapsed % 60}s! Generated {len(batch_df)} PFMEA rows."
                            )

            # Direct Download Card (No heavy web table rendered)
            if st.session_state.batch_excel_bytes and st.session_state.batch_summary:
                summ = st.session_state.batch_summary
                st.divider()
                dl_col1, dl_col2 = st.columns([3, 2])
                with dl_col1:
                    st.success(
                        f"**Excel File Ready!** ({summ['rows_count']} failure mode rows generated in {summ['elapsed']}; "
                        f"Process Step & Requirements cells merged per step)."
                    )
                with dl_col2:
                    st.download_button(
                        label="⬇️ Download Batch PFMEA (.xlsx)",
                        data=st.session_state.batch_excel_bytes,
                        file_name="PFMEA_Batch_Merged.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary",
                        use_container_width=True,
                    )

        # --- MODE B: SINGLE STEP MODE ---
        else:
            nav1, nav2, nav3 = st.columns([1, 4, 1])
            with nav1:
                if st.button("⬅️ Previous", use_container_width=True):
                    st.session_state.step_index = max(0, st.session_state.step_index - 1)
                    st.rerun()
            with nav3:
                if st.button("Next ➡️", use_container_width=True):
                    st.session_state.step_index = min(len(steps) - 1, st.session_state.step_index + 1)
                    st.rerun()
            with nav2:
                labels = [s["label"] for s in steps]
                chosen_idx = st.selectbox(
                    "Select Step:",
                    range(len(labels)),
                    index=st.session_state.step_index,
                    format_func=lambda i: labels[i],
                    label_visibility="collapsed",
                )
                st.session_state.step_index = chosen_idx

            curr_step = steps[st.session_state.step_index]
            c_txt, c_img = st.columns([1, 1])
            step_pil_img = None
            with c_txt:
                st.text_area("Step Info", value=curr_step["raw_text"], height=210, disabled=True)
            with c_img:
                if curr_step["img_bytes"]:
                    step_pil_img = Image.open(io.BytesIO(curr_step["img_bytes"]))
                    st.image(step_pil_img, caption=curr_step["img_name"], use_container_width=True)
                else:
                    st.info("No diagram image linked to this step.")

            fast_text_only = st.checkbox("⚡ Fast Text-Only Mode (skip sending diagram image)", value=False)

            if st.button("⚡ Generate PFMEA for This Step", type="primary"):
                api_key = get_api_key(sidebar_api_key)
                if not api_key:
                    st.error("Missing GEMINI_API_KEY. Please add it in Streamlit Secrets or the left sidebar.")
                else:
                    with st.spinner(f"Generating PFMEA for {curr_step['code']}..."):
                        try:
                            img_to_send = None if fast_text_only else step_pil_img
                            new_df = generate_single_step_pfmea(api_key, curr_step["raw_text"], img_to_send)
                            new_df["_group_id"] = f"{curr_step['code']}_{time.time()}"
                            st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, new_df], ignore_index=True)
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))

# ==========================================
# TAB 2: Screenshot Upload Mode
# ==========================================
with tab_img:
    uploaded_img = st.file_uploader("Upload AWM Step Screenshot (.png, .jpg)", type=["png", "jpg", "jpeg"])
    extra_notes = st.text_input("Optional extra context (e.g., Step code or special requirement)")
    if uploaded_img:
        img_preview = Image.open(uploaded_img)
        st.image(img_preview, width=600)
        if st.button("⚡ Generate PFMEA from Screenshot", type="primary"):
            api_key = get_api_key(sidebar_api_key)
            if not api_key:
                st.error("Missing GEMINI_API_KEY.")
            else:
                with st.spinner("Analyzing screenshot..."):
                    try:
                        new_df = generate_single_step_pfmea(api_key, extra_notes, img_preview)
                        new_df["_group_id"] = f"IMG_{time.time()}"
                        st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, new_df], ignore_index=True)
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

# --- Single-Step Interactive Table (Only shown if Single Step rows exist) ---
if not st.session_state.pfmea_df.empty:
    st.divider()
    st.subheader("📋 Single-Step PFMEA Worksheet")
    display_cols = [c for c in COLUMNS if c in st.session_state.pfmea_df.columns]
    edited_df = st.data_editor(
        st.session_state.pfmea_df[display_cols],
        num_rows="dynamic",
        use_container_width=True,
        height=350,
    )

    def calc_rpn(row):
        if pd.notna(row["Severity"]) and pd.notna(row["Occurrence"]) and pd.notna(row["Detection"]):
            return int(row["Severity"] * row["Occurrence"] * row["Detection"])
        return None

    edited_df["RPN"] = edited_df.apply(calc_rpn, axis=1)
    if "_group_id" in st.session_state.pfmea_df.columns and len(edited_df) == len(st.session_state.pfmea_df):
        edited_df["_group_id"] = st.session_state.pfmea_df["_group_id"]
    st.session_state.pfmea_df = edited_df

    single_excel = build_formatted_excel(edited_df)
    st.download_button(
        label="⬇️ Download Single-Step PFMEA (.xlsx)",
        data=single_excel,
        file_name="PFMEA_SingleSteps_Merged.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
