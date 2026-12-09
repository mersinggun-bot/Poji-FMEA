import os
import re
import io
import time
import json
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

PRIMARY_MODEL = "gemini-3.5-flash-lite"

# --- Pydantic Schemas for Strict Excel Column Output ---
class PFMEARow(BaseModel):
    process_step: str = Field(description="Process Step / Function including step number, operation, JIG No, and Parts No")
    requirements: str = Field(description="Critical product/process requirements and specs")
    failure_mode: str = Field(description="Potential Failure Mode (what could go wrong at this step)")
    failure_effect: str = Field(description="Potential Effects of Failure on the assembly or end customer")
    failure_cause: str = Field(description="Potential Causes of Failure (operator error, machine/jig issue, material)")
    prevention_controls: str = Field(description="Current Process Controls (Prevention) such as Pokayoke, WI, or jig design")
    detection_controls: str = Field(description="Current Process Controls (Detection) such as visual check, sensor, or inspection")

class PFMEAResponse(BaseModel):
    rows: list[PFMEARow]

class BatchStepPFMEA(BaseModel):
    step_id: str = Field(description="Exact step_id provided in the prompt (e.g. S0001)")
    process_step: str = Field(description="Full Process Step / Function text for this step")
    requirements: str = Field(description="Critical requirements for this step")
    failure_modes: list[PFMEARow] = Field(description="1 to 3 potential failure modes for this specific step")

class BatchPFMEAResponse(BaseModel):
    steps: list[BatchStepPFMEA]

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

# --- Session State Initialization ---
if "pfmea_df" not in st.session_state:
    st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)

if "awm_steps" not in st.session_state:
    st.session_state.awm_steps = {}

if "batch_excel_bytes" not in st.session_state:
    st.session_state.batch_excel_bytes = None

if "batch_summary" not in st.session_state:
    st.session_state.batch_summary = ""

if "partial_batch_rows" not in st.session_state:
    st.session_state.partial_batch_rows = []

if "partial_batch_meta" not in st.session_state:
    st.session_state.partial_batch_meta = ""

# --- Helper: Parse AWM XML inside ZIP ---
def parse_awm_zip(zip_bytes: bytes):
    steps_found = {}
    image_map = {}

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        xml_content = None
        for name in zf.namelist():
            low = name.lower()
            if low.endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp")):
                image_map[os.path.basename(name).lower()] = name
            if "awm_data" in low and not low.endswith("/"):
                xml_content = zf.read(name).decode("utf-8", errors="ignore")

        if not xml_content:
            for name in zf.namelist():
                if name.lower().endswith(".xml") and "partslist" not in name.lower():
                    xml_content = zf.read(name).decode("utf-8", errors="ignore")
                    break

        if not xml_content:
            return steps_found

        root = ET.fromstring(xml_content)
        current_section = ""
        seq_counter = 0

        for step_elem in root.findall(".//step"):
            step_no = step_elem.get("no", "")
            stepinfo = step_elem.find("stepinfo")
            if stepinfo is None:
                continue

            dspno = (stepinfo.findtext("dspno") or "").strip()
            name = (stepinfo.findtext("name") or "").strip()
            steptime = (stepinfo.findtext("steptime") or "").strip()

            if name.startswith("*****") or (not dspno and "***" in name):
                current_section = name.replace("*", "").strip()
                continue

            if not name and not dspno:
                continue

            seq_counter += 1
            extra_items = [
                (it.text or "").strip()
                for it in stepinfo.findall("item")
                if it.text and it.text.strip()
            ]

            parts_list = []
            for up in step_elem.findall(".//usepart"):
                els = [
                    (el.text or "").strip()
                    for el in up.findall("element")
                    if el.text and el.text.strip()
                ]
                if els:
                    if len(els) >= 3:
                        parts_list.append(f"{els[0]} ({els[1]}, Qty: {els[2]})")
                    else:
                        parts_list.append(" | ".join(els))

            details = [
                (d.text or "").strip()
                for d in step_elem.findall(".//detail")
                if d.text and d.text.strip()
            ]

            img_bytes = None
            img_filename = ""
            for pn in step_elem.findall(".//playname"):
                fname = (pn.text or "").strip()
                if fname and fname.lower() in image_map:
                    img_filename = fname
                    img_bytes = zf.read(image_map[fname.lower()])
                    break

            lines = []
            if current_section:
                lines.append(f"Process Section: {current_section}")
            step_code = dspno if dspno else f"Seq-{step_no}"
            lines.append(f"Step: {step_code} (Internal Seq: {step_no})")
            lines.append(f"Operation / Work: {name}")
            if steptime:
                lines.append(f"Standard Time: {steptime}")
            if extra_items:
                lines.append("JIG / Tool / Specs: " + " | ".join(extra_items))
            if parts_list:
                lines.append("Parts Used:
  - " + "
  - ".join(parts_list))
            if details:
                lines.append("Work Details:
  - " + "
  - ".join(details))

            step_text = "
".join(lines)
            sec_tag = f"[{current_section}] " if current_section else ""
            label = f"{seq_counter:03d} | {step_code} — {sec_tag}{name}"

            unique_key = label
            dup_idx = 2
            while unique_key in steps_found:
                unique_key = f"{label} ({dup_idx})"
                dup_idx += 1

            steps_found[unique_key] = {
                "seq": seq_counter,
                "step_code": step_code,
                "section": current_section,
                "name": name,
                "has_parts": len(parts_list) > 0,
                "raw_text": step_text,
                "image_bytes": img_bytes,
                "image_name": img_filename,
            }

    return steps_found

# --- Helper: Resize Image for Fast Upload ---
def prepare_fast_image(img_obj: Image.Image, max_dim: int = 1024) -> Image.Image:
    if img_obj.mode in ("RGBA", "P"):
        img_obj = img_obj.convert("RGB")
    w, h = img_obj.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img_obj = img_obj.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return img_obj

# --- Helper: Resilient Gemini Caller with 503/429 Auto-Retry ---
def call_gemini_with_retry(client, contents, schema, max_retries: int = 5):
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=PRIMARY_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.2,
                ),
            )
        except Exception as e:
            err_str = str(e)
            is_transient = (
                "503" in err_str
                or "UNAVAILABLE" in err_str
                or "429" in err_str
                or "RESOURCE_EXHAUSTED" in err_str
                or "high demand" in err_str.lower()
                or "overloaded" in err_str.lower()
            )
            if is_transient and attempt < max_retries - 1:
                wait_sec = 4 * (2 ** attempt)  # 4s, 8s, 16s, 32s
                time.sleep(wait_sec)
                continue
            raise e

# --- Helper: Single Step Gemini Call ---
def generate_single_step_gemini(api_key: str, step_text: str, image_obj=None):
    client = genai.Client(api_key=api_key.strip())
    prompt = (
        "You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.
"
        "Analyze the provided Assembly-Work Manager (AWM) E-SOP step information and/or diagram.
"
        "1. Process Step / Function: Include Step code, Operation, Part Numbers/Names, and JIG/Torque specs if shown.
"
        "2. Requirements: Exact assembly specs, quantities, and diagram callouts.
"
        "3. Generate 2 to 4 realistic Potential Failure Modes for this exact step.
"
        "4. Provide concise Potential Effects, Potential Causes, Prevention Controls, and Detection Controls in English."
    )
    contents = [prompt]
    if step_text:
        contents.append(f"E-SOP Step Data:
{step_text}")
    if image_obj is not None:
        contents.append(prepare_fast_image(image_obj))

    response = call_gemini_with_retry(client, contents, PFMEAResponse)
    data = json.loads(response.text)
    rows = []
    for idx, item in enumerate(data.get("rows", [])):
        rows.append({
            "Process Step / Function": item["process_step"] if idx == 0 else "",
            "Requirements": item["requirements"] if idx == 0 else "",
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
    return pd.DataFrame(rows)

# --- Helper: Batch Steps Gemini Call ---
def generate_batch_gemini(api_key: str, batch_items: list):
    client = genai.Client(api_key=api_key.strip())
    steps_payload = []
    for item in batch_items:
        steps_payload.append(f"--- step_id: {item['step_code']} ---
{item['raw_text']}")

    prompt = (
        "You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.
"
        "Below is a batch of assembly steps from an AWM E-SOP. For EACH step_id provided:
"
        "1. Write 'process_step' (e.g., 'S0001: Router Cut MAIN Ass'y | Part: DWX5372- DP -/PJ (Qty: 1)').
"
        "2. Write 'requirements' (key assembly specs or quantities).
"
        "3. Generate 1 to 3 concise, practical 'failure_modes' specific to that step, including failure_effect, failure_cause, prevention_controls, and detection_controls in English.
"
        "Return results in the exact order of the steps provided.

"
        + "

".join(steps_payload)
    )

    response = call_gemini_with_retry(client, [prompt], BatchPFMEAResponse)
    data = json.loads(response.text)

    flat_rows = []
    for step_obj in data.get("steps", []):
        p_step = step_obj.get("process_step", "")
        reqs = step_obj.get("requirements", "")
        f_modes = step_obj.get("failure_modes", [])
        for idx, fm in enumerate(f_modes):
            flat_rows.append({
                "Process Step / Function": p_step if idx == 0 else "",
                "Requirements": reqs if idx == 0 else "",
                "Potential Failure Mode": fm.get("failure_mode", ""),
                "Potential Effects of Failure": fm.get("failure_effect", ""),
                "Severity": "",
                "Classification": "",
                "Potential Causes of Failure": fm.get("failure_cause", ""),
                "Occurrence": "",
                "Current Process Controls (Prevention)": fm.get("prevention_controls", ""),
                "Current Process Controls (Detection)": fm.get("detection_controls", ""),
                "Detection": "",
                "RPN": "",
            })
    return flat_rows

# --- Helper: Build Formatted Excel Bytes with Vertically Merged Step Cells ---
def build_excel_bytes(df: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="PFMEA")
        ws = writer.sheets["PFMEA"]

        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=10)
        thin_side = Side(border_style="thin", color="BFBFBF")
        cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border
        ws.row_dimensions[1].height = 28

        max_row = ws.max_row
        for r in range(2, max_row + 1):
            for c in range(1, len(COLUMNS) + 1):
                cell = ws.cell(row=r, column=c)
                cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="left")
                cell.border = cell_border

        # Vertically merge Column A (Process Step) and Column B (Requirements) per step group
        if max_row >= 2:
            group_start = 2
            for r in range(3, max_row + 2):
                val_a = ws.cell(row=r, column=1).value if r <= max_row else "NEW_GROUP_SENTINEL"
                if val_a not in (None, ""):
                    group_end = r - 1
                    if group_end > group_start:
                        ws.merge_cells(start_row=group_start, start_column=1, end_row=group_end, end_column=1)
                        ws.merge_cells(start_row=group_start, start_column=2, end_row=group_end, end_column=2)
                    group_start = r

        col_widths = {
            "A": 38, "B": 32, "C": 28, "D": 28,
            "E": 10, "F": 14, "G": 32, "H": 12,
            "I": 34, "J": 34, "K": 11, "L": 10,
        }
        for letter, width in col_widths.items():
            ws.column_dimensions[letter].width = width

        ws.freeze_panes = "A2"

    return output.getvalue()

# --- Sidebar: API Key ---
with st.sidebar:
    st.header("⚙️ Settings")
    default_key = ""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            default_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass

    api_key = st.text_input(
        "Google Gemini API Key",
        value=default_key,
        type="password",
        help="Uses GEMINI_API_KEY from Streamlit Secrets automatically if configured.",
    )
    if default_key:
        st.caption("✅ Loaded API key from Streamlit Secrets")

# --- Main UI ---
st.title("🏭 AWM E-SOP → PFMEA Generator (English)")

tab_zip, tab_img = st.tabs(["📦 Option 1: Upload E-SOP ZIP Package", "🖼️ Option 2: Upload Single Screenshot"])

# ==========================================
# TAB 1: E-SOP ZIP (Batch & Single Step)
# ==========================================
with tab_zip:
    uploaded_zip = st.file_uploader("Upload your zipped E-SOP folder (e.g., ep163 esop.zip)", type=["zip"])

    if uploaded_zip is not None:
        if st.button("📂 Load All Steps from ZIP", type="primary"):
            with st.spinner("Reading awm_data XML and indexing images..."):
                st.session_state.awm_steps = parse_awm_zip(uploaded_zip.getvalue())
                if st.session_state.awm_steps:
                    st.success(f"Loaded {len(st.session_state.awm_steps)} steps!")
                else:
                    st.warning("Could not find awm_data XML inside this ZIP.")

    if st.session_state.awm_steps:
        step_keys = list(st.session_state.awm_steps.keys())
        total_steps = len(step_keys)

        gen_mode = st.radio(
            "Choose Generation Mode:",
            ["🚀 Batch Generate Whole E-SOP (Direct to Excel Download)", "🔍 Single Step Inspect & Edit (With Diagram)"],
            horizontal=True,
        )

        st.divider()

        # --- MODE A: BATCH GENERATE TO EXCEL ---
        if gen_mode.startswith("🚀"):
            st.subheader("🚀 Batch Generate PFMEA to Excel")
            col_r1, col_r2, col_filter = st.columns([1, 1, 2])
            with col_r1:
                start_idx = st.number_input("Start Step # (1-based)", min_value=1, max_value=total_steps, value=1)
            with col_r2:
                end_idx = st.number_input("End Step # (1-based)", min_value=1, max_value=total_steps, value=total_steps)
            with col_filter:
                st.write("")
                st.write("")
                only_with_parts = st.checkbox(
                    "Skip transition/check steps without parts (faster & cleaner)",
                    value=False,
                )

            selected_slice = [
                st.session_state.awm_steps[k]
                for k in step_keys[int(start_idx) - 1 : int(end_idx)]
            ]
            if only_with_parts:
                selected_slice = [s for s in selected_slice if s["has_parts"]]

            BATCH_SIZE = 10  # Smaller batch size (10 steps) avoids 503 overload spikes
            num_batches = (len(selected_slice) + BATCH_SIZE - 1) // BATCH_SIZE
            est_seconds = num_batches * 4

            st.info(
                f"Ready to process **{len(selected_slice)} steps** in **{num_batches} batch(es)** "
                f"(Estimated time: **~{est_seconds // 60}m {est_seconds % 60}s**). "
                "Includes automatic retry if Gemini servers experience temporary 503 high-demand spikes."
            )

            if st.button("⚡ Start Batch Generation", type="primary", disabled=(len(selected_slice) == 0)):
                if not api_key:
                    st.error("Please enter your Google Gemini API Key in the left sidebar first.")
                else:
                    st.session_state.batch_excel_bytes = None
                    st.session_state.batch_summary = ""
                    st.session_state.partial_batch_rows = []
                    st.session_state.partial_batch_meta = ""

                    progress_bar = st.progress(0)
                    status_box = st.empty()
                    all_generated_rows = []
                    start_time = time.time()
                    failed_error = None

                    for b_idx in range(num_batches):
                        batch_chunk = selected_slice[b_idx * BATCH_SIZE : (b_idx + 1) * BATCH_SIZE]
                        first_code = batch_chunk[0]["step_code"]
                        last_code = batch_chunk[-1]["step_code"]

                        elapsed = time.time() - start_time
                        if b_idx > 0:
                            avg_per_batch = elapsed / b_idx
                            rem_sec = int(avg_per_batch * (num_batches - b_idx))
                            eta_str = f"Est. remaining: ~{rem_sec // 60}m {rem_sec % 60}s"
                        else:
                            eta_str = f"Est. total: ~{est_seconds // 60}m {est_seconds % 60}s"

                        pct = int((b_idx / num_batches) * 100)
                        progress_bar.progress(pct)
                        status_box.info(
                            f"⏳ Processing Batch **{b_idx + 1}/{num_batches}** "
                            f"({first_code} to {last_code}) — **{pct}%** | {eta_str}"
                        )

                        try:
                            batch_rows = generate_batch_gemini(api_key, batch_chunk)
                            all_generated_rows.extend(batch_rows)
                            # Save partial progress immediately after every successful batch
                            st.session_state.partial_batch_rows = list(all_generated_rows)
                            st.session_state.partial_batch_meta = (
                                f"Completed through Batch {b_idx + 1}/{num_batches} ({last_code}) — "
                                f"{len(all_generated_rows)} rows saved."
                            )
                        except Exception as e:
                            failed_error = f"Stopped at Batch {b_idx + 1} ({first_code}–{last_code}): {e}"
                            break

                        if b_idx < num_batches - 1:
                            time.sleep(1.5)

                    progress_bar.progress(100 if not failed_error else int((b_idx / num_batches) * 100))
                    total_elapsed = int(time.time() - start_time)

                    if failed_error:
                        status_box.error(failed_error)
                        if all_generated_rows:
                            partial_df = pd.DataFrame(all_generated_rows, columns=COLUMNS)
                            st.session_state.batch_excel_bytes = build_excel_bytes(partial_df)
                            st.session_state.batch_summary = (
                                f"Partial Excel Saved! ({len(partial_df)} rows generated before pause; "
                                "you can download what finished so far OR resume from the stopped step number above)."
                            )
                    elif all_generated_rows:
                        final_df = pd.DataFrame(all_generated_rows, columns=COLUMNS)
                        st.session_state.batch_excel_bytes = build_excel_bytes(final_df)
                        st.session_state.batch_summary = (
                            f"Excel File Ready! ({len(final_df)} failure mode rows generated in "
                            f"{total_elapsed // 60}m {total_elapsed % 60}s; Process Step & Requirements cells merged per step)."
                        )
                        status_box.success("✅ Batch generation complete!")

            # Show Download Button whenever Full OR Partial Excel is ready
            if st.session_state.batch_excel_bytes is not None:
                st.divider()
                res_col1, res_col2 = st.columns([2, 1])
                with res_col1:
                    if "Partial" in st.session_state.batch_summary:
                        st.warning(f"⚠️ **{st.session_state.batch_summary}**")
                    else:
                        st.success(f"🎉 **{st.session_state.batch_summary}**")
                with res_col2:
                    st.download_button(
                        label="⬇️ Download Batch PFMEA (.xlsx)",
                        data=st.session_state.batch_excel_bytes,
                        file_name="PFMEA_Batch_Export.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary",
                        use_container_width=True,
                    )

        # --- MODE B: SINGLE STEP INSPECT & EDIT ---
        else:
            if "step_idx" not in st.session_state or st.session_state.step_idx >= total_steps:
                st.session_state.step_idx = 0

            nav_prev, nav_select, nav_next = st.columns([1, 4, 1])
            with nav_prev:
                st.write("")
                if st.button("⬅️ Previous", use_container_width=True, disabled=(st.session_state.step_idx <= 0)):
                    st.session_state.step_idx -= 1
                    st.rerun()
            with nav_next:
                st.write("")
                if st.button("Next ➡️", use_container_width=True, disabled=(st.session_state.step_idx >= total_steps - 1)):
                    st.session_state.step_idx += 1
                    st.rerun()
            with nav_select:
                chosen_label = st.selectbox(
                    f"Select Process Step ({st.session_state.step_idx + 1} of {total_steps}):",
                    step_keys,
                    index=st.session_state.step_idx,
                )
                st.session_state.step_idx = step_keys.index(chosen_label)

            step_info = st.session_state.awm_steps[chosen_label]
            selected_step_text = step_info["raw_text"]
            selected_step_image = None

            prev_col1, prev_col2 = st.columns([1, 1])
            with prev_col1:
                st.caption("Extracted Step Details:")
                st.text_area("Step Content", value=selected_step_text, height=210, disabled=True, label_visibility="collapsed")
            with prev_col2:
                if step_info["image_bytes"]:
                    st.caption(f"Diagram: {step_info['image_name']}")
                    selected_step_image = Image.open(io.BytesIO(step_info["image_bytes"]))
                    st.image(selected_step_image, use_container_width=True)
                else:
                    st.info("No diagram image attached to this step.")

            fast_text_only = st.checkbox("⚡ Fast Text-Only Mode (skip sending diagram image)", value=False)

            if st.button("⚡ Generate PFMEA for Selected Step", type="primary"):
                if not api_key:
                    st.error("Please enter your Google Gemini API Key in the left sidebar first.")
                else:
                    with st.spinner(f"Generating PFMEA for {step_info['step_code']}..."):
                        img_to_send = None if fast_text_only else selected_step_image
                        generated_df = generate_single_step_gemini(api_key, selected_step_text, img_to_send)
                        st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                        st.rerun()

# ==========================================
# TAB 2: Single Screenshot Upload
# ==========================================
with tab_img:
    uploaded_img = st.file_uploader("Upload AWM Step Screenshot (.png, .jpg)", type=["png", "jpg", "jpeg"])
    extra_notes = st.text_input("Optional extra context (e.g., Step number or special requirement)")

    if uploaded_img:
        img_preview = Image.open(uploaded_img)
        st.image(img_preview, caption="Uploaded AWM Screen", width=650)

        if st.button("⚡ Generate PFMEA from Screenshot", type="primary"):
            if not api_key:
                st.error("Please enter your Google Gemini API Key in the left sidebar first.")
            else:
                with st.spinner("Reading screenshot and drafting PFMEA rows..."):
                    generated_df = generate_single_step_gemini(api_key, extra_notes, img_preview)
                    st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                    st.rerun()

# --- Show Interactive Table ONLY when Single-Step rows exist ---
if not st.session_state.pfmea_df.empty:
    st.divider()
    st.subheader(f"📋 Single-Step PFMEA Rows ({len(st.session_state.pfmea_df)} rows)")

    if st.button("🗑️ Clear Single-Step Rows"):
        st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)
        st.rerun()

    edited_df = st.data_editor(
        st.session_state.pfmea_df,
        num_rows="dynamic",
        use_container_width=True,
        height=350,
    )
    st.session_state.pfmea_df = edited_df

    tsv_buffer = io.StringIO()
    export_clean = edited_df.fillna("")
    export_clean.to_csv(tsv_buffer, sep="\t", index=False, header=False)
    tsv_string = json.dumps(tsv_buffer.getvalue())

    col_copy, col_dl = st.columns([1, 1])
    with col_copy:
        components.html(
            f"""
            <button onclick='navigator.clipboard.writeText({tsv_string}).then(() => {{
                this.innerText = "✅ Copied! Now press Ctrl+V in Excel";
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
            """,
            height=50,
        )
    with col_dl:
        excel_bytes = build_excel_bytes(export_clean)
        st.download_button(
            label="⬇️ Download Single-Step PFMEA (.xlsx)",
            data=excel_bytes,
            file_name="PFMEA_SingleStep_Export.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
