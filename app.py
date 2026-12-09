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

# --- Pydantic Schemas for Strict Excel Column Output ---
class PFMEARow(BaseModel):
    process_step: str = Field(description="Process Step / Function including step code, operation, JIG No, and Parts No")
    requirements: str = Field(description="Critical product/process requirements, specs, and diagram callouts")
    failure_mode: str = Field(description="Potential Failure Mode (what could go wrong at this step)")
    failure_effect: str = Field(description="Potential Effects of Failure on the assembly or end customer")
    failure_cause: str = Field(description="Potential Causes of Failure (operator error, machine/jig issue, material)")
    prevention_controls: str = Field(description="Current Process Controls (Prevention) such as Pokayoke, WI, or jig design")
    detection_controls: str = Field(description="Current Process Controls (Detection) such as visual check, sensor, or inspection")

class PFMEAResponse(BaseModel):
    rows: list[PFMEARow]

class BatchStepPFMEA(BaseModel):
    step_id: str = Field(description="Exact Step ID from the input, e.g., S0001")
    process_step: str = Field(description="Process Step / Function including step code, operation, JIG No, and Parts No")
    requirements: str = Field(description="Critical product/process requirements and specs")
    failure_modes: list[PFMEARow] = Field(description="2 to 3 distinct Potential Failure Modes for this specific step")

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

if "pfmea_df" not in st.session_state:
    st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)

if "awm_steps" not in st.session_state:
    st.session_state.awm_steps = []

if "awm_images" not in st.session_state:
    st.session_state.awm_images = {}

if "batch_excel_bytes" not in st.session_state:
    st.session_state.batch_excel_bytes = None

if "batch_summary" not in st.session_state:
    st.session_state.batch_summary = None

# --- Helper: Parse Uploaded AWM E-SOP ZIP ---
def parse_awm_zip(uploaded_zip):
    steps_list = []
    images_dict = {}

    with zipfile.ZipFile(uploaded_zip, "r") as zf:
        all_names = zf.namelist()
        data_xml_name = None

        for name in all_names:
            lower = name.lower()
            if lower.endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif")):
                base = os.path.basename(name).lower()
                images_dict[base] = zf.read(name)
            if "awm_data" in lower and not lower.endswith("/"):
                data_xml_name = name

        if not data_xml_name:
            for name in all_names:
                if name.lower().endswith(".xml"):
                    data_xml_name = name
                    break

        if not data_xml_name:
            return [], {}

        raw_bytes = zf.read(data_xml_name)
        xml_text = raw_bytes.decode("utf-8", errors="ignore")
        root = ET.fromstring(xml_text)

        current_section = ""
        for step_el in root.findall(".//step"):
            seq_no = step_el.get("no", "")
            stepinfo = step_el.find("stepinfo")
            dspno = ""
            name = ""
            steptime = ""
            extra_items = []

            if stepinfo is not None:
                dspno = (stepinfo.findtext("dspno") or "").strip()
                name = (stepinfo.findtext("name") or "").strip()
                steptime = (stepinfo.findtext("steptime") or "").strip()
                for it in stepinfo.findall("item"):
                    txt = (it.text or "").strip()
                    if txt:
                        extra_items.append(txt)

            if name.startswith("***") and not dspno:
                current_section = name.strip("* ").strip()
                continue

            if not dspno and not name:
                continue

            parts = []
            for up in step_el.findall(".//usepart"):
                els = [(e.text or "").strip() for e in up.findall("element") if (e.text or "").strip()]
                if els:
                    parts.append(" | ".join(els))

            details = []
            for dt in step_el.findall(".//detail/*"):
                txt = (dt.text or "").strip()
                if txt:
                    details.append(txt)

            img_files = []
            for pn in step_el.findall(".//playname"):
                fn = (pn.text or "").strip()
                if fn:
                    img_files.append(os.path.basename(fn).lower())

            step_id = dspno if dspno else f"Seq-{seq_no}"
            label = f"{step_id} — [{current_section}] {name}" if current_section else f"{step_id} — {name}"

            lines = []
            if current_section:
                lines.append(f"Section: {current_section}")
            lines.append(f"Step Code: {step_id} (Sequence: {seq_no})")
            lines.append(f"Operation: {name}")
            if steptime:
                lines.append(f"Standard Time: {steptime}")
            if extra_items:
                lines.append("Additional Specs / JIG / Torque: " + " | ".join(extra_items))
            if parts:
                lines.append("Parts Used:\n" + "\n".join(f"  - {p}" for p in parts))
            if details:
                lines.append("Work Details:\n" + "\n".join(f"  - {d}" for d in details))

            steps_list.append({
                "step_id": step_id,
                "seq_no": seq_no,
                "label": label,
                "name": name,
                "section": current_section,
                "summary_text": "\n".join(lines),
                "img_files": img_files,
            })

    return steps_list, images_dict

# --- Helper: Resize Image for Fast Upload ---
def prepare_fast_image(img: Image.Image, max_dim: int = 1024) -> Image.Image:
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    return img

# --- Helper: Build Physically Merged Excel File ---
def build_merged_excel(df: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.fillna("").to_excel(writer, index=False, sheet_name="PFMEA")
        ws = writer.sheets["PFMEA"]

        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True, size=11)
        thin_side = Side(style="thin", color="BFBFBF")
        cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

        # Style Header Row
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border
        ws.row_dimensions[1].height = 28

        # Style Data Rows & Merge Columns A (1) and B (2) across grouped Failure Modes
        max_row = ws.max_row
        merge_start = 2

        for r in range(2, max_row + 1):
            for c in range(1, len(COLUMNS) + 1):
                cell = ws.cell(row=r, column=c)
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                cell.border = cell_border

            val_a = str(ws.cell(row=r, column=1).value or "").strip()
            if r == 2:
                merge_start = 2
            elif val_a != "":
                if r - 1 > merge_start:
                    ws.merge_cells(start_row=merge_start, start_column=1, end_row=r - 1, end_column=1)
                    ws.merge_cells(start_row=merge_start, start_column=2, end_row=r - 1, end_column=2)
                merge_start = r

        # Handle final group at bottom of sheet
        if max_row > merge_start:
            ws.merge_cells(start_row=merge_start, start_column=1, end_row=max_row, end_column=1)
            ws.merge_cells(start_row=merge_start, start_column=2, end_row=max_row, end_column=2)

        # Set Clean Column Widths
        col_widths = {
            "A": 36, "B": 32, "C": 28, "D": 28,
            "E": 11, "F": 14, "G": 32, "H": 12,
            "I": 34, "J": 34, "K": 11, "L": 11,
        }
        for col_letter, width in col_widths.items():
            ws.column_dimensions[col_letter].width = width

    return output.getvalue()

# --- Helper: Single Step Gemini Call ---
def generate_single_step_gemini(api_key: str, step_text: str, image_obj=None):
    clean_key = api_key.strip()
    client = genai.Client(api_key=clean_key)

    prompt = (
        "You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.\n"
        "Analyze the provided Assembly-Work Manager (AWM) E-SOP step information and/or diagram.\n"
        "Extract:\n"
        "1. Process Step / Function: Include the Step code, operation, Part Numbers/Names, JIG No, and Torque specs if shown.\n"
        "2. Requirements: Exact assembly specs, quantities, and any callout instructions.\n"
        "3. Generate 2 to 3 specific Potential Failure Modes for this exact step.\n"
        "4. Provide clear Potential Effects of Failure, Potential Causes of Failure, Prevention Controls, and Detection Controls in English.\n"
        "Keep entries concise and directly tied to the parts and instructions shown."
    )

    contents = [prompt]
    if step_text:
        contents.append(f"E-SOP Step Data:\n{step_text}")
    if image_obj is not None:
        contents.append(prepare_fast_image(image_obj))

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PFMEAResponse,
                    temperature=0.2,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            data = json.loads(response.text)
            rows_out = []
            for idx, item in enumerate(data.get("rows", [])):
                rows_out.append({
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
            return pd.DataFrame(rows_out), None
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                if attempt < 2:
                    time.sleep(12)
                    continue
            return pd.DataFrame(), f"Gemini API Error: {err_str}"
    return pd.DataFrame(), "Rate limit exceeded. Please wait 15 seconds and try again."

# --- Helper: Batch Steps Gemini Call (Grouped Output: Step & Req Only Once Per Step) ---
def generate_batch_gemini(api_key: str, batch_steps: list):
    clean_key = api_key.strip()
    client = genai.Client(api_key=clean_key)

    combined_text = "\n\n---\n\n".join(s["summary_text"] for s in batch_steps)
    prompt = (
        "You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.\n"
        "Analyze each of the following Assembly-Work Manager (AWM) E-SOP steps.\n"
        "For EACH step:\n"
        "1. Return its exact step_id.\n"
        "2. Provide process_step (Step code, operation, Part Numbers, JIG No, Torque).\n"
        "3. Provide requirements (assembly specs, quantities, critical checks).\n"
        "4. Generate 2 to 3 realistic Potential Failure Modes with Effects, Causes, Prevention Controls, and Detection Controls in English.\n"
        "Be concise, practical, and specific to the parts and operations listed."
    )

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[prompt, combined_text],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=BatchPFMEAResponse,
                    temperature=0.2,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            data = json.loads(response.text)
            rows_out = []
            for step_obj in data.get("steps", []):
                fms = step_obj.get("failure_modes", [])
                for idx, fm in enumerate(fms):
                    rows_out.append({
                        "Process Step / Function": step_obj["process_step"] if idx == 0 else "",
                        "Requirements": step_obj["requirements"] if idx == 0 else "",
                        "Potential Failure Mode": fm["failure_mode"],
                        "Potential Effects of Failure": fm["failure_effect"],
                        "Severity": None,
                        "Classification": "",
                        "Potential Causes of Failure": fm["failure_cause"],
                        "Occurrence": None,
                        "Current Process Controls (Prevention)": fm["prevention_controls"],
                        "Current Process Controls (Detection)": fm["detection_controls"],
                        "Detection": None,
                        "RPN": None,
                    })
            return rows_out, None
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                if attempt < 2:
                    time.sleep(15)
                    continue
            return [], f"Gemini API Error: {err_str}"
    return [], "Rate limit exceeded during batch."

# --- Sidebar: API Key & Settings ---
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
        help="Loaded automatically from Streamlit Secrets if configured.",
    )

    append_mode = st.radio(
        "Single-Step Table Mode",
        ["Append to existing rows (Build full sheet)", "Replace table (Single step copy-paste)"],
        index=0,
    )

    if st.button("🗑️ Clear Single-Step Table"):
        st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)
        st.rerun()

# --- Main UI ---
st.title("🏭 AWM E-SOP → PFMEA Generator (English)")

tab_zip, tab_image = st.tabs(["📦 Option 1: Upload E-SOP ZIP Package", "🖼️ Option 2: Upload AWM Screenshot"])

# TAB 1: ZIP Package Mode
with tab_zip:
    uploaded_zip = st.file_uploader("Upload your zipped E-SOP folder (e.g., ep163 esop.zip)", type=["zip"])
    if uploaded_zip is not None:
        if st.button("📂 Load All Steps from ZIP", type="primary"):
            with st.spinner("Parsing awm_data XML & indexing diagrams..."):
                steps_list, images_dict = parse_awm_zip(uploaded_zip)
                st.session_state.awm_steps = steps_list
                st.session_state.awm_images = images_dict
                if steps_list:
                    st.success(f"Loaded {len(steps_list)} steps and {len(images_dict)} diagrams!")
                else:
                    st.warning("No steps found inside ZIP. Try Option 2 (Screenshot Upload).")

    if st.session_state.awm_steps:
        steps_list = st.session_state.awm_steps
        total_steps = len(steps_list)

        mode_choice = st.radio(
            "Choose Generation Mode:",
            ["🚀 Batch Generate (All Steps or Range → Instant Merged Excel)", "🔍 Single Step Generate (With CAD Diagram Preview)"],
            horizontal=True,
        )

        st.divider()

        # --- BATCH GENERATE MODE ---
        if mode_choice.startswith("🚀"):
            st.subheader("🚀 Batch PFMEA Generator → Merged Excel")
            col_r1, col_r2, col_r3 = st.columns([1, 1, 1])
            with col_r1:
                start_idx = st.number_input("Start Step # (1-based)", min_value=1, max_value=total_steps, value=1, step=1)
            with col_r2:
                end_idx = st.number_input("End Step #", min_value=1, max_value=total_steps, value=total_steps, step=1)
            with col_r3:
                batch_size = st.selectbox("Steps per AI Batch", [10, 15, 20], index=1, help="Larger batches finish faster.")

            selected_slice = steps_list[int(start_idx) - 1 : int(end_idx)]
            num_selected = len(selected_slice)
            est_batches = max(1, (num_selected + batch_size - 1) // batch_size)
            est_seconds = est_batches * 4
            st.caption(f"Selected **{num_selected} steps** ({est_batches} AI batches) • Estimated time: **~{est_seconds // 60}m {est_seconds % 60}s**")

            if st.button("⚡ Start Batch Generate & Build Merged Excel", type="primary"):
                if not api_key:
                    st.error("Please enter your Google Gemini API Key in the left sidebar first.")
                elif start_idx > end_idx:
                    st.error("Start Step must be less than or equal to End Step.")
                else:
                    st.session_state.batch_excel_bytes = None
                    st.session_state.batch_summary = None

                    progress_bar = st.progress(0.0)
                    status_text = st.empty()
                    all_batch_rows = []
                    start_time = time.time()
                    had_error = False

                    batches = [selected_slice[i : i + batch_size] for i in range(0, num_selected, batch_size)]
                    total_b = len(batches)

                    for b_idx, batch in enumerate(batches):
                        elapsed = time.time() - start_time
                        if b_idx > 0:
                            avg_per_batch = elapsed / b_idx
                            rem_sec = int(avg_per_batch * (total_b - b_idx))
                            eta_str = f" | ETA: ~{rem_sec // 60}m {rem_sec % 60}s remaining"
                        else:
                            eta_str = f" | Est. total: ~{est_seconds // 60}m {est_seconds % 60}s"

                        first_id = batch[0]["step_id"]
                        last_id = batch[-1]["step_id"]
                        pct = int((b_idx / total_b) * 100)
                        status_text.info(f"⏳ Processing Batch {b_idx + 1}/{total_b} ({first_id} to {last_id}) — {pct}%{eta_str}")

                        rows, err = generate_batch_gemini(api_key, batch)
                        if err:
                            st.error(f"Stopped at Batch {b_idx + 1} ({first_id}–{last_id}): {err}")
                            had_error = True
                            break

                        all_batch_rows.extend(rows)
                        progress_bar.progress((b_idx + 1) / total_b)

                        # Polite delay between batches to respect free-tier RPM limits
                        if b_idx < total_b - 1:
                            time.sleep(2.5)

                    if all_batch_rows:
                        batch_df = pd.DataFrame(all_batch_rows, columns=COLUMNS)
                        st.session_state.batch_excel_bytes = build_merged_excel(batch_df)
                        total_elapsed = int(time.time() - start_time)
                        st.session_state.batch_summary = {
                            "steps_count": num_selected,
                            "rows_count": len(batch_df),
                            "time_sec": total_elapsed,
                            "partial": had_error,
                        }
                        if not had_error:
                            status_text.success(f"✅ Completed 100%! Generated {len(batch_df)} PFMEA rows across {num_selected} steps in {total_elapsed // 60}m {total_elapsed % 60}s.")

            # Direct Excel Download Card Next to Summary (No heavy web table rendered)
            if st.session_state.batch_excel_bytes and st.session_state.batch_summary:
                summ = st.session_state.batch_summary
                st.divider()
                col_info, col_btn = st.columns([2, 1])
                with col_info:
                    st.success(
                        f"📊 **Excel Ready:** {summ['rows_count']} PFMEA rows generated for **{summ['steps_count']} steps** "
                        f"(Process Step & Requirements cells physically merged)."
                    )
                with col_btn:
                    st.download_button(
                        label="⬇️ Download Batch PFMEA (.xlsx)",
                        data=st.session_state.batch_excel_bytes,
                        file_name="PFMEA_Batch_Merged.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary",
                        use_container_width=True,
                    )

        # --- SINGLE STEP MODE ---
        else:
            if "step_idx" not in st.session_state or st.session_state.step_idx >= total_steps:
                st.session_state.step_idx = 0

            nav_prev, nav_select, nav_next = st.columns([1, 4, 1])
            with nav_prev:
                st.write("")
                st.write("")
                if st.button("⬅️ Previous", use_container_width=True, disabled=(st.session_state.step_idx <= 0)):
                    st.session_state.step_idx -= 1
                    st.rerun()

            with nav_select:
                labels = [s["label"] for s in steps_list]
                chosen_label = st.selectbox(
                    f"Select Process Step ({st.session_state.step_idx + 1} of {total_steps}):",
                    labels,
                    index=st.session_state.step_idx,
                )
                new_idx = labels.index(chosen_label)
                if new_idx != st.session_state.step_idx:
                    st.session_state.step_idx = new_idx
                    st.rerun()

            with nav_next:
                st.write("")
                st.write("")
                if st.button("Next ➡️", use_container_width=True, disabled=(st.session_state.step_idx >= total_steps - 1)):
                    st.session_state.step_idx += 1
                    st.rerun()

            step_info = steps_list[st.session_state.step_idx]
            selected_step_text = step_info["summary_text"]
            selected_step_image = None

            prev_col1, prev_col2 = st.columns([1, 1])
            with prev_col1:
                st.caption("Extracted Step Details:")
                st.text_area("Step Content", value=selected_step_text, height=220, disabled=True, label_visibility="collapsed")
            with prev_col2:
                matched_imgs = [fn for fn in step_info["img_files"] if fn in st.session_state.awm_images]
                if matched_imgs:
                    st.caption(f"Step Diagram ({matched_imgs[0]}):")
                    selected_step_image = Image.open(io.BytesIO(st.session_state.awm_images[matched_imgs[0]]))
                    st.image(selected_step_image, use_container_width=True)
                else:
                    st.info("No diagram image attached to this specific step.")

            fast_text_only = st.checkbox(
                "⚡ Fast Text-Only Mode (Skip sending diagram image for ~2 sec generation)",
                value=True,
            )

            if st.button("⚡ Generate PFMEA for Selected Step", type="primary", key=f"gen_btn_{st.session_state.step_idx}"):
                if not api_key:
                    st.error("Please enter your Google Gemini API Key in the left sidebar first.")
                else:
                    img_to_send = None if fast_text_only else selected_step_image
                    with st.spinner(f"Generating PFMEA for {step_info['step_id']}..."):
                        generated_df, err = generate_single_step_gemini(api_key, selected_step_text, img_to_send)
                        if err:
                            st.error(err)
                        elif not generated_df.empty:
                            if append_mode.startswith("Append"):
                                st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                            else:
                                st.session_state.pfmea_df = generated_df
                            st.rerun()

# TAB 2: Screenshot Upload Mode
with tab_image:
    st.info("Tip: Press **Win + Shift + S** on your AWM screen, upload the screenshot below, and click Generate.")
    uploaded_img = st.file_uploader("Upload AWM Step Screenshot (.png, .jpg)", type=["png", "jpg", "jpeg"])
    extra_notes = st.text_input("Optional extra context (e.g., Step number or special requirement)")

    if uploaded_img:
        img_preview = Image.open(uploaded_img)
        st.image(img_preview, caption="Uploaded AWM Screen", width=650)

        if st.button("⚡ Generate PFMEA from Screenshot", type="primary"):
            if not api_key:
                st.error("Please enter your Google Gemini API Key in the left sidebar first.")
            else:
                with st.spinner("Reading AWM screen and drafting PFMEA rows..."):
                    generated_df, err = generate_single_step_gemini(api_key, extra_notes, img_preview)
                    if err:
                        st.error(err)
                    elif not generated_df.empty:
                        if append_mode.startswith("Append"):
                            st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                        else:
                            st.session_state.pfmea_df = generated_df
                        st.rerun()

# --- Single-Step Editable Table & Copy/Export ---
if not st.session_state.pfmea_df.empty:
    st.divider()
    st.subheader(f"📋 Single-Step PFMEA Worksheet ({len(st.session_state.pfmea_df)} rows)")

    column_config = {
        "Severity": st.column_config.NumberColumn("Severity", min_value=1, max_value=10, step=1),
        "Occurrence": st.column_config.NumberColumn("Occurrence", min_value=1, max_value=10, step=1),
        "Detection": st.column_config.NumberColumn("Detection", min_value=1, max_value=10, step=1),
        "RPN": st.column_config.NumberColumn("RPN (Auto)", disabled=True),
    }

    edited_df = st.data_editor(
        st.session_state.pfmea_df,
        column_config=column_config,
        num_rows="dynamic",
        use_container_width=True,
        height=380,
    )

    def calc_rpn(row):
        if pd.notna(row["Severity"]) and pd.notna(row["Occurrence"]) and pd.notna(row["Detection"]):
            return int(row["Severity"] * row["Occurrence"] * row["Detection"])
        return None

    edited_df["RPN"] = edited_df.apply(calc_rpn, axis=1)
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
        merged_single_bytes = build_merged_excel(edited_df)
        st.download_button(
            label="⬇️ Download Merged Excel (.xlsx)",
            data=merged_single_bytes,
            file_name="PFMEA_Single_Merged.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
