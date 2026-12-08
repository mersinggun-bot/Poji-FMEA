import os
import re
import glob
import json
import io
import zipfile
import tempfile
import xml.etree.ElementTree as ET
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

st.set_page_config(page_title="AWM E-SOP to PFMEA Generator", layout="wide")

# --- Pydantic Schema for Strict Excel Column Output ---
class PFMEARow(BaseModel):
    process_step: str = Field(description="Process Step / Function including step number, operation, JIG No, and Parts No")
    requirements: str = Field(description="Critical product/process requirements and diagram callouts")
    failure_mode: str = Field(description="Potential Failure Mode (what could go wrong at this step)")
    failure_effect: str = Field(description="Potential Effects of Failure on the assembly or end customer")
    failure_cause: str = Field(description="Potential Causes of Failure (operator error, machine/jig issue, material)")
    prevention_controls: str = Field(description="Current Process Controls (Prevention) such as Pokayoke, WI, or jig design")
    detection_controls: str = Field(description="Current Process Controls (Detection) such as visual check, sensor, or inspection")

class PFMEAResponse(BaseModel):
    rows: list[PFMEARow]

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
    st.session_state.awm_steps = {}

if "temp_dir" not in st.session_state:
    st.session_state.temp_dir = None

# --- Helper: Parse AWM XML Data (awm_data) & Images ---
def parse_awm_directory(root_dir: str):
    steps_found = {}
    if not os.path.exists(root_dir):
        return steps_found

    # Map all image filenames in the extracted folder for quick lookup
    image_lookup = {}
    for img_ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif"):
        for img_path in glob.glob(os.path.join(root_dir, "**", img_ext), recursive=True):
            image_lookup[os.path.basename(img_path).lower()] = img_path

    # Locate awm_data file (could be awm_data, awm_data.html, awm_data.xml, etc.)
    awm_data_files = []
    for fpath in glob.glob(os.path.join(root_dir, "**", "*awm_data*"), recursive=True):
        if os.path.isfile(fpath):
            awm_data_files.append(fpath)

    for data_file in awm_data_files:
        try:
            with open(data_file, "r", encoding="utf-8", errors="ignore") as f:
                raw_content = f.read().strip()

            if "<workmanual" in raw_content or "<step" in raw_content:
                root = ET.fromstring(raw_content)
                current_section = ""

                for idx, step_el in enumerate(root.findall(".//step"), start=1):
                    step_no = step_el.get("no", str(idx))
                    stepinfo = step_el.find("stepinfo")
                    dspno = ""
                    name = ""
                    extra_items = []

                    if stepinfo is not None:
                        dspno_el = stepinfo.find("dspno")
                        name_el = stepinfo.find("name")
                        dspno = (dspno_el.text or "").strip() if dspno_el is not None else ""
                        name = (name_el.text or "").strip() if name_el is not None else ""

                        for item_el in stepinfo.findall("item"):
                            if item_el.text and item_el.text.strip():
                                extra_items.append(item_el.text.strip())

                    # Track section headers like ***** PCB BREAKING *****
                    if name.startswith("*****") and name.endswith("*****"):
                        current_section = name.strip("* ").strip()
                        continue

                    if not name and not dspno:
                        continue

                    # Extract parts used
                    parts_list = []
                    for usepart in step_el.findall(".//usepart"):
                        elems = [
                            (el.text or "").strip()
                            for el in usepart.findall("element")
                            if el.text and el.text.strip()
                        ]
                        if elems:
                            parts_list.append(" | ".join(elems))

                    # Extract detail text
                    detail_texts = [
                        (d.text or "").strip()
                        for d in step_el.findall(".//detail")
                        if d.text and d.text.strip()
                    ]

                    # Extract linked diagram image
                    matched_images = []
                    for tag_name in ("playname", "image"):
                        for media_el in step_el.findall(f".//{tag_name}"):
                            if media_el.text and media_el.text.strip():
                                img_name = os.path.basename(media_el.text.strip()).lower()
                                if img_name in image_lookup:
                                    matched_images.append(image_lookup[img_name])

                    # Build clean readable text summary for Gemini
                    lines = []
                    if current_section:
                        lines.append(f"Section: {current_section}")
                    if dspno:
                        lines.append(f"Step Code (dspno): {dspno}")
                    else:
                        lines.append(f"Step Sequence No: {step_no}")
                    if name:
                        lines.append(f"Operation / Work: {name}")
                    if extra_items:
                        lines.append("Specs / JIG / Torque: " + ", ".join(extra_items))
                    if parts_list:
                        lines.append("Parts Used:\n- " + "\n- ".join(parts_list))
                    if detail_texts:
                        lines.append("Details: " + " | ".join(detail_texts))

                    step_summary = "\n".join(lines)
                    code_prefix = dspno if dspno else f"Step {int(step_no):03d}"
                    sec_tag = f"[{current_section}] " if current_section else ""
                    label = f"{code_prefix} — {sec_tag}{name}"

                    steps_found[label] = {
                        "order": idx,
                        "raw_text": step_summary,
                        "images": matched_images,
                    }
        except Exception:
            continue

    return steps_found

# --- Helper: Call Gemini API (Supports both AIzaSy and AQ. Vertex Express keys + fallback) ---
def generate_pfmea_from_gemini(api_key: str, step_text: str, image_obj=None):
    clean_key = api_key.strip()
    if clean_key.startswith("AQ."):
        client = genai.Client(api_key=clean_key, vertexai=True)
    else:
        client = genai.Client(api_key=clean_key)

    prompt = """
    You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.
    Analyze the provided Assembly-Work Manager (AWM) E-SOP step information and/or screenshot.
    
    Extract:
    1. Process Step / Function: Include the Step code/number, Operation/Work description, Part Numbers/Names, JIG No, and Torque specs if shown.
    2. Requirements: Exact assembly specs, quantities, and any callout instructions (e.g., yellow callout boxes on CAD diagrams).
    3. Generate 2 to 4 realistic, specific Potential Failure Modes for this exact step (e.g., missing part/chemical, wrong quantity, mis-positioning on jig, improper seating).
    4. Provide clear Potential Effects of Failure, Potential Causes of Failure, Prevention Controls, and Detection Controls in professional manufacturing English.
    
    Keep entries concise, practical, and directly tied to the parts, jigs, and instructions shown.
    """

    contents = [prompt]
    if step_text:
        contents.append(f"E-SOP Extracted Data:\n{step_text}")
    if image_obj is not None:
        contents.append(image_obj)

    last_error = None
    for model_name in ["gemini-2.5-flash", "gemini-2.0-flash"]:
        try:
            response = client.models.generate_content(
                model=model_name,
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
            return pd.DataFrame(new_rows), None
        except Exception as e:
            last_error = str(e)
            continue

    return pd.DataFrame(columns=COLUMNS), last_error

# --- Sidebar: API Key & Mode Settings ---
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
        help="Automatically loaded from Streamlit Secrets if configured."
    )

    append_mode = st.radio(
        "Table Mode",
        ["Append to existing rows (Build full sheet)", "Replace table (Single step copy-paste)"],
        index=0
    )

    if st.button("🗑️ Clear All Table Rows"):
        st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)
        st.rerun()

# --- Main UI ---
st.title("🏭 AWM E-SOP → PFMEA Generator (English)")

tab_zip, tab_image = st.tabs(["📦 Option 1: Upload E-SOP ZIP Package", "🖼️ Option 2: Upload AWM Screenshot"])

# TAB 1: E-SOP ZIP Upload Mode
with tab_zip:
    uploaded_zip = st.file_uploader("Upload your E-SOP ZIP file (e.g., ep163 esop.zip)", type=["zip"])
    if uploaded_zip is not None:
        if st.button("📂 Load All Steps from ZIP"):
            tmp_dir = tempfile.mkdtemp()
            st.session_state.temp_dir = tmp_dir
            with zipfile.ZipFile(uploaded_zip, "r") as zf:
                zf.extractall(tmp_dir)
            st.session_state.awm_steps = parse_awm_directory(tmp_dir)
            if st.session_state.awm_steps:
                st.success(f"Loaded {len(st.session_state.awm_steps)} assembly steps from awm_data!")
            else:
                st.warning("Could not parse steps from awm_data inside the ZIP. Try Option 2 (Screenshot Upload).")

    if st.session_state.awm_steps:
        chosen_label = st.selectbox("Select Process Step to Generate:", list(st.session_state.awm_steps.keys()))
        step_info = st.session_state.awm_steps[chosen_label]
        selected_step_text = step_info["raw_text"]
        selected_step_image = None

        prev_col1, prev_col2 = st.columns([1, 1])
        with prev_col1:
            st.caption("Extracted Step Details:")
            st.text_area("Step Content", value=selected_step_text, height=220, disabled=True, label_visibility="collapsed")
        with prev_col2:
            if step_info["images"]:
                st.caption("Linked Step Diagram:")
                selected_step_image = Image.open(step_info["images"][0])
                st.image(selected_step_image, use_container_width=True)
            else:
                st.info("No diagram linked to this step.")

        if st.button("⚡ Generate PFMEA for Selected Step", type="primary"):
            if not api_key:
                st.error("Please enter your Google Gemini API Key in the left sidebar or Streamlit Secrets.")
            else:
                with st.spinner(f"Analyzing {chosen_label}..."):
                    generated_df, err_msg = generate_pfmea_from_gemini(api_key, selected_step_text, selected_step_image)
                    if err_msg:
                        st.error(f"Gemini API Error: {err_msg}")
                    elif not generated_df.empty:
                        if append_mode.startswith("Append"):
                            st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                        else:
                            st.session_state.pfmea_df = generated_df
                        st.success(f"Generated {len(generated_df)} PFMEA rows!")

# TAB 2: Screenshot Upload Mode
with tab_image:
    st.info("Tip: Press **Win + Shift + S** on your AWM screen, save or upload the screenshot below, and click Generate.")
    uploaded_img = st.file_uploader("Upload AWM Step Screenshot (.png, .jpg)", type=["png", "jpg", "jpeg"])
    extra_notes = st.text_input("Optional extra context (e.g., Step number or special requirement not visible in image)")

    if uploaded_img:
        img_preview = Image.open(uploaded_img)
        st.image(img_preview, caption="Uploaded AWM Screen", width=650)

        if st.button("⚡ Generate PFMEA from Screenshot", type="primary"):
            if not api_key:
                st.error("Please enter your Google Gemini API Key in the left sidebar or Streamlit Secrets.")
            else:
                with st.spinner("Reading AWM screen and drafting PFMEA rows..."):
                    generated_df, err_msg = generate_pfmea_from_gemini(api_key, extra_notes, img_preview)
                    if err_msg:
                        st.error(f"Gemini API Error: {err_msg}")
                    elif not generated_df.empty:
                        if append_mode.startswith("Append"):
                            st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                        else:
                            st.session_state.pfmea_df = generated_df
                        st.success(f"Generated {len(generated_df)} PFMEA rows!")

# --- Editable PFMEA Output Table ---
st.divider()
st.subheader("📋 Generated PFMEA Rows (Ready to Copy to Excel)")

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

# Auto-calculate RPN if user decides to fill S, O, D
def calc_rpn(row):
    if pd.notna(row["Severity"]) and pd.notna(row["Occurrence"]) and pd.notna(row["Detection"]):
        return int(row["Severity"] * row["Occurrence"] * row["Detection"])
    return None

if not edited_df.empty:
    edited_df["RPN"] = edited_df.apply(calc_rpn, axis=1)
    st.session_state.pfmea_df = edited_df

# --- Copy to Clipboard (Excel Ctrl+V Ready) & Download ---
if not edited_df.empty:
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
        excel_out = io.BytesIO()
        with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
            export_clean.to_excel(writer, index=False, sheet_name="PFMEA")
        st.download_button(
            label="⬇️ Download as Excel (.xlsx)",
            data=excel_out.getvalue(),
            file_name="PFMEA_Generated.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
