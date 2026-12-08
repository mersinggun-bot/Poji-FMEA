import os
import re
import io
import json
import zipfile
import tempfile
import xml.etree.ElementTree as ET
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

st.set_page_config(page_title="AWM E-SOP to PFMEA Generator", layout="wide")

# --- Pydantic Schema for Strict Excel Column Output ---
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

# --- Helper: Parse AWM XML Data (awm_data) ---
def parse_awm_xml(extract_dir: str):
    steps_found = {}
    awm_data_path = None
    image_lookup = {}

    # Walk extracted folder to find awm_data and index all images
    for root_dir, _, files in os.walk(extract_dir):
        for f in files:
            full_path = os.path.join(root_dir, f)
            lower_f = f.lower()
            if lower_f.startswith("awm_data"):
                awm_data_path = full_path
            if lower_f.endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif")):
                image_lookup[lower_f] = full_path

    if not awm_data_path:
        return steps_found

    try:
        with open(awm_data_path, "r", encoding="utf-8", errors="ignore") as f:
            xml_text = f.read()

        # Clean potential BOM or trailing junk
        xml_start = xml_text.find("<?xml")
        if xml_start != -1:
            xml_text = xml_text[xml_start:]

        root = ET.fromstring(xml_text)
        current_section = ""

        for step_elem in root.findall(".//step"):
            step_no = step_elem.attrib.get("no", "")
            stepinfo = step_elem.find("stepinfo")
            if stepinfo is None:
                continue

            dspno = (stepinfo.findtext("dspno") or "").strip()
            name = (stepinfo.findtext("name") or "").strip()
            steptime = (stepinfo.findtext("steptime") or "").strip()

            # Check if this is a section header like "***** PCB BREAKING *****"
            if name.startswith("***") and name.endswith("***"):
                current_section = name.strip("* ").strip()
                continue

            if not name and not dspno:
                continue

            # Extra items (JIG No, Torque, etc.)
            extra_items = [
                (itm.text or "").strip()
                for itm in stepinfo.findall("item")
                if itm.text and itm.text.strip()
            ]

            # Parts used
            parts_list = []
            useparts_elem = step_elem.find("useparts")
            if useparts_elem is not None:
                for up in useparts_elem.findall("usepart"):
                    elems = [
                        (el.text or "").strip()
                        for el in up.findall("element")
                        if el.text and el.text.strip()
                    ]
                    if elems:
                        parts_list.append(" | ".join(elems))

            # Detail notes
            detail_text = ""
            detail_elem = step_elem.find("detail")
            if detail_elem is not None:
                detail_texts = [t.strip() for t in detail_elem.itertext() if t and t.strip()]
                detail_text = " ".join(detail_texts)

            # Linked image in <play><playname> or <image>
            linked_images = []
            for tag_name in ["playname", "image"]:
                for node in step_elem.findall(f".//{tag_name}"):
                    if node.text and node.text.strip():
                        img_name = os.path.basename(node.text.strip()).lower()
                        if img_name in image_lookup and img_name != "picture.jpg":
                            linked_images.append(image_lookup[img_name])

            # Build structured summary text for AI & preview
            lines = []
            if current_section:
                lines.append(f"Section: {current_section}")
            if dspno:
                lines.append(f"Step Code (dspno): {dspno}")
            elif step_no:
                lines.append(f"Step No: {step_no}")
            lines.append(f"Operation / Work: {name}")
            if steptime:
                lines.append(f"Cycle Time: {steptime} sec")
            if extra_items:
                lines.append("Equipment / JIG / Spec: " + ", ".join(extra_items))
            if parts_list:
                lines.append("Parts Used:\n- " + "\n- ".join(parts_list))
            if detail_text:
                lines.append(f"Details: {detail_text}")

            code_prefix = dspno if dspno else f"Step {step_no}"
            sec_tag = f"[{current_section}] " if current_section else ""
            label = f"{code_prefix} — {sec_tag}{name}"

            # Avoid duplicate keys
            if label in steps_found:
                label = f"{label} (#{step_no})"

            steps_found[label] = {
                "step_no": int(step_no) if step_no.isdigit() else 0,
                "raw_text": "\n".join(lines),
                "images": linked_images,
            }
    except Exception as e:
        st.error(f"Error parsing awm_data XML: {e}")

    return steps_found

# --- Helper: Call Gemini API (Standard Free-Tier Gemini Developer API) ---
def generate_pfmea_from_gemini(api_key: str, step_text: str, image_obj=None):
    clean_key = api_key.strip()
    client = genai.Client(api_key=clean_key)

    prompt = """
    You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.
    Analyze the provided Assembly-Work Manager (AWM) E-SOP step information and/or screenshot.

    Extract:
    1. Process Step / Function: Include the Step code/number, Work description, Part Numbers/Names, JIG No, and Torque specs if shown.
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

    models_to_try = ["gemini-2.5-flash", "gemini-2.0-flash"]
    last_error = None

    for model_name in models_to_try:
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
            return pd.DataFrame(new_rows)
        except Exception as e:
            last_error = e
            continue

    st.error(f"Gemini API Error: {last_error}")
    return pd.DataFrame(columns=COLUMNS)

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
        help="Loaded automatically from Streamlit Secrets if configured, or paste your key here."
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

# TAB 1: ZIP Package Upload Mode
with tab_zip:
    uploaded_zip = st.file_uploader(
        "Upload your E-SOP ZIP file (e.g., ep163 esop.zip)",
        type=["zip"]
    )

    if uploaded_zip is not None:
        if st.button("📂 Load All Steps from ZIP", type="secondary"):
            temp_dir = tempfile.mkdtemp()
            st.session_state.temp_dir = temp_dir
            with zipfile.ZipFile(uploaded_zip, "r") as zf:
                zf.extractall(temp_dir)
            st.session_state.awm_steps = parse_awm_xml(temp_dir)
            if st.session_state.awm_steps:
                st.success(f"Loaded {len(st.session_state.awm_steps)} assembly steps from awm_data!")
            else:
                st.warning("Could not find awm_data XML steps inside that ZIP. Try Option 2 (Screenshot Upload).")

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
                st.caption("Step Diagram Preview:")
                selected_step_image = Image.open(step_info["images"][0])
                st.image(selected_step_image, use_container_width=True)
            else:
                st.info("No diagram linked to this step.")

        if st.button("⚡ Generate PFMEA for Selected Step", type="primary"):
            if not api_key:
                st.error("Please enter your Google Gemini API Key in the left sidebar or Streamlit Secrets.")
            else:
                with st.spinner(f"Analyzing {chosen_label}..."):
                    generated_df = generate_pfmea_from_gemini(api_key, selected_step_text, selected_step_image)
                    if not generated_df.empty:
                        if append_mode.startswith("Append"):
                            st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                        else:
                            st.session_state.pfmea_df = generated_df
                        st.success(f"Generated {len(generated_df)} PFMEA rows!")

# TAB 2: Screenshot Upload Mode
with tab_image:
    st.info("Tip: Press **Win + Shift + S** on your AWM screen, save the screenshot, and upload it below.")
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
                    generated_df = generate_pfmea_from_gemini(api_key, extra_notes, img_preview)
                    if not generated_df.empty:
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
