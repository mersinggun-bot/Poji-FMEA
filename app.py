import os
import re
import json
import io
import zipfile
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

if "zip_images" not in st.session_state:
    st.session_state.zip_images = {}

# --- Helper: Parse AWM XML Data Inside Uploaded E-SOP ZIP ---
def parse_awm_zip(uploaded_zip):
    steps_found = {}
    images_map = {}

    with zipfile.ZipFile(uploaded_zip, "r") as z:
        all_names = z.namelist()

        # 1. Cache all images inside the ZIP by lowercase filename for fast lookup
        for name in all_names:
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp")):
                base = os.path.basename(name).lower()
                images_map[base] = z.read(name)

        # 2. Locate awm_data XML/HTML file inside template/data
        data_candidates = [
            n for n in all_names
            if os.path.basename(n).lower().startswith("awm_data")
            and not n.endswith("/")
        ]

        if not data_candidates:
            return steps_found, images_map

        raw_bytes = z.read(data_candidates[0])
        xml_text = raw_bytes.decode("utf-8", errors="ignore")

        # Parse XML <workmanual> structure
        root = ET.fromstring(xml_text)
        current_section = ""

        for step_el in root.findall(".//step"):
            step_no = step_el.get("no", "")
            stepinfo = step_el.find("stepinfo")
            if stepinfo is None:
                continue

            dspno = (stepinfo.findtext("dspno") or "").strip()
            name = (stepinfo.findtext("name") or "").strip()
            steptime = (stepinfo.findtext("steptime") or "").strip()

            # Track section headers like "***** PCB BREAKING *****"
            if name.startswith("*****") and name.endswith("*****"):
                current_section = name.strip("* ").strip()
                continue

            if not name and not dspno:
                continue

            # Collect any extra <item> fields (e.g., JIG No, Torque, Work notes)
            items = [
                (it.text or "").strip()
                for it in stepinfo.findall("item")
                if it.text and it.text.strip()
            ]

            # Collect parts from <useparts>
            parts_list = []
            for up in step_el.findall(".//usepart"):
                els = [
                    (e.text or "").strip()
                    for e in up.findall("element")
                    if e.text and e.text.strip()
                ]
                if els:
                    parts_list.append(" | ".join(els))

            # Collect linked image filenames from <playname> or <image>
            linked_imgs = []
            for pn in step_el.findall(".//playname"):
                if pn.text and pn.text.strip():
                    linked_imgs.append(os.path.basename(pn.text.strip()).lower())
            for im in step_el.findall(".//image"):
                if im.text and im.text.strip():
                    linked_imgs.append(os.path.basename(im.text.strip()).lower())

            # Build readable summary text for AI & preview
            lines = []
            if current_section:
                lines.append(f"Section: {current_section}")
            if dspno:
                lines.append(f"Step Code (dspno): {dspno}")
            if step_no:
                lines.append(f"Sequence No: {step_no}")
            lines.append(f"Operation / Work: {name}")
            if steptime:
                lines.append(f"Standard Time: {steptime}")
            if items:
                lines.append("Additional Info / JIG / Torque: " + " | ".join(items))
            if parts_list:
                lines.append("Parts Used:
- " + "
- ".join(parts_list))

            step_summary = "
".join(lines)
            code_prefix = dspno if dspno else f"Seq {step_no}"
            section_tag = f"[{current_section}] " if current_section else ""
            label = f"{code_prefix} — {section_tag}{name}"

            # Ensure unique dropdown keys if duplicate names exist
            if label in steps_found:
                label = f"{label} (Seq {step_no})"

            steps_found[label] = {
                "summary": step_summary,
                "images": linked_imgs,
            }

    return steps_found, images_map

# --- Helper: Call Google AI Studio Gemini API (Free Tier Compatible) ---
def generate_pfmea_from_gemini(api_key: str, step_text: str, image_obj=None):
    clean_key = api_key.strip()
    # Explicitly use standard Gemini Developer API (vertexai=False) so Google AI Studio Free Tier keys work without billing
    client = genai.Client(api_key=clean_key, vertexai=False)

    prompt = """
    You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.
    Analyze the provided Assembly-Work Manager (AWM) E-SOP step information and/or diagram image.

    Extract:
    1. Process Step / Function: Include the Step code (e.g., S0001), Section, Operation/Work description, Part Numbers/Names, JIG No, and Torque specs if shown.
    2. Requirements: Exact assembly specs, quantities, and any callout instructions visible on the diagram.
    3. Generate 2 to 4 realistic, specific Potential Failure Modes for this exact step (e.g., wrong program/jig, missing part/chemical, wrong quantity, mis-positioning, improper seating, damage to PCB/component).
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
            return pd.DataFrame(new_rows), None
        except Exception as e:
            last_error = str(e)
            continue

    return pd.DataFrame(), last_error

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
        help="Automatically loads from Streamlit Secrets if configured."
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

# TAB 1: E-SOP ZIP Package Mode (Parses awm_data XML + awm_image)
with tab_zip:
    uploaded_zip = st.file_uploader("Upload your E-SOP ZIP file (e.g., ep163 esop.zip)", type=["zip"])
    if uploaded_zip is not None:
        if st.button("📂 Load All Steps from ZIP"):
            with st.spinner("Parsing awm_data XML and indexing step diagrams..."):
                try:
                    steps_dict, imgs_dict = parse_awm_zip(uploaded_zip)
                    st.session_state.awm_steps = steps_dict
                    st.session_state.zip_images = imgs_dict
                    if steps_dict:
                        st.success(f"Loaded {len(steps_dict)} process steps and {len(imgs_dict)} images!")
                    else:
                        st.warning("Could not find awm_data XML inside this ZIP. Try Option 2 (Screenshot Upload).")
                except Exception as e:
                    st.error(f"Error reading ZIP: {e}")

    if st.session_state.awm_steps:
        chosen_label = st.selectbox("Select Process Step to Generate:", list(st.session_state.awm_steps.keys()))
        step_info = st.session_state.awm_steps[chosen_label]
        selected_step_text = step_info["summary"]
        selected_step_image = None

        prev_col1, prev_col2 = st.columns([1, 1])
        with prev_col1:
            st.caption("Extracted Step Details:")
            st.text_area("Step Content", value=selected_step_text, height=220, disabled=True, label_visibility="collapsed")
        with prev_col2:
            matched_img_bytes = None
            for img_name in step_info["images"]:
                if img_name in st.session_state.zip_images:
                    matched_img_bytes = st.session_state.zip_images[img_name]
                    break

            if matched_img_bytes:
                st.caption("Linked Step Diagram:")
                selected_step_image = Image.open(io.BytesIO(matched_img_bytes))
                st.image(selected_step_image, use_container_width=True)
            else:
                st.info("No diagram linked to this step.")

        if st.button("⚡ Generate PFMEA for Selected Step", type="primary"):
            if not api_key:
                st.error("Please enter your Google Gemini API Key in the left sidebar or Streamlit Secrets.")
            else:
                with st.spinner(f"Analyzing {chosen_label}..."):
                    generated_df, err = generate_pfmea_from_gemini(api_key, selected_step_text, selected_step_image)
                    if err:
                        st.error(f"Gemini API Error: {err}")
                    elif not generated_df.empty:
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
                    generated_df, err = generate_pfmea_from_gemini(api_key, extra_notes, img_preview)
                    if err:
                        st.error(f"Gemini API Error: {err}")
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
