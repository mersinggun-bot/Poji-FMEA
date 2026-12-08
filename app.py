import os
import re
import io
import json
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

if "zip_bytes" not in st.session_state:
    st.session_state.zip_bytes = None

# --- Helper: Parse Uploaded AWM E-SOP ZIP using built-in ElementTree ---
def parse_awm_zip(zip_bytes: bytes):
    steps_found = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        all_names = zf.namelist()

        # Index all images inside the ZIP by lowercase filename
        image_lookup = {}
        for name in all_names:
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif")):
                base = os.path.basename(name).lower()
                image_lookup[base] = name

        # Locate awm_data XML/HTML file
        awm_data_file = None
        for name in all_names:
            base = os.path.basename(name).lower()
            if base.startswith("awm_data"):
                awm_data_file = name
                break

        if not awm_data_file:
            return steps_found

        raw_xml = zf.read(awm_data_file).decode("utf-8", errors="ignore")
        # Strip invalid XML control chars if any
        raw_xml = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", raw_xml)
        root = ET.fromstring(raw_xml)

        current_section = "GENERAL"
        order_idx = 0

        for step in root.findall(".//step"):
            step_no = step.attrib.get("no", "")
            stepinfo = step.find("stepinfo")
            if stepinfo is None:
                continue

            dspno_el = stepinfo.find("dspno")
            name_el = stepinfo.find("name")
            dspno = (dspno_el.text or "").strip() if dspno_el is not None else ""
            name = (name_el.text or "").strip() if name_el is not None else ""

            # Detect section headers like ***** PCB BREAKING *****
            if name.startswith("*****") and name.endswith("*****"):
                current_section = name.strip("* ").strip()
                continue

            if not name and not dspno:
                continue

            # Extract extra <item> fields (e.g., JIG No, Torque, Notes)
            extra_items = []
            for idx, item_el in enumerate(stepinfo.findall("item"), start=1):
                txt = (item_el.text or "").strip()
                if txt:
                    extra_items.append(f"Item {idx}: {txt}")

            # Extract <useparts>
            parts_list = []
            for up in step.findall(".//usepart"):
                els = [(e.text or "").strip() for e in up.findall("element") if (e.text or "").strip()]
                if els:
                    parts_list.append(" | ".join(els))

            # Extract <detail> text if present
            detail_texts = []
            detail_el = step.find("detail")
            if detail_el is not None:
                raw_detail = "".join(detail_el.itertext()).strip()
                if raw_detail:
                    detail_texts.append(raw_detail)

            # Find associated image from <playname> or <image>
            matched_img_bytes = None
            matched_img_name = None
            for tag_name in ["playname", "image"]:
                for el in step.findall(f".//{tag_name}"):
                    val = (el.text or "").strip()
                    if val and val.lower() in image_lookup:
                        zip_img_path = image_lookup[val.lower()]
                        matched_img_bytes = zf.read(zip_img_path)
                        matched_img_name = val
                        break
                if matched_img_bytes:
                    break

            # Build structured step summary
            lines = [
                f"Section: {current_section}",
                f"Step Code (dspno): {dspno or f'Step {step_no}'}",
                f"Operation / Work: {name}",
            ]
            if extra_items:
                lines.append("Additional Specs:\n" + "\n".join(f"- {i}" for i in extra_items))
            if parts_list:
                lines.append("Parts Used:\n" + "\n".join(f"- {p}" for p in parts_list))
            if detail_texts:
                lines.append("Details:\n" + "\n".join(detail_texts))

            code_prefix = dspno if dspno else f"Seq {step_no}"
            label = f"{code_prefix} — [{current_section}] {name}"
            if label in steps_found:
                label = f"{label} (#{step_no})"

            order_idx += 1
            steps_found[label] = {
                "order": order_idx,
                "raw_text": "\n".join(lines),
                "image_bytes": matched_img_bytes,
                "image_name": matched_img_name,
            }

    return steps_found

# --- Helper: Call Gemini API (Free-tier AI Studio endpoint with model fallback) ---
def generate_pfmea_from_gemini(api_key: str, step_text: str, image_obj=None):
    clean_key = api_key.strip().strip('"').strip("'")
    client = genai.Client(api_key=clean_key)

    prompt = """
    You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.
    Analyze the provided Assembly-Work Manager (AWM) E-SOP step information and/or diagram image.
    
    Extract:
    1. Process Step / Function: Include the Step code (e.g., S0001), Section, Work description, Part Numbers/Names, JIG No, and Torque specs if shown.
    2. Requirements: Exact assembly specs, quantities, and any callout instructions (e.g., yellow callout boxes on CAD diagrams).
    3. Generate 2 to 4 realistic, specific Potential Failure Modes for this exact step (e.g., missing part/chemical, wrong quantity, mis-positioning on jig, improper seating, router cut damage).
    4. Provide clear Potential Effects of Failure, Potential Causes of Failure, Prevention Controls, and Detection Controls in professional manufacturing English.
    
    Keep entries concise, practical, and directly tied to the parts, jigs, and instructions shown.
    """

    contents = [prompt]
    if step_text:
        contents.append(f"E-SOP Extracted Data:\n{step_text}")
    if image_obj is not None:
        contents.append(image_obj)

    models_to_try = ["gemini-3.8-flash", "gemini-3-flash-preview", "gemini-2.5-flash", "gemini-2.5-pro"]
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

    raise RuntimeError(f"Gemini API Error: {last_error}")

# --- Sidebar: API Key & Mode Settings ---
with st.sidebar:
    st.header("⚙️ Settings")
    default_key = ""
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        default_key = ""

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

# TAB 1: E-SOP ZIP Upload Mode
with tab_zip:
    uploaded_zip = st.file_uploader("Upload your E-SOP .zip package (e.g., ep163 esop.zip)", type=["zip"])
    if uploaded_zip is not None:
        raw_bytes = uploaded_zip.getvalue()
        if st.session_state.zip_bytes != raw_bytes:
            st.session_state.zip_bytes = raw_bytes
            with st.spinner("Parsing awm_data XML and indexing diagrams..."):
                st.session_state.awm_steps = parse_awm_zip(raw_bytes)

        if st.session_state.awm_steps:
            st.success(f"Loaded {len(st.session_state.awm_steps)} assembly steps from E-SOP!")
            chosen_label = st.selectbox("Select Process Step to Generate:", list(st.session_state.awm_steps.keys()))
            step_info = st.session_state.awm_steps[chosen_label]
            selected_step_text = step_info["raw_text"]
            selected_step_image = None

            prev_col1, prev_col2 = st.columns([1, 1])
            with prev_col1:
                st.caption("Extracted Step Details:")
                st.text_area("Step Content", value=selected_step_text, height=220, disabled=True, label_visibility="collapsed")
            with prev_col2:
                if step_info["image_bytes"]:
                    st.caption(f"Step Diagram ({step_info['image_name']}):")
                    selected_step_image = Image.open(io.BytesIO(step_info["image_bytes"]))
                    st.image(selected_step_image, use_container_width=True)
                else:
                    st.info("No diagram linked to this step.")

            if st.button("⚡ Generate PFMEA for Selected Step", type="primary"):
                if not api_key:
                    st.error("Please enter your Google Gemini API Key in the left sidebar or Streamlit Secrets first.")
                else:
                    with st.spinner(f"Analyzing {chosen_label}..."):
                        try:
                            generated_df = generate_pfmea_from_gemini(api_key, selected_step_text, selected_step_image)
                            if append_mode.startswith("Append"):
                                st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                            else:
                                st.session_state.pfmea_df = generated_df
                            st.success(f"Generated {len(generated_df)} PFMEA rows!")
                        except Exception as err:
                            st.error(str(err))
        else:
            st.warning("Could not find awm_data XML inside the uploaded ZIP. Please check the ZIP structure or use Option 2 (Screenshot).")

# TAB 2: Screenshot Upload Mode
with tab_image:
    st.info("Tip: Press **Win + Shift + S** on your AWM screen, save the screenshot, and upload it below.")
    uploaded_img = st.file_uploader("Upload AWM Step Screenshot (.png, .jpg)", type=["png", "jpg", "jpeg"])
    extra_notes = st.text_input("Optional extra context (e.g., Step code or special requirement not visible in image)")

    if uploaded_img:
        img_preview = Image.open(uploaded_img)
        st.image(img_preview, caption="Uploaded AWM Screen", width=650)

        if st.button("⚡ Generate PFMEA from Screenshot", type="primary"):
            if not api_key:
                st.error("Please enter your Google Gemini API Key in the left sidebar or Streamlit Secrets first.")
            else:
                with st.spinner("Reading AWM screen and drafting PFMEA rows..."):
                    try:
                        generated_df = generate_pfmea_from_gemini(api_key, extra_notes, img_preview)
                        if append_mode.startswith("Append"):
                            st.session_state.pfmea_df = pd.concat([st.session_state.pfmea_df, generated_df], ignore_index=True)
                        else:
                            st.session_state.pfmea_df = generated_df
                        st.success(f"Generated {len(generated_df)} PFMEA rows!")
                    except Exception as err:
                        st.error(str(err))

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
