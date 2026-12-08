import os
import re
import glob
import json
import io
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

st.set_page_config(page_title="AWM E-SOP to PFMEA Generator", layout="wide")


class PFMEARow(BaseModel):
    process_step: str = Field(
        description="Process Step / Function including step number, operation, JIG No, and Parts No"
    )
    requirements: str = Field(
        description="Critical product/process requirements and diagram callouts"
    )
    failure_mode: str = Field(
        description="Potential Failure Mode (what could go wrong at this step)"
    )
    failure_effect: str = Field(
        description="Potential Effects of Failure on the assembly or end customer"
    )
    failure_cause: str = Field(
        description="Potential Causes of Failure (operator error, machine/jig issue, material)"
    )
    prevention_controls: str = Field(
        description="Current Process Controls (Prevention) such as Pokayoke, WI, or jig design"
    )
    detection_controls: str = Field(
        description="Current Process Controls (Detection) such as visual check, sensor, or inspection"
    )


class PFMEAResponse(BaseModel):
    rows: list[PFMEARow]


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


def parse_awm_folder(folder_path: str):
    steps_found = {}
    if not os.path.exists(folder_path):
        return steps_found

    patterns = ["**/*.html", "**/*.htm", "**/*.xml"]
    files = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(folder_path, pat), recursive=True))

    for file_path in sorted(files):
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            soup = BeautifulSoup(content, "html.parser")
            text = soup.get_text(" | ", strip=True)

            fname = os.path.basename(file_path)
            step_match = re.search(r"(?:step|awm)[_\-\s]*0*(\d+)", fname, re.IGNORECASE)
            if not step_match:
                step_match = re.search(r"Step\s*[:\-]?\s*(\d+)", text, re.IGNORECASE)

            img_paths = []
            for img in soup.find_all("img"):
                src = img.get("src", "")
                if src:
                    full_img = os.path.normpath(os.path.join(os.path.dirname(file_path), src))
                    if os.path.exists(full_img):
                        img_paths.append(full_img)

            if step_match and len(text) > 20:
                step_num = int(step_match.group(1))
                label = f"Step {step_num:03d} ({fname})"
                steps_found[label] = {
                    "step_num": step_num,
                    "file_path": file_path,
                    "raw_text": text[:4000],
                    "images": img_paths,
                }
        except Exception:
            continue

    return dict(sorted(steps_found.items(), key=lambda x: x[1]["step_num"]))


def generate_pfmea_from_gemini(api_key: str, step_text: str, image_obj=None):
    client = genai.Client(api_key=api_key)

    prompt = """
    You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.
    Analyze the provided Assembly-Work Manager (AWM) E-SOP step information and/or screenshot.

    Extract:
    1. Process Step / Function: Include the Step number, Work description, Part Numbers/Names, JIG No, and Torque specs if shown.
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

    response = client.models.generate_content(
        model="gemini-2.5-flash",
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
        new_rows.append(
            {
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
            }
        )
    return pd.DataFrame(new_rows)


with st.sidebar:
    st.header("Settings")
    default_key = ""
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        default_key = ""

    api_key = st.text_input(
        "Google Gemini API Key",
        value=default_key,
        type="password",
        help="Get a free API key from Google AI Studio",
    )

    append_mode = st.radio(
        "Table Mode",
        ["Append to existing rows (Build full sheet)", "Replace table (Single step copy-paste)"],
        index=0,
    )

    if st.button("Clear All Table Rows"):
        st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)
        st.rerun()


st.title("AWM E-SOP to PFMEA Generator (English)")

tab_folder, tab_image = st.tabs(
    ["Option 1: Load Local AWM E-SOP Folder", "Option 2: Upload AWM Screenshot"]
)

selected_step_text = ""
selected_step_image = None

with tab_folder:
    col_path, col_btn = st.columns([4, 1])
    with col_path:
        folder_input = st.text_input(
            "Paste full path to your E-SOP folder (containing AWM_TOP.html)",
            placeholder=r"C:\Users\YourName\Desktop\ESOP_Folder",
        )
    with col_btn:
        st.write("")
        st.write("")
        if st.button("Load E-SOP", use_container_width=True):
            if folder_input:
                st.session_state.awm_steps = parse_awm_folder(folder_input.strip('"'))
                if st.session_state.awm_steps:
                    st.success(f"Loaded {len(st.session_state.awm_steps)} steps!")
                else:
                    st.warning(
                        "No individual step HTML files found inside that folder. Try Option 2 (Screenshot Upload) if steps load dynamically from a server."
                    )

    if st.session_state.awm_steps:
        chosen_label = st.selectbox(
            "Select Process Step to Generate:", list(st.session_state.awm_steps.keys())
        )
        step_info = st.session_state.awm_steps[chosen_label]
        selected_step_text = step_info["raw_text"]

        prev_col1, prev_col2 = st.columns([1, 1])
        with prev_col1:
            st.caption("Extracted Step Text:")
            st.text_area(
                "Step Content",
                value=selected_step_text,
                height=200,
                disabled=True,
                label_visibility="collapsed",
            )
        with prev_col2:
            if step_info["images"]:
                st.caption("Step Diagram Preview:")
                selected_step_image = Image.open(step_info["images"][0])
                st.image(selected_step_image, use_container_width=True)

        if st.button("Generate PFMEA for Selected Step", type="primary"):
            if not api_key:
                st.error("Please enter your Google Gemini API Key in the left sidebar first.")
            else:
                with st.spinner(f"Analyzing {chosen_label}..."):
                    generated_df = generate_pfmea_from_gemini(
                        api_key, selected_step_text, selected_step_image
                    )
                    if append_mode.startswith("Append"):
                        st.session_state.pfmea_df = pd.concat(
                            [st.session_state.pfmea_df, generated_df], ignore_index=True
                        )
                    else:
                        st.session_state.pfmea_df = generated_df
                    st.success(f"Generated {len(generated_df)} PFMEA rows!")

with tab_image:
    st.info(
        "Tip: Press Win + Shift + S on your AWM screen, save or upload the screenshot below, and click Generate."
    )
    uploaded_img = st.file_uploader(
        "Upload AWM Step Screenshot (.png, .jpg)", type=["png", "jpg", "jpeg"]
    )
    extra_notes = st.text_input(
        "Optional extra context (e.g., Step number or special requirement not visible in image)"
    )

    if uploaded_img:
        img_preview = Image.open(uploaded_img)
        st.image(img_preview, caption="Uploaded AWM Screen", width=650)

        if st.button("Generate PFMEA from Screenshot", type="primary"):
            if not api_key:
                st.error("Please enter your Google Gemini API Key in the left sidebar first.")
            else:
                with st.spinner("Reading AWM screen and drafting PFMEA rows..."):
                    generated_df = generate_pfmea_from_gemini(
                        api_key, extra_notes, img_preview
                    )
                    if append_mode.startswith("Append"):
                        st.session_state.pfmea_df = pd.concat(
                            [st.session_state.pfmea_df, generated_df], ignore_index=True
                        )
                    else:
                        st.session_state.pfmea_df = generated_df
                    st.success(f"Generated {len(generated_df)} PFMEA rows!")

st.divider()
st.subheader("Generated PFMEA Rows (Ready to Copy to Excel)")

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
                this.innerText = "Copied! Now press Ctrl+V in Excel";
                setTimeout(() => this.innerText = "Copy Rows for Excel (Ctrl+V)", 3000);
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
            ">Copy Rows for Excel (Ctrl+V)</button>
            """,
            height=50,
        )

    with col_dl:
        excel_out = io.BytesIO()
        with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
            export_clean.to_excel(writer, index=False, sheet_name="PFMEA")
        st.download_button(
            label="Download as Excel (.xlsx)",
            data=excel_out.getvalue(),
            file_name="PFMEA_Generated.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
