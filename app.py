import os
import re
import io
import json
import zipfile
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

if "zip_bytes" not in st.session_state:
    st.session_state.zip_bytes = None


def parse_awm_zip(zip_bytes: bytes):
    steps_found = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        all_names = zf.namelist()
        image_lookup = {}
        for name in all_names:
            base = os.path.basename(name).lower()
            if base.endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif")):
                image_lookup[base] = name

        awm_data_files = [
            n for n in all_names
            if os.path.basename(n).lower().startswith("awm_data")
            and n.lower().endswith((".html", ".htm", ".xml"))
        ]

        if not awm_data_files:
            return steps_found

        raw_xml = zf.read(awm_data_files[0]).decode("utf-8", errors="ignore")
        soup = BeautifulSoup(raw_xml, "xml")
        if not soup.find("step"):
            soup = BeautifulSoup(raw_xml, "html.parser")

        current_section = "General"
        seq_counter = 0

        for step_tag in soup.find_all("step"):
            step_no = step_tag.get("no", "")
            stepinfo = step_tag.find("stepinfo")
            dspno = ""
            name_text = ""
            extra_items = []

            if stepinfo:
                dsp_tag = stepinfo.find("dspno")
                name_tag = stepinfo.find("name")
                dspno = dsp_tag.get_text(strip=True) if dsp_tag else ""
                name_text = name_tag.get_text(strip=True) if name_tag else ""
                for it in stepinfo.find_all("item"):
                    val = it.get_text(strip=True)
                    if val:
                        extra_items.append(val)

            if name_text.startswith("*****") and name_text.endswith("*****"):
                current_section = name_text.strip("* ").strip()
                continue

            if not name_text and not dspno:
                continue

            parts_list = []
            for up in step_tag.find_all("usepart"):
                elems = [
                    e.get_text(strip=True)
                    for e in up.find_all("element")
                    if e.get_text(strip=True)
                ]
                if elems:
                    parts_list.append(" | ".join(elems))

            detail_tag = step_tag.find("detail")
            detail_text = detail_tag.get_text(" ", strip=True) if detail_tag else ""

            img_zip_paths = []
            for tag_name in ("playname", "image"):
                for t in step_tag.find_all(tag_name):
                    val = t.get_text(strip=True)
                    if val:
                        base_img = os.path.basename(val).lower()
                        if base_img in image_lookup and image_lookup[base_img] not in img_zip_paths:
                            img_zip_paths.append(image_lookup[base_img])

            seq_counter += 1
            step_code = dspno if dspno else f"Step {step_no}"
            label = f"{step_code} — [{current_section}] {name_text}"

            lines = [
                f"Section: {current_section}",
                f"Step Code (dspno): {step_code}",
                f"Operation / Work: {name_text}",
            ]
            if extra_items:
                lines.append("Additional Specs / JIG / Torque: " + " | ".join(extra_items))
            if parts_list:
                lines.append("Parts Used:\n" + "\n".join(f"- {p}" for p in parts_list))
            if detail_text:
                lines.append(f"Details / Notes: {detail_text}")

            steps_found[label] = {
                "seq": seq_counter,
                "raw_text": "\n".join(lines),
                "img_zip_paths": img_zip_paths,
            }

    return steps_found


def get_image_from_zip(zip_bytes: bytes, zip_path: str):
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        data = zf.read(zip_path)
        return Image.open(io.BytesIO(data))


def generate_pfmea_from_gemini(api_key: str, step_text: str, image_obj=None):
    clean_key = api_key.strip().strip('"').strip("'")
    client = genai.Client(api_key=clean_key)

    prompt = """
    You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English.
    Analyze the provided Assembly-Work Manager (AWM) E-SOP step information and/or diagram image.

    Extract and generate:
    1. Process Step / Function: Include the Step code, Operation/Work name, Part Numbers/Names, JIG No, and Torque specs if shown.
    2. Requirements: Exact assembly specs, quantities, and any callout instructions visible on the diagram or step notes.
    3. Generate 2 to 4 realistic, specific Potential Failure Modes for this exact step (e.g., missing part/chemical, wrong quantity, mis-positioning on jig, improper seating, router cut damage).
    4. Provide clear Potential Effects of Failure, Potential Causes of Failure, Prevention Controls, and Detection Controls in professional manufacturing English.

    Keep entries concise, practical, and directly tied to the parts, jigs, and instructions shown.
    """

    contents = [prompt]
    if step_text:
        contents.append(f"E-SOP Extracted Data:\n{step_text}")
    if image_obj is not None:
        contents.append(image_obj)

    models_to_try = [
        "gemini-3.8-flash",
        "gemini-3-flash-preview",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
    ]
    last_error = None
    response = None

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
            break
        except Exception as e:
            last_error = e
            continue

    if response is None:
        raise RuntimeError(str(last_error))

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


default_secret_key = ""
try:
    if "GEMINI_API_KEY" in st.secrets:
        default_secret_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "Google Gemini API Key",
        value=default_secret_key,
        type="password",
        help="Automatically loaded from Streamlit Secrets if configured.",
    )

    append_mode = st.radio(
        "Table Mode",
        [
            "Append to existing rows (Build full sheet)",
            "Replace table (Single step copy-paste)",
        ],
        index=0,
    )

    if st.button("🗑️ Clear All Table Rows"):
        st.session_state.pfmea_df = pd.DataFrame(columns=COLUMNS)
        st.rerun()

st.title("🏭 AWM E-SOP → PFMEA Generator (English)")

tab_zip, tab_image = st.tabs([
    "📦 Option 1: Upload E-SOP ZIP Package",
    "🖼️ Option 2: Upload AWM Screenshot",
])

with tab_zip:
    uploaded_zip = st.file_uploader(
        "Upload your zipped E-SOP folder (e.g., ep163 esop.zip)",
        type=["zip"],
    )
    if uploaded_zip is not None:
        if st.button("📂 Load All Steps from ZIP", type="secondary"):
            st.session_state.zip_bytes = uploaded_zip.getvalue()
            st.session_state.awm_steps = parse_awm_zip(st.session_state.zip_bytes)
            if st.session_state.awm_steps:
                st.success(f"Loaded {len(st.session_state.awm_steps)} steps from E-SOP!")
            else:
                st.warning("Could not find awm_data XML steps inside this ZIP. Try Option 2 (Screenshot Upload).")

    if st.session_state.awm_steps and st.session_state.zip_bytes:
        chosen_label = st.selectbox(
            "Select Process Step to Generate:",
            list(st.session_state.awm_steps.keys()),
        )
        step_info = st.session_state.awm_steps[chosen_label]
        selected_step_text = step_info["raw_text"]
        selected_step_image = None

        prev_col1, prev_col2 = st.columns([1, 1])
        with prev_col1:
            st.caption("Extracted Step Details:")
            st.text_area(
                "Step Content",
                value=selected_step_text,
                height=220,
                disabled=True,
                label_visibility="collapsed",
            )
        with prev_col2:
            if step_info["img_zip_paths"]:
                st.caption("Step Diagram Preview:")
                selected_step_image = get_image_from_zip(
                    st.session_state.zip_bytes,
                    step_info["img_zip_paths"][0],
                )
                st.image(selected_step_image, use_container_width=True)
            else:
                st.info("No diagram linked to this step.")

        if st.button("⚡ Generate PFMEA for Selected Step", type="primary"):
            if not api_key:
                st.error("Please enter your Google Gemini API Key in the left sidebar or Streamlit Secrets.")
            else:
                with st.spinner(f"Analyzing {chosen_label}..."):
                    try:
                        generated_df = generate_pfmea_from_gemini(
                            api_key,
                            selected_step_text,
                            selected_step_image,
                        )
                        if append_mode.startswith("Append"):
                            st.session_state.pfmea_df = pd.concat(
                                [st.session_state.pfmea_df, generated_df],
                                ignore_index=True,
                            )
                        else:
                            st.session_state.pfmea_df = generated_df
                        st.success(f"Generated {len(generated_df)} PFMEA rows!")
                    except Exception as err:
                        st.error(f"Gemini API Error: {err}")

with tab_image:
    st.info("Tip: Press Win + Shift + S on your AWM screen, save the screenshot, and upload it below.")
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
                    try:
                        generated_df = generate_pfmea_from_gemini(api_key, extra_notes, img_preview)
                        if append_mode.startswith("Append"):
                            st.session_state.pfmea_df = pd.concat(
                                [st.session_state.pfmea_df, generated_df],
                                ignore_index=True,
                            )
                        else:
                            st.session_state.pfmea_df = generated_df
                        st.success(f"Generated {len(generated_df)} PFMEA rows!")
                    except Exception as err:
                        st.error(f"Gemini API Error: {err}")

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
