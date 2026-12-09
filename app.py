import os
import re
import io
import json
import time
import zipfile
import xml.etree.ElementTree as ET
import pandas as pd
import streamlit as st
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side

st.set_page_config(page_title="AWM E-SOP to PFMEA Generator", layout="wide")

PRIMARY_MODEL = "gemini-3.5-flash-lite"

# --- Pydantic Schemas ---
class PFMEARow(BaseModel):
    step_id: str = Field(description="Exact Step ID from the input, e.g., S0001")
    process_step: str = Field(description="Process Step / Function including step code, operation name, JIG No, and Parts No")
    requirements: str = Field(description="Critical product/process requirements, quantities, and diagram callouts")
    failure_mode: str = Field(description="Potential Failure Mode (what could go wrong at this step)")
    failure_effect: str = Field(description="Potential Effects of Failure on the assembly or end customer")
    failure_cause: str = Field(description="Potential Causes of Failure (operator error, machine/jig issue, material)")
    prevention_controls: str = Field(description="Current Process Controls (Prevention) such as Pokayoke, WI, or jig design")
    detection_controls: str = Field(description="Current Process Controls (Detection) such as visual check, sensor, or inspection")

class PFMEABatchResponse(BaseModel):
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

if "awm_steps" not in st.session_state:
    st.session_state.awm_steps = []
if "batch_excel_bytes" not in st.session_state:
    st.session_state.batch_excel_bytes = None
if "batch_summary" not in st.session_state:
    st.session_state.batch_summary = ""
if "single_df" not in st.session_state:
    st.session_state.single_df = pd.DataFrame(columns=COLUMNS)
if "step_idx" not in st.session_state:
    st.session_state.step_idx = 0

# --- Helper: Resize Image ---
def prepare_image_for_api(img: Image.Image, max_size: int = 1024) -> Image.Image:
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / float(max(w, h))
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return img

# --- Helper: Parse AWM ZIP XML (awm_data) ---
def parse_awm_zip(zip_bytes: bytes):
    steps_list = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        all_names = zf.namelist()
        image_lookup = {}
        for name in all_names:
            base = os.path.basename(name).lower()
            if base.endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif")):
                image_lookup[base] = name

        data_candidates = [
            n for n in all_names
            if "awm_data" in os.path.basename(n).lower() and not n.endswith("/")
        ]
        if not data_candidates:
            data_candidates = [
                n for n in all_names
                if n.lower().endswith((".xml", ".html", ".htm")) and not n.endswith("/")
            ]

        xml_bytes = None
        for cand in data_candidates:
            raw = zf.read(cand)
            if b"<workmanual" in raw or b"<step " in raw:
                xml_bytes = raw
                break

        if not xml_bytes:
            return steps_list

        xml_str = xml_bytes.decode("utf-8", errors="ignore")
        start_idx = xml_str.find("<workmanual")
        if start_idx != -1:
            xml_str = xml_str[start_idx:]

        root = ET.fromstring(xml_str)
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
                    val = (it.text or "").strip()
                    if val:
                        items.append(val)

            if name.startswith("*****") and name.endswith("*****"):
                current_section = name.strip("* ").strip()
                continue

            if not dspno and not name:
                continue

            parts = []
            for up in step_el.findall(".//usepart"):
                elems = [(e.text or "").strip() for e in up.findall("element") if (e.text or "").strip()]
                if elems:
                    if len(elems) >= 3:
                        parts.append(f"{elems[0]} ({elems[1]}, Qty: {elems[2]})")
                    else:
                        parts.append(" | ".join(elems))

            details = []
            for det in step_el.findall(".//detail"):
                txt = "".join(det.itertext()).strip()
                if txt:
                    details.append(txt)

            img_zip_path = None
            for pn in step_el.findall(".//playname"):
                fname = (pn.text or "").strip()
                if fname and fname.lower() in image_lookup:
                    img_zip_path = image_lookup[fname.lower()]
                    break

            step_code = dspno if dspno else f"Seq-{seq_no}"
            lines = [f"Step ID: {step_code} (Seq {seq_no})"]
            if current_section:
                lines.append(f"Process Section: {current_section}")
            if name:
                lines.append(f"Operation / Work: {name}")
            if items:
                lines.append("Extra Info / Jig / Torque: " + " | ".join(items))
            if parts:
                lines.append("Parts Used: " + "; ".join(parts))
            if details:
                lines.append("Work Details: " + " | ".join(details))

            sec_prefix = f"[{current_section}] " if current_section else ""
            label = f"{step_code} — {sec_prefix}{name}"
            steps_list.append({
                "step_code": step_code,
                "seq_no": seq_no,
                "section": current_section,
                "name": name,
                "label": label,
                "has_parts": len(parts) > 0,
                "raw_text": chr(10).join(lines),
                "img_zip_path": img_zip_path,
            })

    return steps_list

# --- Helper: Call Gemini API with Auto-Retry for 503/429 ---
def call_gemini_with_retry(api_key: str, contents: list, max_retries: int = 5):
    clean_key = api_key.strip()
    client = genai.Client(api_key=clean_key)

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=PRIMARY_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PFMEABatchResponse,
                    temperature=0.2,
                ),
            )
            return json.loads(response.text)
        except Exception as e:
            err_msg = str(e)
            is_transient = any(code in err_msg for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "500", "INTERNAL", "Deadline"))
            if is_transient and attempt < max_retries - 1:
                wait_sec = 4 * (2 ** attempt)
                time.sleep(wait_sec)
                continue
            raise RuntimeError(f"Gemini API Error: {err_msg}")

# --- Helper: Build Formatted Excel with Vertically Merged Step Cells ---
def build_merged_pfmea_excel(df: pd.DataFrame) -> bytes:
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

        total_rows = len(df)
        for r_idx in range(2, total_rows + 2):
            for c_idx in range(1, len(COLUMNS) + 1):
                c = ws.cell(row=r_idx, column=c_idx)
                c.alignment = Alignment(wrap_text=True, vertical="top", horizontal="left")
                c.border = cell_border

        # Vertically merge Process Step (Col 1) & Requirements (Col 2) across grouped failure modes
        if total_rows > 0:
            start_row = 2
            while start_row <= total_rows + 1:
                end_row = start_row
                while end_row + 1 <= total_rows + 1:
                    next_val = ws.cell(row=end_row + 1, column=1).value
                    if next_val is None or str(next_val).strip() == "":
                        end_row += 1
                    else:
                        break
                if end_row > start_row:
                    ws.merge_cells(start_row=start_row, start_column=1, end_row=end_row, end_column=1)
                    ws.merge_cells(start_row=start_row, start_column=2, end_row=end_row, end_column=2)
                start_row = end_row + 1

        col_widths = {
            "A": 38, "B": 34, "C": 30, "D": 28,
            "E": 11, "F": 14, "G": 32, "H": 12,
            "I": 34, "J": 34, "K": 11, "L": 10,
        }
        for col_letter, width in col_widths.items():
            ws.column_dimensions[col_letter].width = width

    return output.getvalue()

# --- API Key Resolution ---
secret_key = ""
try:
    if "GEMINI_API_KEY" in st.secrets:
        secret_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

with st.sidebar:
    st.header("⚙️ Settings")
    user_api_key = st.text_input(
        "Google Gemini API Key",
        value="",
        type="password",
        help="Leave blank if GEMINI_API_KEY is already set in Streamlit Secrets.",
    )
    active_api_key = user_api_key.strip() if user_api_key.strip() else secret_key.strip()
    if active_api_key:
        st.success("✅ API Key Ready")
    else:
        st.warning("⚠️ Enter your Gemini API Key")
    st.caption(f"Model: `{PRIMARY_MODEL}` (Auto-Retry Enabled)")

st.title("🏭 AWM E-SOP → PFMEA Generator (English)")

uploaded_zip = st.file_uploader("📦 Upload your E-SOP ZIP file (e.g., ep163 esop.zip)", type=["zip"])

if uploaded_zip is not None:
    zip_data = uploaded_zip.getvalue()
    if st.button("📂 Load All Steps from ZIP", type="primary"):
        with st.spinner("Extracting steps from awm_data..."):
            parsed = parse_awm_zip(zip_data)
            st.session_state.awm_steps = parsed
            st.session_state.step_idx = 0
            if parsed:
                st.success(f"Loaded {len(parsed)} assembly steps!")
            else:
                st.error("Could not find awm_data XML steps inside this ZIP.")

if st.session_state.awm_steps:
    steps = st.session_state.awm_steps
    total_steps = len(steps)

    st.divider()
    tab_batch, tab_single = st.tabs([
        "🚀 Batch Generate All Steps (Merged Excel Output)",
        "🔍 Single Step Mode (With CAD Diagram Vision)",
    ])

    # ==========================================
    # TAB 1: BATCH GENERATE WITH AUTO-RETRY & MERGED EXCEL
    # ==========================================
    with tab_batch:
        st.subheader("🚀 Batch Generate PFMEA to Merged Excel")
        col_s, col_e, col_opt = st.columns([1, 1, 2])
        with col_s:
            start_step = st.number_input("Start Step # (1-based)", min_value=1, max_value=total_steps, value=1)
        with col_e:
            end_step = st.number_input("End Step # (1-based)", min_value=1, max_value=total_steps, value=total_steps)
        with col_opt:
            st.write("")
            st.write("")
            skip_no_parts = st.checkbox("Skip transition/check steps without parts (faster & cleaner)", value=False)

        selected_slice = steps[int(start_step) - 1 : int(end_step)]
        if skip_no_parts:
            selected_slice = [s for s in selected_slice if s["has_parts"]]

        BATCH_SIZE = 10
        num_batches = (len(selected_slice) + BATCH_SIZE - 1) // BATCH_SIZE if selected_slice else 0
        est_total_sec = num_batches * 4
        est_mins, est_secs = divmod(est_total_sec, 60)
        est_str = f"{est_mins}m {est_secs}s" if est_mins > 0 else f"{est_secs}s"

        st.info(
            f"Ready to process **{len(selected_slice)} steps** in **{num_batches} batch(es)** "
            f"(Estimated time: **~{est_str}**). Built-in auto-retry handles server spikes automatically."
        )

        if st.button("⚡ Start Batch Generation", type="primary", disabled=(len(selected_slice) == 0)):
            if not active_api_key:
                st.error("Please configure your GEMINI_API_KEY in Secrets or the left sidebar first.")
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()
                all_formatted_rows = []
                t0 = time.time()
                stopped_error = None
                last_completed_step = ""

                for b_idx in range(num_batches):
                    chunk = selected_slice[b_idx * BATCH_SIZE : (b_idx + 1) * BATCH_SIZE]
                    first_code = chunk[0]["step_code"]
                    last_code = chunk[-1]["step_code"]

                    elapsed = time.time() - t0
                    if b_idx > 0:
                        avg_per_batch = elapsed / b_idx
                        rem_sec = int(avg_per_batch * (num_batches - b_idx))
                        r_m, r_s = divmod(rem_sec, 60)
                        eta_display = f"ETA: ~{r_m}m {r_s}s remaining" if r_m > 0 else f"ETA: ~{r_s}s remaining"
                    else:
                        eta_display = f"Est. total: ~{est_str}"

                    pct = int((b_idx / num_batches) * 100)
                    status_text.info(
                        f"⏳ Processing Batch {b_idx + 1}/{num_batches} ({first_code} to {last_code}) — **{pct}%** | {eta_display}"
                    )

                    steps_block = chr(10) + "---" + chr(10)
                    joined_steps = steps_block.join([s["raw_text"] for s in chunk])

                    batch_prompt = (
                        "You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English." + chr(10) +
                        "Analyze the following batch of Assembly-Work Manager (AWM) E-SOP steps." + chr(10) +
                        "For EACH step in the list, generate 2 to 3 realistic, specific Potential Failure Modes." + chr(10) +
                        "Rules:" + chr(10) +
                        "- Set step_id to the exact Step ID (e.g., S0001)." + chr(10) +
                        "- Set process_step to include the Step ID, Operation name, JIG No, and Part Numbers." + chr(10) +
                        "- Set requirements to exact assembly specs, quantities, and torque/work details." + chr(10) +
                        "- Keep failure_mode, failure_effect, failure_cause, prevention_controls, and detection_controls concise and practical in English." + chr(10) +
                        "- Do NOT skip any step in the provided batch." + chr(10) + chr(10) +
                        "E-SOP Batch Steps:" + chr(10) + joined_steps
                    )

                    try:
                        res_data = call_gemini_with_retry(active_api_key, [batch_prompt])
                        returned_rows = res_data.get("rows", [])

                        seen_step_ids = set()
                        for item in returned_rows:
                            sid = item.get("step_id", "").strip()
                            is_first_for_step = sid not in seen_step_ids
                            if sid:
                                seen_step_ids.add(sid)

                            all_formatted_rows.append({
                                "Process Step / Function": item["process_step"] if is_first_for_step else "",
                                "Requirements": item["requirements"] if is_first_for_step else "",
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
                        last_completed_step = last_code
                    except Exception as e:
                        stopped_error = f"Stopped at Batch {b_idx + 1} ({first_code}–{last_code}): {e}"
                        break

                    progress_bar.progress(int(((b_idx + 1) / num_batches) * 100))

                total_elapsed = int(time.time() - t0)
                em, es = divmod(total_elapsed, 60)
                elapsed_str = f"{em}m {es}s" if em > 0 else f"{es}s"

                if all_formatted_rows:
                    out_df = pd.DataFrame(all_formatted_rows, columns=COLUMNS)
                    st.session_state.batch_excel_bytes = build_merged_pfmea_excel(out_df)

                if stopped_error:
                    status_text.error(stopped_error)
                    if all_formatted_rows:
                        st.session_state.batch_summary = (
                            f"Partial Excel Saved! ({len(all_formatted_rows)} rows generated up to {last_completed_step} in {elapsed_str})."
                        )
                else:
                    status_text.success(f"✅ Completed all {len(selected_slice)} steps in {elapsed_str}!")
                    st.session_state.batch_summary = (
                        f"Excel File Ready! ({len(all_formatted_rows)} failure mode rows generated in {elapsed_str}; "
                        f"Process Step & Requirements cells merged per step)."
                    )

        if st.session_state.batch_excel_bytes is not None:
            col_msg, col_dl = st.columns([2, 1])
            with col_msg:
                st.success(st.session_state.batch_summary)
            with col_dl:
                st.download_button(
                    label="⬇️ Download Batch PFMEA (.xlsx)",
                    data=st.session_state.batch_excel_bytes,
                    file_name="PFMEA_Batch_Merged.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True,
                )

    # ==========================================
    # TAB 2: SINGLE STEP WITH CAD DIAGRAM VISION
    # ==========================================
    with tab_single:
        st.subheader("🔍 Single Step Inspection (Includes CAD Diagram Vision)")
        step_labels = [s["label"] for s in steps]

        nav1, nav2, nav3 = st.columns([1, 4, 1])
        with nav1:
            if st.button("⬅️ Previous", use_container_width=True):
                st.session_state.step_idx = max(0, st.session_state.step_idx - 1)
                st.rerun()
        with nav3:
            if st.button("Next ➡️", use_container_width=True):
                st.session_state.step_idx = min(total_steps - 1, st.session_state.step_idx + 1)
                st.rerun()
        with nav2:
            chosen_label = st.selectbox(
                "Select Step:",
                step_labels,
                index=st.session_state.step_idx,
                label_visibility="collapsed",
            )
            st.session_state.step_idx = step_labels.index(chosen_label)

        current_step = steps[st.session_state.step_idx]
        c_txt, c_img = st.columns([1, 1])
        with c_txt:
            st.caption("Extracted Step Details:")
            st.text_area("Step Info", value=current_step["raw_text"], height=210, disabled=True, label_visibility="collapsed")
        with c_img:
            step_pil = None
            if current_step["img_zip_path"] and uploaded_zip is not None:
                with zipfile.ZipFile(io.BytesIO(uploaded_zip.getvalue()), "r") as zf:
                    step_pil = Image.open(io.BytesIO(zf.read(current_step["img_zip_path"])))
                    st.caption(f"Diagram: {os.path.basename(current_step['img_zip_path'])}")
                    st.image(step_pil, use_container_width=True)

        text_only = st.checkbox("⚡ Fast Text-Only Mode (skip CAD image)", value=False)

        if st.button("⚡ Generate This Step Only", type="primary"):
            if not active_api_key:
                st.error("Please configure your GEMINI_API_KEY first.")
            else:
                with st.spinner(f"Generating {current_step['step_code']}..."):
                    single_prompt = (
                        "You are a senior Manufacturing & Quality Process Engineer creating a Process FMEA (PFMEA) in English." + chr(10) +
                        "Analyze this single Assembly-Work Manager (AWM) E-SOP step and its CAD diagram (if attached)." + chr(10) +
                        "Generate 2 to 4 specific Potential Failure Modes in English." + chr(10) +
                        "E-SOP Step:" + chr(10) + current_step["raw_text"]
                    )
                    contents = [single_prompt]
                    if step_pil is not None and not text_only:
                        contents.append(prepare_image_for_api(step_pil))

                    try:
                        res_data = call_gemini_with_retry(active_api_key, contents)
                        new_rows = []
                        for idx, item in enumerate(res_data.get("rows", [])):
                            new_rows.append({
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
                        st.session_state.single_df = pd.concat(
                            [st.session_state.single_df, pd.DataFrame(new_rows, columns=COLUMNS)],
                            ignore_index=True,
                        )
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

        if not st.session_state.single_df.empty:
            st.dataframe(st.session_state.single_df, use_container_width=True)
            col_dl_s, col_clr_s = st.columns([2, 1])
            with col_dl_s:
                st.download_button(
                    label="⬇️ Download Single-Step PFMEA (.xlsx)",
                    data=build_merged_pfmea_excel(st.session_state.single_df),
                    file_name="PFMEA_Single_Steps_Merged.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
            with col_clr_s:
                if st.button("🗑️ Clear Single-Step Rows", use_container_width=True):
                    st.session_state.single_df = pd.DataFrame(columns=COLUMNS)
                    st.rerun()
