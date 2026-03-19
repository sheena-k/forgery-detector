import streamlit as st
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import os, io, json, datetime
from PIL import Image
from fpdf import FPDF

#Advanced Similarity Engine (DINOv2)
class SimilarityChecker:
    def __init__(self):
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14').to(self.device)
        self.model.eval()
        self.transform = T.Compose([
            T.Resize(256), T.CenterCrop(224), T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def get_score(self, img_a, img_b):
        tensors = torch.stack([self.transform(i.convert('RGB')) for i in [img_a, img_b]]).to(self.device)
        with torch.no_grad():
            features = self.model(tensors)
        return F.cosine_similarity(features[0:1], features[1:2]).item()

#Forensic Imports
from forgery_detector.forensics.ela import run_ela_analysis

# PDF Report Logic
class ForensicReport(FPDF):
    def header(self):
        self.set_font("helvetica", "B", 16)
        self.cell(0, 10, "Multi-Modal ID Fraud Report", align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(5)

def create_pdf(img, ela_map, integrity, sim_score):
    pdf = ForensicReport()
    pdf.add_page()
    pdf.set_font("helvetica", "B", 14)
    pdf.cell(0, 10, "Forensic Integrity Analysis Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    
    pdf.set_font("helvetica", "B", 12)
    pdf.cell(0, 10, f"Analysis Date: {datetime.datetime.now().strftime('%Y-%m-%d')}", new_x="LMARGIN", new_y="NEXT")
    
    # Color coding results in PDF
    pdf.set_text_color(200, 0, 0) if integrity < 70 else pdf.set_text_color(0, 128, 0)
    pdf.cell(0, 10, f"Pixel Integrity (ELA): {integrity}%", new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_text_color(200, 0, 0) if sim_score < 0.85 else pdf.set_text_color(0, 128, 0)
    pdf.cell(0, 10, f"Template Semantic Match: {sim_score*100:.1f}%", new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_text_color(0, 0, 0)
    pdf.ln(10)
    
    # Embed ELA Map
    img_mem = io.BytesIO()
    ela_map.save(img_mem, format="JPEG")
    img_mem.seek(0)
    pdf.image(img_mem, w=120)
    
    return bytes(pdf.output())

# Streamlit Dashboard Configuration
st.set_page_config(page_title="Forgery Detector", layout="wide")
st.title("Fraud Detection: ID Verification")

# Engine Initialization (MUST HAPPEN BEFORE SIDEBAR)
# We use st.cache_resource so the model doesn't reload on every click
@st.cache_resource
def load_similarity_engine():
    return SimilarityChecker()

sim_engine = load_similarity_engine()

# Sidebar Setup
TEMPLATE_PATH = "data/templates/passport_template.jpg"
with st.sidebar:
    st.header("System Status")
    if os.path.exists(TEMPLATE_PATH):
        st.success("Template Loaded")
    else:
        st.warning("Template Missing")
    
    st.info(f"Computing Device: {sim_engine.device}")

# Main App Logic
uploaded_file = st.file_uploader("Upload ID Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    
    with st.spinner("Analyzing document fingerprints..."):
        temp_path = "temp_proc.jpg"
        img.save(temp_path)
        
        # A. ELA Check
        ela_map, max_diff = run_ela_analysis(temp_path)
        integrity = max(0, 100 - int(max_diff))
        
        # B. Similarity Check
        sim_score = 0.0
        if os.path.exists(TEMPLATE_PATH):
            template_img = Image.open(TEMPLATE_PATH)
            sim_score = sim_engine.get_score(img, template_img)
        
        os.remove(temp_path)

    # 7. UI Presentation 
    st.markdown("### Forensic Examination")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Source ID")
        st.image(img, width="stretch")
        st.caption("Uploaded Document")
        
    with col2:
        st.subheader("ELA Map")
        st.image(ela_map, width="stretch")
        st.caption("Pixel Compression Analysis")
        
    with col3:
        st.subheader("Fraud Risk Report")
        st.metric("Integrity", f"{integrity}%")
        st.metric("Template Match", f"{sim_score*100:.1f}%")
        
        st.divider()
        if integrity < 70 or sim_score < 0.85:
            st.error("HIGH RISK: Potential tampering or layout mismatch.")
        else:
            st.success("LOW RISK: Document appears genuine.")
            
    st.divider()

    # Create the PDF bytes
    pdf_bytes = create_pdf(img, ela_map, integrity, sim_score)

    btn_col = st.columns(1)[0] 

    with btn_col:
        st.download_button(
            label="Download Forensic PDF Report", 
            data=pdf_bytes, 
            file_name="fraud_report.pdf", 
            mime="application/pdf"
        )