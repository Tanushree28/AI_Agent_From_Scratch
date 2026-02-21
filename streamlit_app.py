# streamlit_app.py
import os, json, textwrap, datetime
import streamlit as st
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from fpdf import FPDF

from app.agent import run_research, generate_social_post

st.set_page_config(page_title="Council of Experts", page_icon="🏛️", layout="wide")
st.title("🏛️ The Council of Experts")

# Sidebar for style and settings
with st.sidebar:
    style = st.selectbox("Report Style", ["explainer", "news", "pros & cons", "timeline"])
    safe = st.toggle("Safe mode", value=True)
    st.markdown("---")
    st.caption("Powered by LangChain & DuckDuckGo")

# --- session state for the input so preset buttons can populate it ---
if "query_input" not in st.session_state:
    st.session_state.query_input = ""

def set_preset(val: str):
    st.session_state.query_text = val

query = st.text_input(
    "What can I help you research?",
    value=st.session_state.query_input,
    key="query_text",
    placeholder="e.g., impact of CRISPR in agriculture",
)

preset_cols = st.columns(4)
presets = [
    "Quantum Computing",
    "AI in 2025",
    "Remote Work",
    "Web3 Timeline",
]
for i, p in enumerate(presets):
    preset_cols[i].button(p, on_click=set_preset, args=(p,))

# ✅ HF token check
hf_token = (
    os.getenv("HUGGINGFACEHUB_API_TOKEN")
    or os.getenv("HF_TOKEN")
    or st.secrets.get("HUGGINGFACEHUB_API_TOKEN", None)
    or st.secrets.get("HF_TOKEN", None)
)

if not hf_token:
    st.warning("No Hugging Face token found. Add HUGGINGFACEHUB_API_TOKEN to .env or Streamlit Secrets.")

with st.form("run_form", clear_on_submit=False):
    submitted = st.form_submit_button("Run")
    user_query_clean = query.strip()

# Custom CSS for a "premium" look
st.markdown("""
<style>
    /* Global Styles */
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161b22 100%);
        color: #e6edf3;
        font-family: 'Inter', sans-serif;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 700 !important;
        color: #ffffff !important;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #238636 0%, #2ea043 100%);
        color: white;
        border: none;
        padding: 0.6rem 1.2rem;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    
    /* Cards/Containers */
    .stExpander, .stCode, div[data-testid="stForm"] {
        background-color: #161b22 !important;
        border: 1px solid #30363d !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05) !important;
    }
    
    /* Inputs */
    .stTextInput>div>div>input {
        background-color: #0d1117 !important;
        color: #c9d1d9 !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
    }
    
    /* Custom Classes */
    .highlight-card {
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #30363d;
        background: #161b22;
        margin-bottom: 1rem;
    }
    .council-title {
        font-size: 24px !important;
        color: #ffffff !important;
        border-bottom: 2px solid #30363d !important;
        margin-bottom: 1.5rem !important;
        padding-bottom: 0.5rem !important;
    }

    /* LLM Output Headers (Personas) */
    .highlight-card h1, .highlight-card h2, .highlight-card h3 {
        font-size: 18px !important;
        color: #58a6ff !important;
        margin-top: 1.2rem !important;
        margin-bottom: 0.6rem !important;
        border-bottom: 1px solid #30363d;
        padding-bottom: 0.3rem;
    }
    
    /* LLM Output Subheaders */
    .highlight-card h4, .highlight-card h5, .highlight-card h6 {
        font-size: 15px !important;
        color: #e6edf3 !important;
        margin-top: 0.8rem !important;
        margin-bottom: 0.4rem !important;
    }
    
    /* Document Sentences */
    .highlight-card p, .highlight-card li {
        font-size: 13px !important;
        line-height: 1.6 !important;
        color: #c9d1d9 !important;
        margin-bottom: 0.8rem !important;
    }
</style>
""", unsafe_allow_html=True)

if submitted and user_query_clean:
    user_q = f"[style={style}; safe={str(safe).lower()}] {user_query_clean}"
    st_callback = StreamlitCallbackHandler(st.container())
    with st.spinner("Researching..."):
        # Run research and save to session state
        st.session_state.result = run_research(user_q, mode="council", callbacks=[st_callback])

if "result" in st.session_state:
    result = st.session_state.result
    
    st.markdown("---")
    
    # Summary Section
    with st.container():
        st.markdown('<div class="highlight-card">', unsafe_allow_html=True)
        header_text = "🏛️ Council Debate"
        st.markdown(f'<h2 class="council-title">{header_text}</h2>', unsafe_allow_html=True)
        st.markdown(result.get("summary", ""), unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Key Insights & Sources
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="highlight-card">', unsafe_allow_html=True)
        st.markdown('<h3>🔍 Why These Sources?</h3>', unsafe_allow_html=True)
        yt = result.get("why_these_sources", []) or []
        for b in yt:
            st.markdown(f"• {b}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="highlight-card">', unsafe_allow_html=True)
        st.markdown('<h3>📚 Top Sources</h3>', unsafe_allow_html=True)
        srcs = result.get("sources", []) or []
        if not srcs:
            st.info("No sources returned.")
        else:
            for i, s in enumerate(srcs, start=1):
                st.markdown(f"{i}. [{s}]({s})")
        st.markdown('</div>', unsafe_allow_html=True)

    fn = result.get("freshness_notes", "") or ""
    if fn:
        st.info(f"📅 **Freshness**: {fn}")
    
    st.caption("Tools used: " + (", ".join(result.get("tools_used", [])) or "—"))
    
    # Content Repurposing Section
    st.markdown("---")
    st.subheader("🚀 Content Repurposing")
    
    tab_linkedin, tab_twitter = st.tabs(["LinkedIn Post", "Twitter Thread"])
    
    with tab_linkedin:
        if st.button("Generate LinkedIn Post", key="btn_li"):
            with st.spinner("Drafting viral post..."):
                post = generate_social_post(result, platform="linkedin")
                st.code(post, language="markdown")

    with tab_twitter:
        if st.button("Generate Twitter Thread", key="btn_tw"):
            with st.spinner("Drafting thread..."):
                thread = generate_social_post(result, platform="twitter")
                st.code(thread, language="markdown")

    st.markdown("---")
    st.subheader("📂 Download Reports")
    col_dl1, col_dl2, col_dl3 = st.columns(3)
    
    json_bytes = json.dumps(result, indent=2).encode("utf-8")
    col_dl1.download_button(
        "Download JSON",
        data=json_bytes,
        file_name="research.json",
        mime="application/json",
    )

    md = f"# {result.get('topic','Research')}\n\n" + textwrap.dedent(f"""
    **Style:** {result.get('style','explainer')}

    ## Summary
    {result.get('summary','')}

    ## Why these sources?
    {chr(10).join([f"- {b}" for b in yt])}

    ## Sources
    {chr(10).join([f"- {s}" for s in srcs])}

    ## Freshness notes
    {fn}
    """)
    col_dl2.download_button(
        "Download Markdown",
        data=md.encode("utf-8"),
        file_name="research.md",
        mime="text/markdown",
    )
    
    # PDF Generation
    class PDF(FPDF):
        def header(self):
            self.set_font('Arial', 'B', 12)
            self.cell(0, 10, 'Deep Research Report', 0, 1, 'C')

        def footer(self):
            self.set_y(-15)
            self.set_font('Arial', 'I', 8)
            self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def create_pdf(data):
        pdf = PDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        
        # Title
        pdf.set_font("Arial", "B", 16)
        # simplistic clean for unicode
        topic = data.get("topic", "Research Report").encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 10, topic)
        pdf.ln(5)
        
        # Summary
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Executive Summary", 0, 1)
        pdf.set_font("Arial", size=11)
        summary_text = data.get("summary", "").encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 7, summary_text)
        pdf.ln(5)
        
        # Sources
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Key Sources", 0, 1)
        pdf.set_font("Arial", size=10)
        for s in data.get("sources", []):
            pdf.cell(0, 7, s.encode('latin-1', 'replace').decode('latin-1'), 0, 1)
            
        return pdf.output(dest="S").encode("latin-1")

    # Generate PDF eagerly
    try:
        pdf_bytes = create_pdf(result)
        col_dl3.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name="research_report.pdf",
            mime="application/pdf",
        )
    except Exception as e:
        col_dl3.error(f"PDF Error: {e}")

    with st.expander("Show raw JSON"):
        st.code(json.dumps(result, indent=2), language="json")

st.markdown("---")
st.caption("Built with LangChain + HF • Streamlit demo for portfolio")
