import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from utils import get_svg, load_custom_css, load_models, compute_persona_mapping, generate_graph_inference

# =====================================================
# PAGE CONFIG & SETUP
# =====================================================

st.set_page_config(
    page_title="GlobalMart Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- SVG ICONS (Custom Assets) ---
# Function to get SVG icons (simulating custom assets without external files)
def get_svg(name, color="#3B82F6", size=24):
    # Simplified paths for requested icons
    icons = {
        "dashboard": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"></rect><rect x="14" y="3" width="7" height="7"></rect><rect x="14" y="14" width="7" height="7"></rect><rect x="3" y="14" width="7" height="7"></rect></svg>',
        "users": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path><circle cx="9" cy="7" r="4"></circle><path d="M23 21v-2a4 4 0 0 0-3-3.87"></path><path d="M16 3.13a4 4 0 0 1 0 7.75"></path></svg>',
        "chart": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>',
        "strategy": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="22" y1="12" x2="18" y2="12"></line><line x1="6" y1="12" x2="2" y2="12"></line><line x1="12" y1="6" x2="12" y2="2"></line><line x1="12" y1="22" x2="12" y2="18"></line></svg>',
        "brain": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9.5 2h-5A4.5 4.5 0 0 0 0 6.5v11A4.5 4.5 0 0 0 4.5 22h5a4.5 4.5 0 0 0 4.5-4.5v-11A4.5 4.5 0 0 0 9.5 2z"></path><path d="M14.5 2h5a4.5 4.5 0 0 1 4.5 4.5v11a4.5 4.5 0 0 1-4.5 4.5h-5a4.5 4.5 0 0 1-4.5-4.5v-11A4.5 4.5 0 0 1 14.5 2z"></path></svg>',
        "check": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>'
    }
    return icons.get(name, "")

# Custom CSS for "Premium" feel & SVG alignment
def load_custom_css():
    st.markdown("""
    <style>
        /* Global Font & Colors */
        body {
            font-family: 'Inter', sans-serif;
            background-color: #FDFBF7;
            color: #1E293B;
        }
        
        /* Force light theme for main container */
        .stApp {
            background-color: #FDFBF7;
            color: #1E293B;
        }
        
        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            padding-top: 2rem;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] * {
            color: #334155 !important;
        }
        
        /* Headers */
        h1, h2, h3 {
            color: #1E293B;
            font-weight: 700;
        }
        h1 {
            font-size: 2.5rem;
            margin-bottom: 0.5rem;
        }
        
        /* Card-like Containers */
        .metric-card {
            background-color: white;
            border-radius: 12px;
            padding: 24px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
            border: 1px solid #E2E8F0;
            text-align: center;
            height: 100%; /* Ensure equal height */
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: flex-start; /* Top align content so icons line up */
            padding-top: 32px; /* Fixed spacing from top */
            gap: 12px; /* Consistent spacing between elements */
            transition: transform 0.3s ease, box-shadow 0.3s ease; /* Smooth animation */
        }
        .metric-card:hover {
            transform: translateY(-5px); /* Lift effect */
            box-shadow: 0 12px 20px -5px rgba(0, 0, 0, 0.15), 0 8px 10px -6px rgba(0, 0, 0, 0.1);
        }
        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            color: #3B82F6;
            margin-bottom: 8px; /* Extra space below icon */
        }
        .metric-card .metric-label {
            font-size: 0.875rem;
            font-weight: 700;
            color: #1E293B;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-top: 8px;
            min-height: 40px; /* Force title alignment even if wrapping */
            display: flex;
            align-items: center;
        }
        .metric-card p {
            font-size: 0.9rem;
            color: #64748B;
            margin-top: 4px;
            min-height: 60px; /* Force description alignment */
            line-height: 1.4;
        }

        /* Success/Info Messages */
        .stAlert {
            border-radius: 8px;
        }
        
        /* Dataframes */
        [data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            overflow: hidden;
        }

        /* Flexbox for Header Icons */
        .icon-header {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 1rem;
        }
        .icon-header svg {
            stroke: #1E293B;
        }
        .icon-header h2, .icon-header h3, .icon-header h1 {
            margin: 0 !important;
            padding: 0 !important;
            color: #1E293B !important;
        }

        /* HERO SECTION OVERRIDE - FORCE WHITE TEXT */
        .hero-container h1, .hero-container p {
            color: #F8FAFC !important;
        }

        /* STRICTLY FORCE DARK TEXT FOR METRICS & CONTENT (Excluding Hero) */
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
            color: #1E293B !important;
        }
        
        /* Expander Header */
        .streamlit-expanderHeader {
            color: #1E293B !important;
            background-color: white !important;
        }
        
        /* Hero Section - ID Selector for Maximum Specificity */
        #hero-block {
            color: #FFFFFF !important;
        }
        #hero-block h1, #hero-block p, #hero-block div, #hero-block span, #hero-block strong {
            color: #FFFFFF !important;
        }

        /* Custom Navbar Styling (Hidden Radio Buttons) */
        [data-testid="stSidebar"] [role="radiogroup"] > label {
            padding: 12px 16px;
            border-radius: 8px;
            margin-bottom: 4px;
            border: 1px solid transparent;
            transition: all 0.2s;
            cursor: pointer;
        }
        [data-testid="stSidebar"] [role="radiogroup"] > label:hover {
            background-color: #F1F5F9;
        }
        /* Hide the radio circle */
        [data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child {
            display: none; 
        }
        /* Target the text container */
        [data-testid="stSidebar"] [role="radiogroup"] > label > div:last-child {
            margin-left: 0;
            font-weight: 500;
            color: #334155;
        }
        
        /* Custom Toast Notification */
        .custom-toast {
            position: fixed;
            top: 2rem;
            right: 2rem;
            background-color: #FFFFFF;
            border-left: 6px solid #10B981;
            border-radius: 8px;
            padding: 16px 24px;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
            z-index: 999999;
            display: flex;
            align-items: center;
            gap: 16px;
            animation: slideIn 0.5s ease-out;
            max-width: 400px;
        }
        .custom-toast .toast-title {
            font-weight: 700;
            color: #1E293B;
            font-size: 1rem;
            margin-bottom: 2px;
        }
        .custom-toast .toast-desc {
            font-size: 0.875rem;
            color: #64748B;
        }
        
        @keyframes slideIn {
            from { transform: translateX(120%); opacity: 0; }
            to { transform: translateX(0); opacity: 1; }
        }

        /* General Text - Default Dark, but allow overrides */
        p, li, span {
            color: #334155;
        }
    </style>
    """, unsafe_allow_html=True)

load_custom_css()

# =====================================================
# MODEL LOADING
# =====================================================

BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "..", "outputs", "outputs_engineered")

PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.joblib")
PCA_PATH = os.path.join(MODEL_DIR, "pca.joblib")
KMEANS_PATH = os.path.join(MODEL_DIR, "kmeans.joblib")

@st.cache_resource
def load_models():
    if not (os.path.exists(PREPROCESSOR_PATH) and os.path.exists(PCA_PATH) and os.path.exists(KMEANS_PATH)):
        return None, None, None
    return (
        joblib.load(PREPROCESSOR_PATH),
        joblib.load(PCA_PATH),
        joblib.load(KMEANS_PATH),
    )

preprocessor, pca, kmeans = load_models()

# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:
    st.markdown(f"{get_svg('brain', size=48, color='#3B82F6')}", unsafe_allow_html=True)
    st.title("GlobalMart AI")
    st.markdown("---")
    page = st.radio("Navigation", ["Dashboard", "Upload & Segment", "Cluster Analysis"])
    st.markdown("---")
    st.caption("v2.0.0 | Enterprise Edition")

# =====================================================
# PAGES
# =====================================================

if page == "Dashboard":
    # Dynamic Stats Loading
    DATA_PATH = os.path.join(BASE_DIR, "..", "outputs", "outputs_engineered", "globalmart_with_clusters.csv")
    
    hero_title = "Enterprise Customer Intelligence"
    hero_subtitle = "Unified customer segmentation engine using optimized K-Means clustering and PCA dimensionality reduction. Gain actionable insights into your customer base."
    
    if os.path.exists(DATA_PATH):
        try:
            # Quick load for stats
            # Check if we have live data in session state
            if 'df_result' in st.session_state:
                df = st.session_state['df_result']
                num_customers = len(df)
                num_clusters = df['Cluster'].nunique()
                hero_subtitle = f"Currently tracking <strong>{num_customers:,} customers</strong> across <strong>{num_clusters} distinct behavioral segments</strong>. AI-driven insights are ready."
            else:
                hero_subtitle = "Ready to analyze your customer data. Upload a CSV to generate real-time insights."
        except Exception as e:
            hero_subtitle = "Advanced Customer Segmentation & Behavior Analysis"

    # Hero Section
    # Hero Section
    st.markdown(f"""
    <div id="hero-block" class="hero-container" style="background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%); padding: 3rem; border-radius: 16px; margin-bottom: 2rem; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);">
        <h1 style="color: #FFFFFF !important; margin-top: 0; border: none; padding: 0;">{hero_title}</h1>
        <p style="color: #F8FAFC !important; font-size: 1.1rem; opacity: 0.95; max-width: 600px; margin-bottom: 0;">
            {hero_subtitle}
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Key Features
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{get_svg('dashboard', size=40)}</div>
            <div class="metric-label">Advanced Clustering</div>
            <p style="color: #64748B; font-size: 0.9rem; margin-top: 10px;">PCA-optimized K-Means with stability validation.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{get_svg('users', size=40)}</div>
            <div class="metric-label">Persona Analysis</div>
            <p style="color: #64748B; font-size: 0.9rem; margin-top: 10px;">Automatic identification of revenue-driving segments.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{get_svg('chart', size=40)}</div>
            <div class="metric-label">Visual Insights</div>
            <p style="color: #64748B; font-size: 0.9rem; margin-top: 10px;">Interactive 2D/3D visualizations of customer groups.</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown(f'<div class="icon-header">{get_svg("strategy", size=24)} <h3>Quick Start</h3></div>', unsafe_allow_html=True)
    st.info("Navigate to **Upload & Segment** to process new customer data, or view **Cluster Analysis** for deep dives.")


elif page == "Upload & Segment":
    st.markdown(f'<div class="icon-header">{get_svg("dashboard", size=32)} <h1>Upload & Segment</h1></div>', unsafe_allow_html=True)
    st.markdown("Upload your customer transaction data in CSV format.")

    if preprocessor is None:
        st.error("Models not found. Please run the training pipeline first: `python scripts/globalmart_segmentation.py`")
        st.stop()

    uploaded = st.file_uploader("Drop CSV file here", type=["csv"], help="Required columns: Customer_ID, Total_Transactions, Avg_Basket_Value, etc.")

    if uploaded:
        with st.status("Processing Data...", expanded=True) as status:
            df = pd.read_csv(uploaded)
            st.write("Data loaded successfully.")
            
            # --- Feature Engineering (Match Training Pipeline) ---
            # Rename/Create columns expected by the preprocessor
            if "Last_Purchase_Days" in df.columns:
                df["Recency"] = df["Last_Purchase_Days"]
            
            if "Total_Transactions" in df.columns:
                df["Frequency"] = df["Total_Transactions"]
            
            if "Total_Transactions" in df.columns and "Avg_Basket_Value" in df.columns:
                df["Monetary"] = df["Total_Transactions"] * df["Avg_Basket_Value"]
            
            # Predict
            try:
                X = preprocessor.transform(df)
                X_pca = pca.transform(X)
                df["Cluster"] = kmeans.predict(X_pca)
                
                # Persist to session state for Analysis Tab
                st.session_state["df_result"] = df
                
                st.write("Segmentation complete.")
                status.update(label="Analysis Complete!", state="complete", expanded=False)
                status.update(label="Analysis Complete!", state="complete", expanded=False)
                
                # Custom Success Toast
                st.markdown(f"""
                <div class="custom-toast">
                    <div>{get_svg('check', color='#10B981', size=24)}</div>
                    <div>
                        <div class="toast-title">Success!</div>
                        <div class="toast-desc">Customer segments generated successfully.</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Success view
                st.success(f"Successfully segmented {len(df)} customers into {df['Cluster'].nunique()} groups.")
                
                # Preview
                st.subheader("Segmented Data Preview")
                st.dataframe(
                    df.head(100), 
                    use_container_width=True,
                    column_config={
                        "Cluster": st.column_config.NumberColumn("Cluster", format="%d"),
                        "Monetary": st.column_config.NumberColumn("Monetary", format="$%.2f"),
                    }
                )
                
                # Download
                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Download Result CSV",
                    csv,
                    "globalmart_segmented.csv",
                    "text/csv",
                    type="primary"
                )
                
            except Exception as e:
                st.error(f"Error during processing: {e}")
                st.warning("Please ensure your CSV matches the training data schema (requires 'Last_Purchase_Days', 'Total_Transactions', 'Avg_Basket_Value').")


elif page == "Cluster Analysis":
    st.markdown(f'<div class="icon-header">{get_svg("brain", size=32)} <h1>Executive Customer Insights</h1></div>', unsafe_allow_html=True)
    st.markdown("Deep dive into customer segments, behavioral profiles, and revenue shifts.")

    # --- Data Loading Logic ---
    DEFAULT_DATA_PATH = os.path.join(BASE_DIR, "..", "outputs", "outputs_engineered", "globalmart_with_clusters.csv")
    df_analysis = None
    
    # Priority 1: Live User Data (from Upload Page)
    if "df_result" in st.session_state:
        df_analysis = st.session_state["df_result"]
        # Success message with SVG instead of emoji
        st.markdown(f"""
        <div style="display: flex; align-items: center; gap: 8px; background-color: #F0FDF4; padding: 12px; border-radius: 8px; border: 1px solid #BBF7D0; margin-bottom: 24px;">
            {get_svg('check', color='#16A34A', size=20)}
            <span style="color: #166534; font-weight: 600;">Analyzing your uploaded dataset.</span>
        </div>
        """, unsafe_allow_html=True)
        
    else:
        # Info message with SVG instead of emoji
        st.markdown(f"""
        <div style="display: flex; align-items: center; gap: 8px; background-color: #EFF6FF; padding: 16px; border-radius: 8px; border: 1px solid #BFDBFE;">
            {get_svg('chart', color='#2563EB', size=24)}
            <div>
                <strong style="color: #1E40AF; display: block; margin-bottom: 4px;">No Data Found</strong>
                <span style="color: #1E3A8A;">Please go to the <strong>Upload & Segment</strong> tab and process your customer CSV file.</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    if df_analysis is not None:
        # --- 0. ROBUST & DYNAMIC PERSONA MAPPING ---
        # Instead of hardcoding names (which break if model is retrained), 
        # we generate them dynamically based on the cluster's actual behavior relative to average.
        
        # --- CACHED PERSONA LOGIC ---
        @st.cache_data
        def compute_persona_mapping(df, cluster_col="Cluster"):
            # 1. Calculate Quantiles for Dynamic Thresholds
            mon_high = df['Monetary'].quantile(0.75)
            mon_low = df['Monetary'].quantile(0.25)
            age_high = df['Age'].quantile(0.75)
            age_low = df['Age'].quantile(0.25)
            inc_high = df['Annual_Income_K'].quantile(0.75)
            inc_low = df['Annual_Income_K'].quantile(0.25)
            
            def get_tags(row):
                # Spend
                finance = "Regular"
                if row['Monetary'] >= mon_high: finance = "Star"
                elif row['Monetary'] <= mon_low: finance = "Saver"
                
                # Age
                age = "Mid-Age"
                if row['Age'] >= age_high: age = "Senior"
                elif row['Age'] <= age_low: age = "Young"
                
                # Wealth
                wealth = ""
                if row['Annual_Income_K'] >= inc_high: wealth = "Affluent"
                elif row['Annual_Income_K'] <= inc_low: wealth = "Budget"
                
                return f"{wealth} {age} {finance}".strip().replace("  ", " ")

            # 2. Group & Apply
            try:
                # Group by Cluster to get averages for the PERSONA definition
                # We include Frequency here just to have it in stats, though tags use Age/Income/Monetary
                stats = df.groupby(cluster_col)[['Age', 'Annual_Income_K', 'Monetary', 'Frequency']].mean()
            except KeyError:
                return None, None
                
            stats["Dynamic_Name"] = stats.apply(get_tags, axis=1)
            return stats["Dynamic_Name"].to_dict(), stats

        try:
            # Compute (or fetch from cache)
            dynamic_map, cluster_stats = compute_persona_mapping(df_analysis)
            
            if dynamic_map:
                # Apply mapping
                df_analysis["Persona"] = df_analysis["Cluster"].map(dynamic_map)
            else:
                raise KeyError("Frequency") # Trigger existing error handler logic
            
        except KeyError as e:
            # Custom Error Toast
            st.markdown(f"""
            <div class="custom-toast" style="border-left-color: #EF4444;">
                <div>{get_svg('chart', color='#EF4444', size=24)}</div>
                <div>
                    <div class="toast-title">Analysis Error</div>
                    <div class="toast-desc">Missing required columns for persona mapping: {e}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.error(f"Critical Error: The uploaded data is missing the column {e}. Please ensure you have run the segmentation correctly.")
            st.stop()

        # --- 1. SCIENTIFIC VALIDATION (Trust the Data) ---
        st.markdown(f'<div class="icon-header">{get_svg("chart", size=24)} <h3>Model Performance</h3></div>', unsafe_allow_html=True)
        with st.expander("See Model Confidence Metrics", expanded=False):
            m1, m2, m3 = st.columns(3)
            
            # Try to read real metrics
            sil_score = 0
            optimal_k = 0
            try:
                k_path = os.path.join(MODEL_DIR, "k_selection.csv")
                k_df = pd.read_csv(k_path)
                best_k_row = k_df.sort_values("silhouette", ascending=False).iloc[0]
                optimal_k = int(best_k_row['k'])
                sil_score = best_k_row['silhouette']
                
                m1.metric("Optimal Clusters (k)", f"{optimal_k}")
                m2.metric("Silhouette Score", f"{sil_score:.3f}", help="> 0.2 is acceptable for behavioral data", delta="Reliable" if sil_score > 0.2 else "Review")
                m3.metric("PCA Variance", "95% Retained")
            except Exception as e:
                st.error(f"Error loading metrics: {e}")
                st.write(f"Debug Path: {os.path.join(MODEL_DIR, 'k_selection.csv')}")
                m1.metric("Optimal Clusters", "7")
                m2.metric("Silhouette Model", "Unknown")
                m3.metric("PCA Variance", "95%")
            
            # Plain-English explanation
            model_expl = generate_graph_inference('model_performance', {'silhouette': sil_score, 'optimal_k': optimal_k})
            if model_expl:
                st.markdown(f"""
                <div style="display: flex; align-items: start; gap: 8px; font-size: 0.9em; color: #475569; background-color: #F8FAFC; padding: 12px; border-radius: 8px; margin-top: 12px;">
                    <div style="margin-top: 2px;">{get_svg('brain', size=16, color='#64748B')}</div>
                    <div><span style="background-color: #E0F2FE; color: #0369A1; font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 4px; margin-right: 6px;">🔍 Explanation</span>{model_expl}</div>
                </div>
                """, unsafe_allow_html=True)

        # --- 2. EXECUTIVE KPIs (Top Level) ---
        # --- 2. EXECUTIVE KPIs (Top Level) ---
        st.markdown(f"""<div class="icon-header">{get_svg('chart', size=28)} <h3>High-Level Performance</h3></div>""", unsafe_allow_html=True)
        
        total_customers = len(df_analysis)
        total_revenue = df_analysis["Monetary"].sum() if "Monetary" in df_analysis.columns else 0
        avg_spend = df_analysis["Monetary"].mean() if "Monetary" in df_analysis.columns else 0
        
        # Identify Top Revenue Persona
        top_persona_name = "N/A"
        top_persona_share = 0
        
        if "Monetary" in df_analysis.columns and "Persona" in df_analysis.columns:
            rev_by_p = df_analysis.groupby("Persona")["Monetary"].sum()
            top_persona_name = rev_by_p.idxmax()
            top_persona_val = rev_by_p.max()
            if total_revenue > 0:
                top_persona_share = (top_persona_val / total_revenue) * 100

        # KPI Graphs Inference
        kpi_expl = generate_graph_inference('kpi_summary', {'avg_spend': avg_spend})
        st.markdown(f"""
        <div style="display: flex; align-items: start; gap: 8px; font-size: 0.9em; color: #475569; background-color: #F8FAFC; padding: 12px; border-radius: 8px; margin-bottom: 12px;">
            <div style="margin-top: 2px;">{get_svg('chart', size=16, color='#64748B')}</div>
            <div><span style="background-color: #E0F2FE; color: #0369A1; font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 4px; margin-right: 6px;">🔍 Explanation</span>{kpi_expl}</div>
        </div>
        """, unsafe_allow_html=True)

        # KPI Cards
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        
        with kpi1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Customers</div>
                <div class="metric-value">{total_customers:,}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Revenue</div>
                <div class="metric-value">${total_revenue:,.0f}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Avg Spend / User</div>
                <div class="metric-value">${avg_spend:,.0f}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Top Revenue Driver</div>
                <div class="metric-value" style="font-size: 1.5rem; word-wrap: break-word;">{top_persona_name}</div>
                <div style="color: #10B981; font-size: 0.8rem; font-weight: bold; margin-top: 4px;">↑ {top_persona_share:.1f}% Share</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # --- 2. STRATEGIC REVENUE VIEW ---
        # --- 2. STRATEGIC REVENUE VIEW ---
        st.markdown(f"""<div class="icon-header">{get_svg('strategy', size=28)} <h3>Revenue Contribution Strategy</h3></div>""", unsafe_allow_html=True)
        
        col_strat1, col_strat2 = st.columns([2, 1])
        
        with col_strat1:
            if "Monetary" in df_analysis.columns:
                rev_by_persona = df_analysis.groupby("Persona")["Monetary"].sum().reset_index()
                rev_by_persona = rev_by_persona.sort_values("Monetary", ascending=True)
                
                # Inference Text
                rev_expl = generate_graph_inference('revenue_bar', rev_by_persona)
                st.markdown(f"""
                <div style="display: flex; align-items: start; gap: 8px; font-size: 0.9em; color: #475569; background-color: #F8FAFC; padding: 12px; border-radius: 8px; margin-bottom: 12px;">
                    <div style="margin-top: 2px;">{get_svg('chart', size=16, color='#64748B')}</div>
                    <div><span style="background-color: #E0F2FE; color: #0369A1; font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 4px; margin-right: 6px;">🔍 Explanation</span>{rev_expl}</div>
                </div>
                """, unsafe_allow_html=True)
                
                fig_rev = px.bar(
                    rev_by_persona,
                    x="Monetary",
                    y="Persona",
                    orientation='h',
                    title="Revenue Contribution by Persona",
                    text="Monetary",
                    color="Persona", # Color by Persona to keep it distinct
                    color_discrete_sequence=px.colors.qualitative.Pastel, # Professional Pastel logic
                    template="plotly_white"
                )
                fig_rev.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
                fig_rev.update_layout(height=400, font=dict(color="#1E293B"))
                st.plotly_chart(fig_rev, use_container_width=True)
            else:
                st.warning("Revenue data needed for strategy view.")

        # --- DYNAMIC STRATEGY ENGINE ---
        recommendations = []
        
        # Iterate through the unique personas we found above
        # cluster_stats is verified to exist from line 435
        for idx, row in cluster_stats.iterrows():
            persona = row['Dynamic_Name']
            
            # Strategy Logic Rule Engine (Prioritize Behavior over Demographics)
            avg_spend = row['Monetary']
            avg_freq = row.get('Frequency', 0)
            
            # 1. High Value & High Freq -> True VIPs
            if "Star" in persona and "Saver" not in persona:
                rec = f"**{persona}**: True VIPs (Avg Spend: ${avg_spend:,.0f}). Focus on **Loyalty** & **Exclusivity**."
            
            # 2. High Value but Low Freq -> Big Spenders needing consistency
            elif "Star" in persona and "Saver" in persona: # Contradiction handling: High spend but flagged as saver due to low freq but high basket?
                 rec = f"**{persona}**: Luxury / Occasional Big Spender (Avg Ticket: ${avg_spend:,.0f}). Focus on **New Arrivals** & **Exclusive Previews** to trigger visits."
                 
            # 3. Low Value but High Freq -> Loyal but small
            elif "Saver" in persona and avg_freq > 3: # Arbitrary threshold, or use global mean
                rec = f"**{persona}**: Frequent Visitors ({avg_freq:.1f} txns). Focus on **Upsell** & **Bundling** to increase margin."
                
            # 4. Low Value & Low Freq -> Risk/Churn
            elif "Saver" in persona:
                rec = f"**{persona}**: Low Engagement. Focus on **Win-back** discounts or **Churn Prevention**."
                
            # 5. Demographics-based fallbacks
            elif "Young" in persona:
                rec = f"**{persona}**: Young Auditience. Focus on **Social Proof** & **Influencer Marketing**."
            elif "Senior" in persona:
                rec = f"**{persona}**: Senior Demographic. Focus on **Trust**, **Service**, and **Clear Communication**."
            else:
                rec = f"**{persona}**: Standard Segment. Focus on **Lifecycle Marketing** via automated email sequences."
            
            recommendations.append(rec)
            
        # Deduplicate recommendations types if needed, but here we want specific actions per persona
        # Let's pick top 3 distinct strategies to show
        unique_recs = list(set(recommendations))[:4]
        
        with col_strat2:
            recs_md = "\n".join([f"- {r}" for r in unique_recs])
            st.info(f"**💡 AI Strategic Recommendations:**\n\n{recs_md}")

        st.markdown("---")

        # --- 3. PERSONA PROFILER ---
        # --- 3. PERSONA PROFILER ---
        st.markdown(f"""<div class="icon-header">{get_svg('users', size=28)} <h3>Persona Profiles (Behavioral DNA)</h3></div>""", unsafe_allow_html=True)
        
        # Prepare aggregated profile
        numeric_cols = [c for c in df_analysis.select_dtypes(include=['float64', 'int64']).columns if c not in ["cluster", "Customer_ID", "Persona"]]
        
        group_col = "Persona"
        profile = df_analysis.groupby(group_col)[numeric_cols].mean().reset_index()
        counts = df_analysis[group_col].value_counts().reset_index()
        counts.columns = [group_col, "Count"]
        profile = profile.merge(counts, on=group_col)
        
        # Plain-English explanation
        total_cust = counts['Count'].sum()
        largest_row = counts.sort_values('Count', ascending=False).iloc[0]
        smallest_row = counts.sort_values('Count', ascending=True).iloc[0]
        persona_expl = generate_graph_inference('persona_profiles', {
            'n_personas': len(counts),
            'largest_persona': largest_row[group_col],
            'largest_pct': (largest_row['Count'] / total_cust) * 100,
            'smallest_persona': smallest_row[group_col],
            'smallest_pct': (smallest_row['Count'] / total_cust) * 100,
        })
        if persona_expl:
            st.markdown(f"""
            <div style="display: flex; align-items: start; gap: 8px; font-size: 0.9em; color: #475569; background-color: #F8FAFC; padding: 12px; border-radius: 8px; margin-bottom: 12px;">
                <div style="margin-top: 2px;">{get_svg('users', size=16, color='#64748B')}</div>
                <div><span style="background-color: #E0F2FE; color: #0369A1; font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 4px; margin-right: 6px;">🔍 Explanation</span>{persona_expl}</div>
            </div>
            """, unsafe_allow_html=True)

        # Display as cards
        for index, row in profile.iterrows():
            with st.expander(f"📌 {row[group_col]} ({row['Count']} Customers)", expanded=(index==0)):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Avg Income", f"${row.get('Annual_Income_K', 0)*1000:,.0f}")
                c2.metric("Avg Spend", f"${row.get('Monetary', 0):,.0f}")
                c3.metric("Frequency", f"{row.get('Frequency', 0):.1f} txns")
                c4.metric("Avg Age", f"{row.get('Age', 0):.1f} years")
                
                # Dynamic Story
                avg_spend_local = row.get('Monetary', 0)
                
                age_tier = "Young" if row.get('Age', 0) < 35 else ("Senior" if row.get('Age', 0) > 60 else "Middle-Aged")
                spend_tier = "High" if avg_spend_local > profile['Monetary'].mean() else "Moderate"
                visit_freq = "frequent" if row.get('Frequency', 0) > profile['Frequency'].mean() else "occasional"
                
                avg_income = profile['Annual_Income_K'].mean()
                if row.get('Annual_Income_K', 0) > avg_income * 1.2:
                    income_desc = "High-Income"
                elif row.get('Annual_Income_K', 0) < avg_income * 0.8:
                    income_desc = "Low-Income"
                else:
                    income_desc = "Middle-Income"
                
                narrative = (
                    f"**Behavior Analysis:** This segment consists of **{age_tier}** customers with **{income_desc}** status. "
                    f"They are **{spend_tier} Spenders** ({avg_spend_local:,.0f}/yr) who visit **{visit_freq}ly**. "
                    f"The data suggests focusing on **{'Loyalty Programs' if spend_tier == 'High' else 'Growth Campaigns'}**."
                )
                
                st.write(narrative)

        st.markdown("---")

        # --- 4. EXPLAINABILITY (Why?) ---
        # --- 4. EXPLAINABILITY (Why?) ---
        st.markdown(f"""<div class="icon-header">{get_svg('brain', size=28)} <h3>AI Explainability (Feature Impact)</h3></div>""", unsafe_allow_html=True)
        
        # Resolve absolute paths for images
        EXPLAIN_DIR = os.path.join(BASE_DIR, "..", "outputs", "outputs_engineered", "explainability")
        shap_summary_path = os.path.join(EXPLAIN_DIR, "shap_summary.png")
        shap_imp_path = os.path.join(EXPLAIN_DIR, "shap_feature_importance.png")
        
        img_col1, img_col2 = st.columns(2)
        
        with img_col1:
            st.markdown("**Feature Importance (Global)**")
            if os.path.exists(shap_summary_path):
                st.image(shap_summary_path, caption="Top factors driving segmentation")
            else:
                st.warning(f"SHAP Summary plot not found at {shap_summary_path}")
            
        with img_col2:
            st.markdown("**Feature Impact**")
            if os.path.exists(shap_imp_path):
                st.image(shap_imp_path, caption="Magnitude of impact per feature")
            else:
                st.warning("SHAP Feature Importance plot not found.")
        
        # Inference Text
        shap_expl = generate_graph_inference('shap_feature_importance', None)
        st.markdown(f"""
        <div style="display: flex; align-items: start; gap: 8px; font-size: 0.9em; color: #475569; background-color: #F8FAFC; padding: 12px; border-radius: 8px;">
            <div style="margin-top: 2px;">{get_svg('brain', size=16, color='#64748B')}</div>
            <div><span style="background-color: #E0F2FE; color: #0369A1; font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 4px; margin-right: 6px;">🔍 Explanation</span>{shap_expl}</div>
        </div>
        """, unsafe_allow_html=True)

        # 3D Scatter (if PCA joblib available to show components, or just use 2 features)
        st.subheader("3D Segment Visualization")
        
        # We need realistic 3D plotting. If we have PCA components in the file, use them.
        # If not, let user pick 3 columns.
        
        selectable_cols = [c for c in df_analysis.columns if c not in ["Cluster", "Customer_ID"]]
        if len(selectable_cols) >= 3:
            col_x, col_y, col_z = st.columns(3)
            with col_x: x_axis = st.selectbox("X Axis", selectable_cols, index=0)
            with col_y: y_axis = st.selectbox("Y Axis", selectable_cols, index=1 if len(selectable_cols)>1 else 0)
            with col_z: z_axis = st.selectbox("Z Axis", selectable_cols, index=2 if len(selectable_cols)>2 else 0)
            
            fig_3d = px.scatter_3d(
                df_analysis, 
                x=x_axis, 
                y=y_axis, 
                z=z_axis, 
                color="Cluster",
                color_discrete_sequence=px.colors.qualitative.Prism,
                opacity=0.7,
                size_max=10,
                template="plotly_white"
            )
            fig_3d.update_layout(
                margin=dict(l=0, r=0, b=0, t=0), 
                scene=dict(aspectmode='cube'),
                font=dict(color="#1E293B")
            )
            st.plotly_chart(fig_3d, use_container_width=True)
            
            # Plain-English explanation
            scatter_expl = generate_graph_inference('3d_scatter', {
                'n_clusters': df_analysis['Cluster'].nunique(),
                'x_axis': x_axis,
                'y_axis': y_axis,
                'z_axis': z_axis,
                'df': df_analysis
            })
            if scatter_expl:
                st.markdown(f"""
                <div style="display: flex; align-items: start; gap: 8px; font-size: 0.9em; color: #475569; background-color: #F8FAFC; padding: 12px; border-radius: 8px; margin-top: 12px;">
                    <div style="margin-top: 2px;">{get_svg('brain', size=16, color='#64748B')}</div>
                    <div><span style="background-color: #E0F2FE; color: #0369A1; font-size: 0.75rem; font-weight: 700; padding: 2px 8px; border-radius: 4px; margin-right: 6px;">🔍 Explanation</span>{scatter_expl}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("Not enough numeric columns for 3D visualization.")
