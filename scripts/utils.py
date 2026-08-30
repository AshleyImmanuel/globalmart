import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px

# =====================================================
# SHARED ASSETS & STYLING
# =====================================================

def get_svg(name, color="#3B82F6", size=24):
    """Returns SVG strings for common icons."""
    icons = {
        "dashboard": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"></rect><rect x="14" y="3" width="7" height="7"></rect><rect x="14" y="14" width="7" height="7"></rect><rect x="3" y="14" width="7" height="7"></rect></svg>',
        "users": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path><circle cx="9" cy="7" r="4"></circle><path d="M23 21v-2a4 4 0 0 0-3-3.87"></path><path d="M16 3.13a4 4 0 0 1 0 7.75"></path></svg>',
        "chart": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>',
        "strategy": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="22" y1="12" x2="18" y2="12"></line><line x1="6" y1="12" x2="2" y2="12"></line><line x1="12" y1="6" x2="12" y2="2"></line><line x1="12" y1="22" x2="12" y2="18"></line></svg>',
        "brain": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9.5 2h-5A4.5 4.5 0 0 0 0 6.5v11A4.5 4.5 0 0 0 4.5 22h5a4.5 4.5 0 0 0 4.5-4.5v-11A4.5 4.5 0 0 0 9.5 2z"></path><path d="M14.5 2h5a4.5 4.5 0 0 1 4.5 4.5v11a4.5 4.5 0 0 1-4.5 4.5h-5a4.5 4.5 0 0 1-4.5-4.5v-11A4.5 4.5 0 0 1 14.5 2z"></path></svg>',
        "check": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>'
    }
    return icons.get(name, "")

def load_custom_css():
    """Injects custom CSS for a premium look and feel."""
    st.markdown("""
    <style>
        /* Global Font & Colors */
        body { font-family: 'Inter', sans-serif; background-color: #FDFBF7; color: #1E293B; }
        .stApp { background-color: #FDFBF7; color: #1E293B; }
        
        /* Headers */
        h1, h2, h3 { color: #1E293B; font-weight: 700; }
        h1 { font-size: 2.5rem; margin-bottom: 0.5rem; }
        
        /* Sidebar Styling */
        [data-testid="stSidebar"] { background-color: #FFFFFF; padding-top: 2rem; border-right: 1px solid #E2E8F0; }
        [data-testid="stSidebar"] * { color: #334155 !important; }
        
        /* Metric Card styling matching dashboard aesthetics */
        .metric-card {
            background-color: white; border-radius: 12px; padding: 24px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
            border: 1px solid #E2E8F0; text-align: center; height: 100%;
            display: flex; flex-direction: column; align-items: center;
            justify-content: flex-start; padding-top: 32px; gap: 12px;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        .metric-card:hover { transform: translateY(-5px); box-shadow: 0 12px 20px -5px rgba(0, 0, 0, 0.15); }
        .metric-value { font-size: 2rem; font-weight: 700; color: #3B82F6; margin-bottom: 8px; }
        .metric-card .metric-label {
            font-size: 0.875rem; font-weight: 700; color: #1E293B;
            text-transform: uppercase; letter-spacing: 0.05em; margin-top: 8px;
            min-height: 40px; display: flex; align-items: center;
        }
        .metric-card p { font-size: 0.9rem; color: #64748B; margin-top: 4px; min-height: 60px; line-height: 1.4; }

        /* General UI Tweaks */
        [data-testid="stDataFrame"] { border: 1px solid #E2E8F0; border-radius: 8px; overflow: hidden; }
        .stAlert { border-radius: 8px; }
        
        /* Hero Section Overrides */
        #hero-block { color: #FFFFFF !important; }
        #hero-block h1, #hero-block p, #hero-block div { color: #FFFFFF !important; }
        
        /* Navbar Fixes */
        [data-testid="stSidebar"] [role="radiogroup"] > label { padding: 12px 16px; border-radius: 8px; border: 1px solid transparent; transition: all 0.2s; cursor: pointer; }
        [data-testid="stSidebar"] [role="radiogroup"] > label:hover { background-color: #F1F5F9; }
        [data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child { display: none; }
        [data-testid="stSidebar"] [role="radiogroup"] > label > div:last-child { margin-left: 0; font-weight: 500; color: #334155; }
        
        /* Toast */
        .custom-toast {
            position: fixed; top: 2rem; right: 2rem; background-color: #FFFFFF;
            border-left: 6px solid #10B981; border-radius: 8px; padding: 16px 24px;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1); z-index: 999999;
            display: flex; align-items: center; gap: 16px; animation: slideIn 0.5s ease-out;
            max-width: 400px;
        }
        @keyframes slideIn { from { transform: translateX(120%); opacity: 0; } to { transform: translateX(0); opacity: 1; } }
    </style>
    """, unsafe_allow_html=True)

# =====================================================
# MACHINE LEARNING & DATA LOGIC
# =====================================================

@st.cache_resource
def load_models(base_dir):
    """Loads pre-trained models from the specified directory."""
    MODEL_DIR = os.path.join(base_dir, "..", "outputs", "outputs_engineered")
    paths = {
        "preprocessor": os.path.join(MODEL_DIR, "preprocessor.joblib"),
        "pca": os.path.join(MODEL_DIR, "pca.joblib"),
        "kmeans": os.path.join(MODEL_DIR, "kmeans.joblib")
    }
    
    if not all(os.path.exists(p) for p in paths.values()):
        return None, None, None
        
    return (
        joblib.load(paths["preprocessor"]),
        joblib.load(paths["pca"]),
        joblib.load(paths["kmeans"])
    )

@st.cache_data
def compute_persona_mapping(df, cluster_col="Cluster"):
    """
    Dynamically maps clusters to personas based on statistical quantiles.
    """
    # 1. Calculate Quantiles
    mon_high = df['Monetary'].quantile(0.75)
    mon_low = df['Monetary'].quantile(0.25)
    age_high = df['Age'].quantile(0.75)
    age_low = df['Age'].quantile(0.25)
    inc_high = df['Annual_Income_K'].quantile(0.75)
    inc_low = df['Annual_Income_K'].quantile(0.25)
    
    def get_tags(row):
        finance = "Regular"
        if row['Monetary'] >= mon_high: finance = "Star"
        elif row['Monetary'] <= mon_low: finance = "Saver"
        
        age = "Mid-Age"
        if row['Age'] >= age_high: age = "Senior"
        elif row['Age'] <= age_low: age = "Young"
        
        wealth = ""
        if row['Annual_Income_K'] >= inc_high: wealth = "Affluent"
        elif row['Annual_Income_K'] <= inc_low: wealth = "Budget"
        
        return f"{wealth} {age} {finance}".strip().replace("  ", " ")

    # 2. Group & Apply
    try:
        stats = df.groupby(cluster_col)[['Age', 'Annual_Income_K', 'Monetary', 'Frequency']].mean()
    except KeyError as e:
        return None, None
        
    stats["Dynamic_Name"] = stats.apply(get_tags, axis=1)
    return stats["Dynamic_Name"].to_dict(), stats

# =====================================================
# INFERENCE ENGINE (NEW)
# =====================================================

def generate_graph_inference(graph_type, data):
    """
    Generates plain-English explanations for visualizations.
    
    Args:
        graph_type (str): Type of graph ('revenue_bar', 'kpi_summary', '3d_scatter').
        data (pd.DataFrame or dict): The data underlying the graph.
        
    Returns:
        str: A Markdown string explanation.
    """
    response = ""
    
    if graph_type == 'revenue_bar':
        # data is expected to be the grouped dataframe by Persona with Monetary sum
        try:
            top_persona = data.sort_values(by="Monetary", ascending=False).iloc[0]
            total_rev = data["Monetary"].sum()
            share = (top_persona["Monetary"] / total_rev) * 100
            response = (
                f"**Key Insight:** The **{top_persona['Persona']}** segment is your primary revenue driver, "
                f"contributing **{share:.1f}%** of total sales. "
                f"Focus retention efforts here to protect your core bottom line."
            )
        except:
            response = "**Key Insight:** Revenue is distributed across segments. Identify the longest bar to find your most valuable group."

    elif graph_type == 'kpi_summary':
        # data is a dict of total_customers, total_revenue, avg_spend
        try:
            avg_spend = data.get('avg_spend', 0)
            if avg_spend > 1000:
                response = f"**Health Check:** Your Average Revenue Per User (ARPU) is high (**${avg_spend:,.0f}**), indicating a premium customer base."
            else:
                response = f"**Health Check:** Your ARPU is **${avg_spend:,.0f}**. Consider strategies to increase basket size."
        except:
            response = "Monitor these top-level metrics to gauge overall business health."
            
    elif graph_type == '3d_scatter':
        try:
            n_clusters = data.get('n_clusters', 3)
            x_col = data.get('x_axis', 'X')
            y_col = data.get('y_axis', 'Y')
            z_col = data.get('z_axis', 'Z')
            df = data.get('df', None)
            
            axis_insights = []
            if df is not None:
                # Analyze spread per axis to identify the most discriminating one
                for col_name in [x_col, y_col, z_col]:
                    if col_name in df.columns and 'Cluster' in df.columns:
                        cluster_means = df.groupby('Cluster')[col_name].mean()
                        spread = cluster_means.max() - cluster_means.min()
                        axis_insights.append((col_name, spread))
                
                if axis_insights:
                    axis_insights.sort(key=lambda x: x[1], reverse=True)
                    best_axis = axis_insights[0][0]
                    axis_note = f" Looking at the axes, **{best_axis}** shows the biggest difference between groups — it's the easiest way to tell them apart."
                else:
                    axis_note = ""
            else:
                axis_note = ""
            
            response = (
                f"**What you're seeing:** Every dot is one customer, positioned by their **{x_col}**, **{y_col}**, and **{z_col}**. "
                f"The AI found **{n_clusters} groups** of similar customers. "
                f"Dots close together = customers who shop alike. Dots far apart = very different shopping habits.{axis_note}"
            )
        except:
             response = "Rotate the graph to see how well-separated your customer segments are."

    elif graph_type == 'shap_feature_importance':
        response = (
            "**How to Read This:** The charts above show which features most strongly influenced the AI's segmentation. "
            "**Left Chart (Global Importance)**: Longer bars mean that feature (e.g., 'Monetary') was more critical in separating the groups. "
            "**Right Chart (Impact Magnitude)**: Shows the average strength of each feature for every cluster. "
            "Essentially, this tells you **'Why'** the customers were grouped this way."
        )

    elif graph_type == 'model_performance':
        try:
            sil = data.get('silhouette', 0)
            k = data.get('optimal_k', 0)
            
            if sil > 0.5:
                quality = "very confident"
                advice = "The customer groups are clearly different from each other — you can trust these results."
            elif sil > 0.3:
                quality = "confident"
                advice = "The groups are meaningfully different — reliable enough to base business decisions on."
            elif sil > 0.2:
                quality = "fairly confident"
                advice = "Some customers sit between groups, which is normal when people have complex shopping habits."
            else:
                quality = "low confidence"
                advice = "The groups overlap a lot. The data may need cleaning or fewer variables."
            
            response = (
                f"**How good is the grouping?** The AI split customers into **{k} groups** and is **{quality}** "
                f"in the result (score: {sil:.3f} out of 1.0). {advice}"
            )
        except:
            response = "These numbers tell you how confident the AI is in the customer groups it created. Higher = better."

    elif graph_type == 'persona_profiles':
        try:
            n_personas = data.get('n_personas', 0)
            largest = data.get('largest_persona', 'Unknown')
            largest_pct = data.get('largest_pct', 0)
            smallest = data.get('smallest_persona', 'Unknown')
            smallest_pct = data.get('smallest_pct', 0)
            
            balance_note = ""
            if largest_pct > 40:
                balance_note = f" **{largest}** makes up most of your customers ({largest_pct:.0f}%) — you might want to look deeper into this group to find sub-patterns."
            elif smallest_pct < 5:
                balance_note = f" **{smallest}** is a tiny group ({smallest_pct:.0f}%) — these could be special high-value customers or outliers worth investigating."
            else:
                balance_note = " Your customers are spread fairly evenly across the groups."
            
            response = (
                f"**Who are your customers?** The AI identified **{n_personas} types of shoppers**. "
                f"The biggest group is **{largest}** ({largest_pct:.0f}% of all customers), "
                f"and the smallest is **{smallest}** ({smallest_pct:.0f}%).{balance_note}"
            )
        except:
            response = "Click on each persona card below to learn about that group — how much they spend, how often they visit, and who they are."

    return response
