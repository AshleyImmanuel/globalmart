GlobalMart — Hyper-Personalized Customer Segmentation
=====================================================

What's included
----------------
- data/globalmart_customer_segments.csv  (your uploaded dataset, if present)
- docs/Hyper-Personalized Customer Segmentation.pdf  (project brief, if present)
- scripts/globalmart_segmentation.py  (the full pipeline)
- scripts/app.py  (Streamlit app to upload new CSV and assign clusters)
- requirements.txt

How to use
----------
1. Create and activate a Python virtual environment (recommended):
   python -m venv venv
   venv\Scripts\activate      (on PowerShell: .\venv\Scripts\Activate.ps1)
   source venv/bin/activate     (on macOS / Linux)

2. Install requirements:
   pip install -r requirements.txt

3. Run the segmentation pipeline (generates outputs/ with artifacts and plots):
   python scripts/globalmart_segmentation.py

4. Start the Streamlit app (after running pipeline once to create artifacts):
   streamlit run scripts/app.py

Notes
-----
- The segmentation script expects the dataset at data/globalmart_customer_segments.csv
- If your CSV uses different column names, adjust the script's numeric/categorical columns list.
- Outputs will be saved to an 'outputs' folder at the project root.

Reference
---------
Project brief PDF included: fileciteturn1file0