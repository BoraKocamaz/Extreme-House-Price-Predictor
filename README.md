# 🏙️ Istanbul Smart Property Valuation Dashboard

**Topic Code:** `[EXTREME HOUSE PRİCE PREDICTOR]`  
**Course / Term:** `[Programming With Python SE307/1]` — 2026–2027 Fall Term  




## 📌 Project Overview

This project is an interactive web application that provides machine learning-based house price prediction and market analysis across **39 districts and 580+ neighborhoods** in Istanbul.

Through a bilingual **Turkish / English (TR/EN)** interface, users can select the district, neighborhood, net area (m²), room count, building age, and metro proximity to view instant market value estimates, price per net m², comparison against neighborhood averages, and interactive price trend charts.



## 👥 Team Members & Contributions

| Full Name | Student ID | GitHub Username | Responsibilities |
| :--- | :--- | :--- | :--- |
| *Bora Kocamaz* | 220206043 | [@BoraKocamaz](https://github.com/BoraKocamaz) | Project setup (requirements.txt, .gitignore, README.md) and initial index-adjusted dataset (istanbul_house_prices_oct2026_clean.csv) |
| *Seyit Bilal Demirel* | 220206035 | [@SBDemirel057](https://github.com/SBDemirel057) | Data analysis, outlier review, and final dataset with Şile listings included (istanbul_house_prices_oct2026_clean_sile_plus.csv) |
| *Muhammet Berat Yalvaç* | 220206002 | [@MberatYlvc](https://github.com/MberatYlvc) | Machine learning pipeline (model_egit.py), Random Forest training, R² / MAE evaluation, and joblib model serialization |
| *Oğul Ata Çelik* | 220206003 | [@atacelik-pixel](https://github.com/atacelik-pixel) | Streamlit web interface (app.py), user input cards, KPI metrics, and interactive charts (bar_chart, area_chart) |
| *Barış Geçener* | 220206024 | [@barisgecener](https://github.com/barisgecener) | Bilingual interface integration (TR/EN i18n dictionary inside app.py), system testing, and documentation |



## 📂 Folder Structure

text
istanbul-house-price-predictor/
├── istanbul_house_prices_oct2026_clean.csv            # Initial cleaned and index-adjusted dataset
├── istanbul_house_prices_oct2026_clean_sile_plus.csv  # Final dataset with Şile listings included (26,084 listings)
├── model_egit.py                                      # Data preprocessing, Random Forest training, and .pkl export
├── ev_fiyat_modeli.pkl                                # Trained and compressed model package (joblib)
├── app.py                                             # Streamlit web application (includes TR/EN language dictionary)
├── requirements.txt                                   # Required Python libraries
├── .gitignore                                         # Git-ignored files (.venv, __pycache__, etc.)
└── README.md                                          # Project documentation