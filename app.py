import joblib
import numpy as np
import pandas as pd
import streamlit as st

# 1. SAYFA YAPILANDIRMASI
st.set_page_config(
    page_title="İstanbul Konut Değerleme / Property Valuation",
    page_icon="🏙️",
    layout="wide",
)

# 2. ÇEVİRİ SÖZLÜĞÜ (i18n Dictionary)
DIL_PAKETI = {
    "TR": {
        "baslik": "🏙️ İstanbul Akıllı Konut Değerleme Paneli",
        "alt_baslik": "Makine öğrenmesi destekli mahalle bazlı piyasa analizi ve fiyat tahmini",
        "hata_pkl": "❌ 'ev_fiyat_modeli.pkl' dosyası bulunamadı! Lütfen önce terminalde 'python model_egit.py' komutunu çalıştırın.",
        "adim1": "1️⃣ Konut Özelliklerini Belirleyin",
        "ilce": "📍 İlçe",
        "ilce_sec": "İlçe Seçiniz...",
        "mahalle": "🏘️ Mahalle",
        "mahalle_sec": "Mahalle Seçiniz...",
        "once_ilce": "Önce ilçe seçin...",
        "m2": "📐 Net Metrekare (m²)",
        "oda": "🚪 Oda Sayısı",
        "studyo": "1+0 (Stüdyo)",
        "bes_arti": "5+1 ve üzeri",
        "yas": "🏗️ Bina Yaşı",
        "metro": "🚇 Metro Hattına Yakın",
        "hesapla_btn": "💰 Tahmini Fiyatı Hesapla ve Analiz Et",
        "uyari_secim": "⚠️ Lütfen önce listeden geçerli bir **İlçe** ve **Mahalle** seçin.",
        "adim2": "Değerleme Raporu",
        "kpi_fiyat": "💰 Tahmini Piyasa Değeri",
        "kpi_fark": "Mahalle Ort. Göre",
        "kpi_birim": "📏 Net m² Birim Fiyatı",
        "kpi_ort": "Ortalaması",
        "kpi_ilan": "İlan Analiz Edildi",
        "grafik1_baslik": "Mahalleleri Ortalama Fiyatları (Milyon TL)",
        "grafik2_baslik": "Metrekare – Fiyat Eğrisi (Milyon TL)",
        "grafik2_seri": "Tahmini Fiyat (Milyon TL)",
        "grafik2_eksen": "Net m²",
        "teknik_baslik": "ℹ️ Yapay Zeka Modeli Teknik Metrikleri",
        "teknik_egitim": "Eğitim Seti",
        "teknik_ilan": "ilan",
        "teknik_r2": "Doğruluk Skoru (R²)",
        "teknik_mae": "Ortalama Sapma (MAE)",
    },
    "EN": {
        "baslik": "🏙️ Istanbul Smart Property Valuation Dashboard",
        "alt_baslik": "Machine learning-powered neighborhood market analysis and price prediction",
        "hata_pkl": "❌ 'ev_fiyat_modeli.pkl' not found! Please run 'python model_egit.py' in the terminal first.",
        "adim1": "1️⃣ Select Property Features",
        "ilce": "📍 District",
        "ilce_sec": "Select District...",
        "mahalle": "🏘️ Neighborhood",
        "mahalle_sec": "Select Neighborhood...",
        "once_ilce": "Select district first...",
        "m2": "📐 Net Area (m²)",
        "oda": "🚪 Room Count",
        "studyo": "1+0 (Studio)",
        "bes_arti": "5+1 and above",
        "yas": "🏗️ Building Age",
        "metro": "🚇 Close to Metro Line",
        "hesapla_btn": "💰 Calculate & Analyze Estimated Price",
        "uyari_secim": "⚠️ Please select a valid **District** and **Neighborhood** from the list first.",
        "adim2": "Valuation Report",
        "kpi_fiyat": "💰 Estimated Market Value",
        "kpi_fark": "vs. Neighborhood Avg.",
        "kpi_birim": "📏 Price per Net m²",
        "kpi_ort": "Average",
        "kpi_ilan": "Listings Analyzed",
        "grafik1_baslik": "Neighborhood Average Prices (Million TL)",
        "grafik2_baslik": "Area – Price Sensitivity Curve (Million TL)",
        "grafik2_seri": "Estimated Price (Million TL)",
        "grafik2_eksen": "Net m²",
        "teknik_baslik": "ℹ️ AI Model Technical Metrics",
        "teknik_egitim": "Training Set",
        "teknik_ilan": "listings",
        "teknik_r2": "Accuracy Score (R²)",
        "teknik_mae": "Mean Absolute Error (MAE)",
    },
}

# 3. ÜST BAŞLIK VE SAĞ ÜST DİL SEÇİCİ
ust_sol, ust_sag = st.columns([5, 1])
with ust_sag:
    dil_secimi = st.radio(
        "Dil / Language",
        options=["TR", "EN"],
        format_func=lambda x: "🇹🇷 Türkçe" if x == "TR" else "🇬🇧 English",
        horizontal=True,
        label_visibility="collapsed",
    )

T = DIL_PAKETI[dil_secimi]  # Seçili dilin metinlerini 'T' değişkenine aldık

with ust_sol:
    st.markdown(f"## {T['baslik']}")
    st.caption(T["alt_baslik"])


# 4. KAYITLI MODEL PAKETİNİ YÜKLEME
@st.cache_resource
def paketi_yukle():
    return joblib.load("ev_fiyat_modeli.pkl")


try:
    paket = paketi_yukle()
except FileNotFoundError:
    st.error(T["hata_pkl"])
    st.stop()

model = paket["model"]
egitim_sutunlari = paket["egitim_sutunlari"]
ilce_mahalle_haritasi = paket["ilce_mahalle_haritasi"]
mahalle_istatistikleri = paket["mahalle_istatistikleri"]
r2 = paket["r2"]
mae = paket["mae"]
ilan_sayisi = paket["ilan_sayisi"]

# 5. ANA EKRAN SEÇİM KUTUSU
with st.container(border=True):
    st.subheader(T["adim1"])

    col1, col2, col3 = st.columns(3)

    with col1:
        ilce_listesi = [T["ilce_sec"]] + list(ilce_mahalle_haritasi.keys())
        secilen_ilce = st.selectbox(T["ilce"], ilce_listesi, index=0)

        if secilen_ilce != T["ilce_sec"]:
            mahalle_listesi = [T["mahalle_sec"]] + ilce_mahalle_haritasi[
                secilen_ilce
            ]
        else:
            mahalle_listesi = [T["once_ilce"]]

        secilen_mahalle = st.selectbox(T["mahalle"], mahalle_listesi)

    with col2:
        m2 = st.slider(T["m2"], min_value=35, max_value=350, value=100, step=5)
        oda_secenekleri = {
            T["studyo"]: 1,
            "1+1": 2,
            "2+1": 3,
            "3+1": 4,
            "4+1": 5,
            T["bes_arti"]: 6,
        }
        secilen_oda_etiket = st.selectbox(
            T["oda"], list(oda_secenekleri.keys()), index=3
        )

    with col3:
        yas = st.slider(T["yas"], min_value=0, max_value=40, value=5, step=1)
        st.write("")
        metro_durum = st.toggle(T["metro"], value=True)

    hesapla_butonu = st.button(
        T["hesapla_btn"],
        type="primary",
        use_container_width=True,
    )

# Geçerli seçim kontrolü (Her iki dildeki varsayılan metinleri kontrol eder)
gecersiz_ilceler = {DIL_PAKETI["TR"]["ilce_sec"], DIL_PAKETI["EN"]["ilce_sec"]}
gecersiz_mahalleler = {
    DIL_PAKETI["TR"]["mahalle_sec"],
    DIL_PAKETI["EN"]["mahalle_sec"],
    DIL_PAKETI["TR"]["once_ilce"],
    DIL_PAKETI["EN"]["once_ilce"],
}

if hesapla_butonu:
    if (
        secilen_ilce in gecersiz_ilceler
        or secilen_mahalle in gecersiz_mahalleler
    ):
        st.warning(T["uyari_secim"])
        st.session_state["hesaplandi"] = False
    else:
        st.session_state["hesaplandi"] = True

# 6. SONUÇ KARTLARI VE GRAFİKLER
if (
    st.session_state.get("hesaplandi", False)
    and secilen_ilce not in gecersiz_ilceler
    and secilen_mahalle not in gecersiz_mahalleler
):
    st.divider()
    st.subheader(f"2️⃣ {secilen_ilce} / {secilen_mahalle} {T['adim2']}")

    birlesik_konum = f"{secilen_ilce} - {secilen_mahalle}"
    toplam_oda = oda_secenekleri[secilen_oda_etiket]
    metro = 1 if metro_durum else 0

    yeni_ev = pd.DataFrame(
        [[birlesik_konum, m2, toplam_oda, yas, metro]],
        columns=[
            "Ilce_Mahalle",
            "m² (Net)",
            "toplam_oda",
            "bina_yasi_sayi",
            "Metro",
        ],
    )
    yeni_ev_encoded = pd.get_dummies(yeni_ev, columns=["Ilce_Mahalle"])
    yeni_ev_hazir = yeni_ev_encoded.reindex(
        columns=egitim_sutunlari, fill_value=0
    )

    tahmin = model.predict(yeni_ev_hazir)[0]
    m2_birim_fiyat = tahmin / m2

    mahalle_satiri = mahalle_istatistikleri[
        (mahalle_istatistikleri["District"] == secilen_ilce)
        & (mahalle_istatistikleri["Neighborhood"] == secilen_mahalle)
    ].iloc[0]

    mahalle_ort = mahalle_satiri["ortalama"]
    mahalle_ilan_sayisi = int(mahalle_satiri["ilan_sayisi"])
    fark_yuzde = ((tahmin - mahalle_ort) / mahalle_ort) * 100

    kpi1, kpi2, kpi3 = st.columns(3)
    with kpi1:
        st.metric(
            label=T["kpi_fiyat"],
            value=f"{tahmin:,.0f} TL",
            delta=f"{fark_yuzde:+.1f}% ({T['kpi_fark']})",
        )
    with kpi2:
        st.metric(
            label=T["kpi_birim"],
            value=f"{m2_birim_fiyat:,.0f} TL / m²",
            delta=f"{m2} m² • {secilen_oda_etiket}",
            delta_color="off",
        )
    with kpi3:
        st.metric(
            label=f"🏘️ {secilen_mahalle} {T['kpi_ort']}",
            value=f"{mahalle_ort:,.0f} TL",
            delta=f"{mahalle_ilan_sayisi} {T['kpi_ilan']}",
            delta_color="off",
        )

    st.write("")

    grafik_col1, grafik_col2 = st.columns(2)

    with grafik_col1:
        with st.container(border=True):
            st.markdown(f"**📊 {secilen_ilce} {T['grafik1_baslik']}**")
            ilce_ozet = (
                mahalle_istatistikleri[
                    mahalle_istatistikleri["District"] == secilen_ilce
                ]
                .set_index("Neighborhood")["ortalama"]
                .sort_values(ascending=False)
                / 1_000_000
            )
            st.bar_chart(ilce_ozet.head(15), color="#2563EB", height=320)

    with grafik_col2:
        with st.container(border=True):
            st.markdown(f"**📈 {secilen_mahalle} {T['grafik2_baslik']}**")
            m2_araligi = np.arange(40, 260, 15)
            sim_veriler = pd.DataFrame({
                "Ilce_Mahalle": [birlesik_konum] * len(m2_araligi),
                "m² (Net)": m2_araligi,
                "toplam_oda": [toplam_oda] * len(m2_araligi),
                "bina_yasi_sayi": [yas] * len(m2_araligi),
                "Metro": [metro] * len(m2_araligi),
            })
            sim_encoded = pd.get_dummies(
                sim_veriler, columns=["Ilce_Mahalle"]
            ).reindex(columns=egitim_sutunlari, fill_value=0)
            sim_tahminler = model.predict(sim_encoded) / 1_000_000

            egri_df = pd.DataFrame(
                {T["grafik2_seri"]: sim_tahminler}, index=m2_araligi
            )
            egri_df.index.name = T["grafik2_eksen"]
            st.area_chart(egri_df, color="#10B981", height=320)

    with st.expander(T["teknik_baslik"]):
        st.write(
            f"**{T['teknik_egitim']}:** {ilan_sayisi:,} {T['teknik_ilan']} | "
            f"**{T['teknik_r2']}:** {r2:.2f} | "
            f"**{T['teknik_mae']}:** ±{mae:,.0f} TL"
        )