import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

print("1/4 - Veri seti okunuyor ve temizleniyor...")
df = pd.read_csv("istanbul_house_prices_oct2026_clean_sile_plus.csv", sep=";")

secilen_sutunlar = [
    "District",
    "Neighborhood",
    "m² (Net)",
    "Number of rooms",
    "Building Age",
    "Metro",
    "Price",
]
df = df[secilen_sutunlar].dropna().copy()


def bina_yasi_temizle(yas):
    yas = str(yas).strip()
    if yas == "0":
        return 0
    elif "-" in yas:
        parcalar = yas.split(" ")[0].split("-")
        return (int(parcalar[0]) + int(parcalar[1])) / 2
    elif "31" in yas:
        return 35
    try:
        return float(yas)
    except ValueError:
        return 10


def oda_sayisi_temizle(oda):
    oda = str(oda).strip()
    if "+" in oda:
        parcalar = oda.split("+")
        try:
            return int(parcalar[0]) + int(parcalar[1])
        except ValueError:
            return 3
    elif "Studio" in oda:
        return 1
    return 3


df["bina_yasi_sayi"] = df["Building Age"].apply(bina_yasi_temizle)
df["toplam_oda"] = df["Number of rooms"].apply(oda_sayisi_temizle)

df = df[(df["Price"] >= 1_500_000) & (df["Price"] <= 50_000_000)]
df = df[(df["m² (Net)"] >= 30) & (df["m² (Net)"] <= 400)]
df["Ilce_Mahalle"] = df["District"] + " - " + df["Neighborhood"]

print("2/4 - Eğitim matrisleri hazırlanıyor...")
X_ham = df[["Ilce_Mahalle", "m² (Net)", "toplam_oda", "bina_yasi_sayi", "Metro"]]
X = pd.get_dummies(X_ham, columns=["Ilce_Mahalle"])
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("3/4 - Yapay zeka modeli eğitiliyor...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

test_tahminleri = model.predict(X_test)
r2 = r2_score(y_test, test_tahminleri)
mae = mean_absolute_error(y_test, test_tahminleri)

# Arayüzde grafik çizmek için gereken hafif özet tabloları da paketliyoruz
# Böylece arayüzün 26.000 satırlık ham CSV'yi açmasına hiç gerek kalmayacak!
ilce_mahalle_haritasi = {}
for ilce in sorted(df["District"].unique()):
    ilce_mahalle_haritasi[ilce] = sorted(
        df[df["District"] == ilce]["Neighborhood"].unique()
    )

mahalle_istatistikleri = (
    df.groupby(["District", "Neighborhood"])["Price"]
    .agg(ortalama="mean", ilan_sayisi="count")
    .reset_index()
)

paket = {
    "model": model,
    "egitim_sutunlari": list(X.columns),
    "ilce_mahalle_haritasi": ilce_mahalle_haritasi,
    "mahalle_istatistikleri": mahalle_istatistikleri,
    "r2": r2,
    "mae": mae,
    "ilan_sayisi": len(X_train),
}

print("4/4 - Eğitilmiş model diske kaydediliyor...")
joblib.dump(paket, "ev_fiyat_modeli.pkl", compress=3)

print("\n✅ İŞLEM TAMAMLANDI!")
print(f"Oluşturulan dosya: ev_fiyat_modeli.pkl")
print(f"Başarı Skoru (R²): {r2:.2f} | Ortalama Sapma: ±{mae:,.0f} TL")