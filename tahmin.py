import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

print("Veri seti yükleniyor ve işleniyor...")

# 1. VERİ SETİNİ OKUMA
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


# 2. METİN SÜTUNLARINI SAYIYA ÇEVİRME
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

# Uç değer (Outlier) temizliği
df = df[(df["Price"] >= 1_500_000) & (df["Price"] <= 50_000_000)]
df = df[(df["m² (Net)"] >= 30) & (df["m² (Net)"] <= 400)]

# Farklı ilçelerdeki aynı isimli mahallelerin (örn: Cumhuriyet Mah.) karışmasını önlüyoruz
df["Ilce_Mahalle"] = df["District"] + " - " + df["Neighborhood"]

# 3. GİRİŞ (X) VE ÇIKIŞ (y) MATRİSLERİNİ HAZIRLAMA
X_ham = df[["Ilce_Mahalle", "m² (Net)", "toplam_oda", "bina_yasi_sayi", "Metro"]]
X = pd.get_dummies(X_ham, columns=["Ilce_Mahalle"])
y = df["Price"]

egitim_sutunlari = X.columns
mevcut_ilceler = sorted(df["District"].unique())

# 4. EĞİTİM VE TEST AYRIMI
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. MODELİ EĞİTME (Mahalle sütunları eklendiği için matris genişledi, 15-25 sn sürebilir)
print(
    "Model 25.000+ ilan ve 580+ mahalle üzerinde eğitiliyor (Lütfen bekleyin)..."
)
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 6. PERFORMANS ÖLÇÜMÜ
test_tahminleri = model.predict(X_test)
r2 = r2_score(y_test, test_tahminleri)
mae = mean_absolute_error(y_test, test_tahminleri)

print("\n" + "=" * 50)
print(f"Eğitilen İlan Sayısı : {len(X_train):,} ev")
print(f"Başarı Skoru (R²)    : {r2:.2f}")
print(f"Ortalama Hata (MAE)  : ±{mae:,.0f} TL")
print("=" * 50)

def sayi_al(soru_metni, tam_sayi=False):
    while True:
        giris = input(soru_metni).strip().replace(",", ".")
        if not giris:
            print("UYARI: Bu alanı boş bırakamazsınız, lütfen bir sayı yazın.")
            continue
        try:
            return int(float(giris)) if tam_sayi else float(giris)
        except ValueError:
            print("HATA: Geçersiz giriş! Lütfen sadece sayı girin (Örn: 5).")


# 7. CANLI FİYAT TAHMİN SORGUSU
while True:
    print("\n--- İSTANBUL MAHALLE BAZLI EV FİYAT HESAPLAYICI ---")
    ilce = input("1. İlçe adı (Örn: Kadıköy, Şile) [Çıkış: q]: ").strip()

    if ilce.lower() == "q":
        print("Çıkış yapıldı.")
        break

    eslesen_ilce = next(
        (i for i in mevcut_ilceler if i.lower() == ilce.lower()), None
    )
    if not eslesen_ilce:
        print(
            f"UYARI: '{ilce}' bulunamadı. Örnekler: {', '.join(mevcut_ilceler[:8])}..."
        )
        continue

    ilce_mahalleleri = sorted(
        df[df["District"] == eslesen_ilce]["Neighborhood"].unique()
    )
    print(f"\n{eslesen_ilce} içindeki bazı mahalleler:")
    print(", ".join(ilce_mahalleleri[:12]))
    if len(ilce_mahalleleri) > 12:
        print(f"... (Toplam {len(ilce_mahalleleri)} mahalle mevcut)")

    mahalle_giris = input(
        "2. Mahalle adı (Tam adını veya ilk kelimesini yazın): "
    ).strip()
    eslesen_mahalle = next(
        (m for m in ilce_mahalleleri if mahalle_giris.lower() in m.lower()),
        None,
    )

    if not eslesen_mahalle:
        print(
            f"UYARI: '{mahalle_giris}' mahallesi {eslesen_ilce} içinde bulunamadı!"
        )
        continue

    # Artık boş Enter veya virgüllü sayı (örn: 95,5) girilse bile program başa sarmayacak
    m2 = sayi_al("3. Net Metrekare (örn: 100): ", tam_sayi=False)
    oda = sayi_al(
        "4. Toplam Oda Sayısı (Örn: 3+1 için 4, 2+1 için 3): ", tam_sayi=True
    )
    yas = sayi_al("5. Bina Yaşı (örn: 5): ", tam_sayi=False)

    metro_giris = (
        input("6. Metroya yakın mı? (e: Evet / h: Hayır): ").strip().lower()
    )
    metro = 1 if metro_giris == "e" else 0

    birlesik_konum = f"{eslesen_ilce} - {eslesen_mahalle}"
    yeni_ev = pd.DataFrame(
        [[birlesik_konum, m2, oda, yas, metro]],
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
    metro_durum = "Metroya Yakın" if metro == 1 else "Metroya Uzak"

    print("\n" + "*" * 50)
    print(f"Konum   : {eslesen_ilce} / {eslesen_mahalle} ({metro_durum})")
    print(f"Özellik : {m2} m² | {oda} Oda | {yas} Yaş")
    print(f"TAHMİNİ DEĞER: {tahmin:,.0f} TL")
    print("*" * 50)