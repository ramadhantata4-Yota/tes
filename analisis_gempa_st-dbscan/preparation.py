"""
preparation.py -- satu berkas untuk membersihkan dataset gempa (Unsupervised Learning).

Tidak ada pembagian data latih/uji: seluruh katalog dibersihkan SEKALI lalu dipakai utuh pada
semua skenario DBSCAN dan ST-DBSCAN. Setiap tahap dicatat jumlah barisnya.

Pemakaian:
    from preparation import prepare
    data_bersih, log = prepare(df_mentah)
"""
import pandas as pd

MIN_MAG = 4.0
T0 = "2008-11-01"                              # acuan fitur waktu t_hari
T_AKHIR = "2023-04-15 23:59:59"                # batas akhir periode penelitian (proposal)
LAT_RANGE = (-11.0, 6.0)                       # kotak wilayah Indonesia
LON_RANGE = (95.0, 141.0)

KEEP = ["eventID", "datetime", "latitude", "longitude", "magnitude", "depth", "location"]
ALIAS = {"eventid": "eventID", "event_id": "eventID", "datetime": "datetime", "time": "datetime",
         "latitude": "latitude", "lat": "latitude", "longitude": "longitude", "lon": "longitude",
         "magnitude": "magnitude", "mag": "magnitude", "depth": "depth",
         "location": "location", "place": "location"}


def standardize_columns(df):
    """Ambil hanya atribut yang dipakai penelitian dan samakan namanya."""
    ren = {c: ALIAS[c.strip().lower()] for c in df.columns if c.strip().lower() in ALIAS}
    df = df.rename(columns=ren)
    hilang = [c for c in KEEP if c not in df.columns]
    if hilang:
        raise KeyError(f"Kolom wajib tidak ditemukan: {hilang}")
    return df[KEEP].copy()


def prepare(df_raw, min_mag=MIN_MAG):
    """Kembalikan (data_bersih, log_tahap)."""
    log = []

    def catat(tahap, d, sebelum):
        log.append({"Tahap": tahap, "Baris": len(d), "Dibuang": 0 if sebelum is None else sebelum - len(d)})
        return len(d)

    df = standardize_columns(df_raw)
    n = catat("1. Data masuk preparation (7 atribut terpakai)", df, None)

    # 2. Konversi tipe data (ISO-8601 agar catatan tanpa pecahan detik tetap terbaca)
    df["datetime"] = pd.to_datetime(df["datetime"], format="ISO8601", utc=True, errors="coerce")
    for c in ["latitude", "longitude", "magnitude", "depth"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n = catat("2. Konversi tipe data (waktu ISO-8601, numerik)", df, n)

    df = df[df["datetime"].notna()]
    n = catat("3. Hapus waktu tidak terbaca", df, n)

    df = df[df["datetime"].between(pd.Timestamp(T0, tz="UTC"), pd.Timestamp(T_AKHIR, tz="UTC"))]
    n = catat("4. Saring periode penelitian (1 Nov 2008 - 15 Apr 2023)", df, n)

    df = df.dropna(subset=["latitude", "longitude"])
    n = catat("5. Hapus koordinat kosong", df, n)

    df = df.dropna(subset=["magnitude"])
    n = catat("6. Hapus magnitudo kosong", df, n)

    df = df[df["magnitude"] >= min_mag]
    n = catat(f"7. Saring magnitudo >= {min_mag}", df, n)

    df = df[df["latitude"].between(*LAT_RANGE) & df["longitude"].between(*LON_RANGE)]
    n = catat("8. Saring batas wilayah Indonesia", df, n)

    df = df[df["depth"].notna() & (df["depth"] >= 0)]
    n = catat("9. Hapus kedalaman kosong/negatif", df, n)

    df = df.drop_duplicates(subset=["eventID"]).drop_duplicates(subset=["datetime", "latitude", "longitude"])
    n = catat("10. Hapus duplikat (eventID dan waktu+koordinat)", df, n)

    df = df.sort_values("datetime").reset_index(drop=True)
    t0 = pd.Timestamp(T0, tz="UTC")
    df["t_hari"] = (df["datetime"] - t0).dt.total_seconds() / 86400.0
    catat("11. Urutkan menurut waktu & buat fitur t_hari", df, n)

    return df, pd.DataFrame(log)
