import streamlit as st
import pandas as pd
import numpy as np
import os
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

# -------------------------
# CONFIG
# -------------------------
st.set_page_config(page_title="Dashboard Saham BUMN", page_icon="📈", layout="wide")
DATA_FOLDER = "data_saham_bumn"
os.makedirs(DATA_FOLDER, exist_ok=True)

TICKERS = ['BBRI.JK', 'BBNI.JK', 'BMRI.JK', 'BBTN.JK']
BANK_CODES = [t.replace(".JK", "") for t in TICKERS]
CSV_FILES = {bank: os.path.join(DATA_FOLDER, f"{bank}_2014_2024.csv") for bank in BANK_CODES}
MASTER_CSV = os.path.join(DATA_FOLDER, "combined_2014_2024.csv")

BANK_ICONS = {
    "BBRI": "BBRI",
    "BBNI": "BBNI",
    "BMRI": "BMandiri",
    "BBTN": "BBTN"
}

BANK_COLORS = {
    'BBRI': "#080BB5", 
    'BBNI': "#025A3E",
    'BMRI': '#FFB700', 
    'BBTN': "#EC080F"

}

# Tambahkan TOOLTIP_DATA di bawah BANK_COLORS
TOOLTIP_DATA = {
    'Open': "Tipe: float64. Harga saham saat pasar dibuka pada hari itu.",
    'High': "Tipe: float64. Harga tertinggi yang dicapai saham selama perdagangan.",
    'Low': "Tipe: float64. Harga terendah yang dicapai saham selama perdagangan.",
    'Close': "Tipe: float64. Harga terakhir saham sebelum pasar ditutup.",
    'Adj Close': "Tipe: float64. Nilai riil saham setelah penyesuaian korporasi (dividen, stock split, dll).",
    'Volume': "Tipe: int64. Menggambarkan tingkat aktivitas transaksi saham.",
}

# -------------------------
# HELPERS
# -------------------------
def flatten_multiindex_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Meratakan kolom MultiIndex (jika ada) menjadi satu string."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [' '.join([str(x) for x in col]).strip() for col in df.columns]
    else:
        df.columns = [str(c) for c in df.columns]
    return df

def clean_chart_layout(fig, title="", y_title=""):
    """Menerapkan prinsip Data-Ink Ratio: Hapus grid berlebih, perjelas label."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        template="plotly_white",
        hovermode="x unified",
        height=400,
        margin=dict(t=40, b=40, l=40, r=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title="")
    )
    fig.update_xaxes(showgrid=False, title="") # Hapus grid vertikal (Visual Noise)
    fig.update_yaxes(showgrid=True, gridcolor='#eee', title=y_title)
    return fig

def detect_price_col(df: pd.DataFrame) -> Optional[str]:
    """Mendeteksi kolom harga utama (Adj Close, lalu Close, lalu numerik pertama)."""
    cols = [str(c).lower().replace(" ", "") for c in df.columns]
    mapping = dict(zip(cols, df.columns))
    for name in ("adjclose", "adj_close", "close"):
        if name in mapping:
            return mapping[name]
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            return c
    return None

def safe_read_csv(path: str) -> Optional[pd.DataFrame]:
    """Membaca CSV dengan aman, mencoba parse 'Date' sebagai index."""
    try:
        return pd.read_csv(path, parse_dates=['Date'], index_col='Date')
    except Exception:
        try:
            return pd.read_csv(path)
        except Exception:
            return None

# -------------------------
# SCRAPING & SAVE
# -------------------------
def scrape_and_save(tickers: List[str] = TICKERS, start: str = "2014-01-01", end: str = "2024-12-31") -> bool:
    """Download dari yfinance dan simpan per-bank CSV + master CSV."""
    st.info("🔄 Mengunduh data dari Yahoo Finance...")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=False)
    
    if raw is None or raw.empty:
        st.error("Gagal mendownload data.")
        return False
        
    raw = raw.reset_index()
    saved = []
    
    for ticker in tickers:
        bank = ticker.replace(".JK", "")
        try:
            if isinstance(raw.columns, pd.MultiIndex) or any(isinstance(c, tuple) for c in raw.columns):
                df = pd.DataFrame({
                    "Date": raw["Date"],
                    "Open": raw["Open"][ticker],
                    "High": raw["High"][ticker],
                    "Low": raw["Low"][ticker],
                    "Close": raw["Close"][ticker],
                    "Adj Close": raw["Adj Close"][ticker],
                    "Volume": raw["Volume"][ticker],
                })
            else:
                tmp = raw.copy()
                tmp.columns = [str(c) for c in tmp.columns]
                def find_col(pref):
                    pref_s = pref.replace(" ", "").lower()
                    for c in tmp.columns:
                        if pref_s in c.lower().replace(" ", "") and bank.lower() in c.lower():
                            return c
                    for c in tmp.columns:
                        if pref_s in c.lower().replace(" ", ""):
                            return c
                    return None
                df = pd.DataFrame({
                    "Date": tmp["Date"],
                    "Open": tmp.get(find_col("open") or "Open"),
                    "High": tmp.get(find_col("high") or "High"),
                    "Low": tmp.get(find_col("low") or "Low"),
                    "Close": tmp.get(find_col("close") or "Close"),
                    "Adj Close": tmp.get(find_col("adj close") or find_col("adjclose") or "Adj Close"),
                    "Volume": tmp.get(find_col("volume") or "Volume"),
                })
            
            df = df.dropna().set_index("Date")
            df.to_csv(CSV_FILES[bank])
            saved.append(bank)
        except Exception as e:
            st.warning(f"Gagal memproses/menyimpan {bank}: {e}")
    
    all_list = []
    for b in saved:
        d = safe_read_csv(CSV_FILES[b])
        if d is not None:
            d2 = d.reset_index()
            d2['Bank'] = b
            all_list.append(d2)
            
    if all_list:
        pd.concat(all_list, ignore_index=True).to_csv(MASTER_CSV, index=False)
        st.success(f"Selesai mengunduh & menyimpan: {', '.join(saved)}")
        return True
    else:
        st.error("Gagal membuat master CSV.")
        return False

# -------------------------
# LOAD CSV (cached)
# -------------------------
@st.cache_data
def load_all_csvs() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Memuat semua CSV individu ke dict dan CSV gabungan ke DataFrame."""
    datasets = {}
    all_rows = []
    for bank, path in CSV_FILES.items():
        if os.path.exists(path):
            df = safe_read_csv(path)
            if df is not None:
                df = df.dropna() 
                df = df.drop_duplicates()
                datasets[bank] = df
                tmp = df.copy().reset_index()
                tmp['Bank'] = bank
                all_rows.append(tmp)
                
    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True)
    else:
        combined = pd.DataFrame()
        
    return datasets, combined

# -------------------------
# METRIC CALCULATION
# -------------------------
# -------------------------
# METRIC CALCULATION (SUDAH DIPERBAIKI)
# -------------------------
@st.cache_data
def get_all_metrics(_datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Menghitung semua metrik (Return, Vol, CumReturn) SATU KALI."""
    metrics_list = []
    for bank, dfb in _datasets.items():
        if dfb is None or dfb.empty: continue
        pc = detect_price_col(dfb)
        if pc is None: continue
        df = dfb.copy()
        df[pc] = pd.to_numeric(df[pc], errors='coerce')
        df = df.dropna(subset=[pc])
        
        df['Return'] = df[pc].pct_change()
        
        # <<< BARIS KRUSIAL VOLATILITAS DITAMBAHKAN KEMBALI >>>
        df['Volatility_30d'] = df['Return'].rolling(window=30).std() * np.sqrt(252)
        
        df['Cumulative_Return'] = (1 + df['Return']).cumprod()
        df['Daily_Return_Pct'] = df['Return'] * 100
        df['Harga'] = df[pc]
        
        # Memastikan Volatilitas 30d disertakan dalam dropna subset
        df = df.dropna(subset=['Return', 'Volatility_30d', 'Cumulative_Return', 'Daily_Return_Pct'])
        df = df.reset_index()
        df['Bank'] = bank
        metrics_list.append(df)
    return pd.concat(metrics_list, ignore_index=True) if metrics_list else pd.DataFrame()
# -------------------------
# OUTLIER DETECTION
# -------------------------
def outliers_zscore(series: pd.Series, thresh: float = 3.0) -> pd.Series:
    """Mendeteksi outlier menggunakan Z-score."""
    s = series.dropna().astype(float)
    if len(s) < 2:
        return pd.Series(dtype=float)
    z = np.abs(stats.zscore(s))
    return s[z > thresh]

# -------------------------
# UI: Sidebar
# -------------------------
with st.sidebar:
    # 1. Header & Logo
    st.header("📊Dashboard Analisis Saham Bank BUMN (2014-2024)")
    st.caption("Analisis Saham Bank BUMN Indonesia")
    st.markdown("---")

    # 2. About / Deskripsi
    st.subheader("ℹ️ Tentang Dashboard")
    st.info(
        """
        Dashboard ini memvisualisasikan kinerja historis 4 Bank BUMN terbesar 
        (BBRI, BBNI, BMRI, BBTN) dari tahun 2014 hingga 2024.
        
        **Data Source:** Yahoo Finance
        """
    )
    
    # 4. Profil Pembuat
    st.subheader("👤 Author")
    st.markdown("**Kelompok KARASUNO**")
    st.markdown("Universitas Singaperbangsa Karawang")
    
    st.markdown("---")
    
    # 5. Disclaimer
    st.caption(
        "⚠️ **Disclaimer:** Dashboard ini dibuat untuk tujuan edukasi dan analisis akademik. "

    )

# -------------------------
# MAIN APP: DATA LOADING
# -------------------------
datasets = {}
combined_raw = pd.DataFrame()

datasets, combined_raw = load_all_csvs()
if combined_raw.empty:
    st.info("CSV tidak ditemukan — akan otomatis mengunduh data pertama kali.")
    ok = scrape_and_save()
    if not ok:
        st.error("Scraping gagal; tidak ada data.")
        st.stop()
    load_all_csvs.clear()
    datasets, combined_raw = load_all_csvs()

if combined_raw is None or combined_raw.empty:
    st.error("Tidak ada data untuk divisualisasikan. Pastikan CSV tersedia atau lakukan Update Data.")
    st.stop()
    
df_metrics = get_all_metrics(datasets)

# -------------------------
# LAYOUT: Judul, Filter Interaktif & KPI Dinamis
# -------------------------
st.title("📈 Dashboard Analisis Saham Bank BUMN (2014-2024)")
st.markdown("Dibuat oleh **KARASUNO**")
st.markdown("---")

filter_col1, filter_col2 = st.columns(2) 

with filter_col1:
    bank_options = sorted(combined_raw['Bank'].unique())
    selected_banks = st.multiselect("Pilih bank", bank_options, default=bank_options)

with filter_col2:
    combined_raw['Date'] = pd.to_datetime(combined_raw['Date'])
    date_min_limit = combined_raw['Date'].min().date()
    date_max_limit = combined_raw['Date'].max().date()
    
    # --- PILIHAN PRESET WAKTU (Dropdown) ---
    time_preset = st.selectbox(
        "⏳ Pilih Rentang Waktu:",
        options=[
            "Semua Waktu (All Time)",  # Opsi Baru & Default
            "📅 Custom (Pilih Manual)"
        ],
        index=0  # Default ke "Semua Waktu"
    )

    # --- LOGIKA KONVERSI PRESET KE TANGGAL ---
    if time_preset == "Semua Waktu (All Time)":
        start_date = date_min_limit
        end_date = date_max_limit
                
        
    else: # Jika pilih "Custom" -> Munculkan Date Input Manual
        custom_input = st.date_input(
            "Tentukan Tanggal Spesifik:",
            value=[date_min_limit, date_max_limit],
            min_value=date_min_limit,
            max_value=date_max_limit
        )
        if len(custom_input) == 2:
            start_date, end_date = custom_input
        else:
            # Fallback jika user baru klik satu tanggal
            start_date, end_date = date_min_limit, date_max_limit

    # Validasi batas bawah data (cegah error jika preset melebihi data awal)
    if start_date < date_min_limit:
        start_date = date_min_limit

    # Set variabel final 'date_range' agar nyambung dengan logika bawah
    date_range = [start_date, end_date]

    # Info kecil untuk user
    if time_preset != "📅 Custom (Pilih Manual)":
        st.caption(f"Menampilkan: {start_date} s.d {end_date}")

# Validasi Final (Sesuai kode asli Anda)
if len(date_range) != 2:
    st.warning("Silakan pilih rentang tanggal yang valid (awal dan akhir).")
    st.stop()

date_mask_raw = (combined_raw['Date'].dt.date >= date_range[0]) & (combined_raw['Date'].dt.date <= date_range[1])
bank_mask_raw = combined_raw['Bank'].isin(selected_banks)
df_filtered_raw = combined_raw[bank_mask_raw & date_mask_raw].copy()

df_metrics['Date'] = pd.to_datetime(df_metrics['Date'])
date_mask_metrics = (df_metrics['Date'].dt.date >= date_range[0]) & (df_metrics['Date'].dt.date <= date_range[1])
bank_mask_metrics = df_metrics['Bank'].isin(selected_banks)
df_filtered_metrics = df_metrics[bank_mask_metrics & date_mask_metrics].copy()

if df_filtered_raw.empty or df_filtered_metrics.empty:
    st.warning("Tidak ada data di rentang dan pemilihan bank yang diberikan.")
    st.stop()
    
st.markdown("---")
total_rows_filtered = f"{len(df_filtered_raw):,}"
st.metric(label="📄 Total Baris Data (Hasil Filter)", value=total_rows_filtered)
st.markdown("---")

# -------------------------
# TABS: EDA / Charts / Hist / Outliers / Recommendation
# -------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Data & EDA", 
    "📈 Charts (Trend/Vol/Returns)", 
    "📦 Hist", 
    "🚨 Outliers & Extreme", 
    "💡 Recommendation"
])

with tab1:
    st.subheader("1. Sample Data Mentah (Filtered)")
    st.dataframe(df_filtered_raw, use_container_width=True) 
    st.markdown("---")

    # === EXPANDER DEFINISI ===
    with st.expander("❓ Klik untuk melihat Deskripsi & Makna Setiap Kolom"):
        definitions_df = pd.DataFrame([
            {'Kolom': 'Open', 'Makna & Tipe Data': 'Harga saat pasar dibuka. (Tipe: float64)'},
            {'Kolom': 'High', 'Makna & Tipe Data': 'Harga tertinggi yang dicapai saham selama perdagangan. (Tipe: float64)'},
            {'Kolom': 'Low', 'Makna & Tipe Data': 'Harga terendah yang dicapai saham selama perdagangan. (Tipe: float64)'},
            {'Kolom': 'Close', 'Makna & Tipe Data': 'Harga terakhir saham sebelum pasar ditutup. (Tipe: float64)'},
            {'Kolom': 'Adj Close', 'Makna & Tipe Data': 'Nilai riil saham setelah penyesuaian korporasi (dividen, stock split). (Tipe: float64)'},
            {'Kolom': 'Volume', 'Makna & Tipe Data': 'Menggambarkan tingkat aktivitas transaksi saham. (Tipe: int64)'},
        ])
        st.table(definitions_df.set_index('Kolom')) 
    # ========================================================
    
    st.subheader("2. Statistik Deskriptif (Per Bank)")
    st.caption("Statistik di bawah ini dihitung berdasarkan rentang waktu yang Anda pilih di filter atas.")

    for bank_code in selected_banks:
        if bank_code in datasets:
            df_bank = datasets[bank_code].copy() 
            
            if 'Date' in df_bank.columns:
                df_bank = df_bank.set_index('Date')
            
            start_date, end_date = date_range 
            df_bank = df_bank.loc[start_date.strftime('%Y-%m-%d'):end_date.strftime('%Y-%m-%d')]

            if df_bank.empty:
                st.warning(f"Tidak ada data untuk {bank_code} dalam rentang ini.")
                continue

            desc = df_bank.describe(include=[np.number]).T
            desc['median'] = df_bank.median(numeric_only=True)
            
            cols_to_show = ["count", "mean", "median", "std", "min", "max"]
            stats_df = desc[cols_to_show].dropna(how='all')
            
            st.markdown(f"#### Statistik Deskriptif - {BANK_ICONS.get(bank_code, bank_code)}")
            st.dataframe(
                stats_df.style.background_gradient(cmap='Blues').format('{:.2f}'),
                use_container_width=True
            )
            
            st.caption(f"Total baris data yang dianalisis: {len(df_bank):,} baris.")
            
with tab2:
    # -------------------------------------
    # 1. TREN HARGA (Harga Nominal)
    # -------------------------------------
    st.subheader("1. Tren Harga Saham (Harga Nominal)")
    price_col = detect_price_col(df_filtered_raw)
    
    fig_price = px.line(
        df_filtered_raw, 
        x='Date', 
        y=price_col, 
        color='Bank', 
        title=f"Tren Harga ({price_col})",
        color_discrete_map=BANK_COLORS
    )
    fig_price.update_layout(
        hovermode="x unified", 
        template="plotly_white", 
        height=520,
        xaxis_title="", # Dihapus agar bersih
        yaxis_title="Harga (IDR)"
    )
    fig_price.update_traces(hovertemplate="<b>%{data.name}</b><br>Tanggal: %{x|%Y-%m-%d}<br>Harga: Rp %{y:,.0f}<extra></extra>")
    fig_price.update_yaxes(tickprefix="Rp ")
    fig_price.update_xaxes(dtick=None, tickformat="%Y") # Menggunakan tick format otomatis
    st.plotly_chart(fig_price, use_container_width=True)

    st.markdown("---")

    # -------------------------------------
    # 2. VOLATILITAS (RISIKO) - CHART BARU
    # -------------------------------------
    st.subheader("2. Volatilitas 30-Hari (Risiko)")
    
    fig_volatility = px.line(
        df_filtered_metrics, 
        x='Date', 
        y='Volatility_30d', # Menggunakan Volatilitas dari metrik
        color='Bank',
        title="Volatilitas Tahunan Bergulir (30 Hari)",
        color_discrete_map=BANK_COLORS
    )
    # Garis 0.0 penting untuk konteks risiko
    fig_volatility.add_hline(y=0, line_width=1, line_dash="dash", line_color="gray")
    
    fig_volatility.update_layout(
        template="plotly_white", 
        height=500,
        xaxis_title="", 
        yaxis_title="Indeks Volatilitas (Std Dev)",
        hovermode="x unified"
    )
    fig_volatility.update_traces(hovertemplate="<b>%{data.name}</b><br>Tanggal: %{x|%Y-%m-%d}<br>Volatilitas: %{y:.3f}<extra></extra>")
    st.plotly_chart(fig_volatility, use_container_width=True)

    st.markdown("---")

    # -------------------------------------
    # 3. RETURN KUMULATIF (PROFIT) - CHART BARU
    # -------------------------------------
    st.subheader("3. Return Kumulatif (Kinerja Profit)")
    st.caption("Menunjukkan pertumbuhan investasi Rp 1 sejak periode awal.")
    
    fig_cumulative = px.line(
        df_filtered_metrics, 
        x='Date', 
        y='Cumulative_Return', 
        color='Bank', 
        title="Perbandingan Kinerja Kumulatif (Return Index)",
        color_discrete_map=BANK_COLORS
    )
    # Garis 1.0 penting untuk konteks (Break Even Point)
    fig_cumulative.add_hline(y=1, line_width=1, line_dash="dot", line_color="red") 
    
    fig_cumulative.update_layout(
        template="plotly_white", 
        height=500,
        xaxis_title="", 
        yaxis_title="Indeks Pertumbuhan (x Kali Lipat)",
        hovermode="x unified"
    )
    fig_cumulative.update_traces(hovertemplate="<b>%{data.name}</b><br>Tanggal: %{x|%Y-%m-%d}<br>Pertumbuhan: %{y:.2f}x<extra></extra>")
    st.plotly_chart(fig_cumulative, use_container_width=True)
    
    st.markdown("---")

with tab3:
    st.subheader("Distribusi Harga & Volume")
    
    # Filter kolom yang tersedia di dataframe
    cols = [c for c in ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume'] if c in df_filtered_raw.columns]
    
    for col in cols:
        # Membuat Histogram dengan Labels Tooltip yang dikustomisasi
        fig = px.histogram(
            df_filtered_raw, 
            x=col, 
            color='Bank', 
            barmode='overlay', 
            nbins=50, 
            color_discrete_map=BANK_COLORS,
            # === REVISI TOOLTIP DISINI ===
            # Mengganti nama kolom dinamis (col) -> 'Nilai (IDR)'
            # Mengganti keyword 'count' -> 'Frekuensi'
            labels={col: "Nilai (IDR)", "count": "Frekuensi"}
        )
        
        # Update layout sumbu
        fig.update_layout(
            title=f"Distribusi {col}", 
            template="plotly_white", 
            height=350,
            xaxis_title="Nilai (IDR)", 
            yaxis_title="Frekuensi"
        )
        
        st.plotly_chart(fig, use_container_width=True)

        
with tab4:
    st.subheader("Outlier detection (Z-score)")
    
    # === KONFIGURASI SMART THRESHOLD ===
    THRESHOLDS = {
        'BBTN': 3.0,
        'BBRI': 3.0, 
        'BBNI': 3.0, 
        'BMRI': 3.0
    }
    
    st.info("ℹ️ Analisis outlier menggunakan Z-Score 3 pada seluruh data.")
    
    outlier_summary = []
    
    for bank in selected_banks: 
        if bank not in datasets: continue
        
        # 1. Ambil Data Penuh
        df_full = datasets[bank].copy()
        pc = detect_price_col(df_full)
        if pc is None: continue

        df_full_raw = datasets[bank].copy()
        df_full[pc] = pd.to_numeric(df_full[pc], errors='coerce')
        df_clean = df_full.dropna(subset=[pc])
        
        # 2. Tentukan Threshold Khusus Bank ini
        current_zt = THRESHOLDS.get(bank, 3.0)
        
        # 3. Hitung
        outs = outliers_zscore(df_clean[pc], thresh=current_zt)
        
        # Simpan ringkasan
        outlier_summary.append({
            "Bank": bank, "PriceCol": pc, "Outliers": len(outs), "Total Data": len(df_clean)
        })
        
        # 4. Tampilkan Judul & Layout
        st.markdown(f"### {bank}")
        
        col_metric, col_viz = st.columns([1, 3])
        
        with col_metric:
            st.metric(
                label="Jumlah Kejadian Outlier",
                value=f"{len(outs)}",
                delta="Kejadian Ekstrem" if len(outs) > 0 else "Normal / Stabil",
                delta_color="inverse" if len(outs) > 0 else "normal"
            )
            st.caption(f"Z-Score Threshold: {current_zt}") 
            
            if len(outs) > 0:
                with st.expander("Lihat Tanggal Kejadian"):
                    st.dataframe(outs.to_frame("Harga").sort_index(), height=250)
            else:
                st.success(f"✅ Pergerakan harga stabil.")
        
        with col_viz:
            # Grafik selalu dibuat
            fig_out = go.Figure()
            color = BANK_COLORS.get(bank, 'blue')
            
            # Garis Harga
            fig_out.add_trace(go.Scatter(
                x=df_clean.index, y=df_clean[pc], 
                mode='lines', name='Harga Normal',
                line=dict(color=color, width=1.5), opacity=0.8,
                hovertemplate="Tanggal: %{x|%Y-%m-%d}<br>Harga: Rp %{y:,.0f}<extra></extra>"
            ))
            
            # Titik Outlier
            if len(outs) > 0:
                fig_out.add_trace(go.Scatter(
                    x=outs.index, y=outs.values, 
                    mode='markers', name='OUTLIER',
                    marker=dict(color='#D6001C', size=8, symbol='x'),
                    hovertemplate="<b>OUTLIER</b><br>Tanggal: %{x|%Y-%m-%d}<br>Harga: Rp %{y:,.0f}<extra></extra>"
                ))
                title_text = f"Peta Sebaran Outlier: {bank}"
            else:
                title_text = f"Tren Harga Historis: {bank}"
            
            fig_out = clean_chart_layout(fig_out, title=title_text, y_title="Harga (IDR)")
            st.plotly_chart(fig_out, use_container_width=True)
        
        st.markdown("---")

    all_trace_data = [] 
    st.subheader("2. Rekor Kenaikan & Penurunan Harian Terbesar")
    st.caption("Visualisasi ini menunjukkan pergerakan harga pada hari-hari ekstrem.")

    # --- Persiapan Data Ekstrem ---
    extremes_data = [] 
    all_trace_data = [] 
    for bank in selected_banks:
        if bank not in datasets: continue
        d_raw = datasets[bank].copy()
        pc = detect_price_col(d_raw)
        d_raw[pc] = pd.to_numeric(d_raw[pc], errors='coerce')
        d_raw['Ret'] = d_raw[pc].pct_change() * 100
        d_raw = d_raw.dropna(subset=['Ret'])
        
        if d_raw.empty: continue
        
        idxmax = d_raw['Ret'].idxmax()
        idxmin = d_raw['Ret'].idxmin()
        
        # Simpan untuk tabel
        extremes_data.append({
            "Bank": bank,
            "Max Spike": f"+{d_raw.loc[idxmax, 'Ret']:.2f}% ({idxmax.strftime('%Y-%m-%d')})",
            "Min Drop": f"{d_raw.loc[idxmin, 'Ret']:.2f}% ({idxmin.strftime('%Y-%m-%d')})"
        })
        
        # Simpan untuk plotting 
        all_trace_data.append({
            'Bank': bank,
            'Date': d_raw.index,
            'Price': d_raw[pc],
            'MaxSpikeDate': idxmax,
            'MaxSpikePrice': d_raw.loc[idxmax, pc],
            'MinDropDate': idxmin,
            'MinDropPrice': d_raw.loc[idxmin, pc],
            'MaxSpikeRet': d_raw.loc[idxmax, 'Ret'],
            'MinDropRet': d_raw.loc[idxmin, 'Ret'],
            'Color': BANK_COLORS.get(bank)
        })

    # === PLOT 1: LONJAKAN TERTINGGI (MAX SPIKE) ===
    if all_trace_data:
        st.markdown("#### Lonjakan Tertinggi (Max Spike) Seluruh Bank")
        fig_spike = go.Figure()
        
        for data in all_trace_data:
            # Garis Tren (Warna Bank, Pudar)
            fig_spike.add_trace(go.Scatter(
                x=data['Date'], y=data['Price'], mode='lines', name=data['Bank'],
                line=dict(color=data['Color'], width=1), opacity=0.5,
                showlegend=False,
                hovertemplate="Tanggal: %{x|%Y-%m-%d}<br>Harga: Rp %{y:,.0f}<extra></extra>"
            ))
            # Titik Marker Spike (Warna Merah/Hitam, Tebal)
            fig_spike.add_trace(go.Scatter(
                x=[data['MaxSpikeDate']], y=[data['MaxSpikePrice']], mode='markers',
                marker=dict(size=12, symbol='triangle-up', color='black', 
                            line=dict(width=2, color=data['Color'])),
                name=f"SPIKE {data['Bank']}",
                hovertemplate=f"<b>SPIKE {data['Bank']}</b><br>Tanggal: {data['MaxSpikeDate'].strftime('%Y-%m-%d')}<br>Return: +{data['MaxSpikeRet']:.2f}%<extra></extra>"
            ))

        fig_spike.update_layout(height=450, title="Perbandingan Hari Kenaikan Ekstrem", template="plotly_white")
        st.plotly_chart(fig_spike, use_container_width=True)
        
    # === PLOT 2: PENURUNAN TERDALAM (MAX DROP) ===
        st.markdown("#### Penurunan Terdalam (Max Drop) Seluruh Bank")
        fig_drop = go.Figure()

        for data in all_trace_data:
            # Garis Tren (Warna Bank, Pudar)
            fig_drop.add_trace(go.Scatter(
                x=data['Date'], y=data['Price'], mode='lines', name=data['Bank'],
                line=dict(color=data['Color'], width=1), opacity=0.5,
                showlegend=False,
                hovertemplate="Tanggal: %{x|%Y-%m-%d}<br>Harga: Rp %{y:,.0f}<extra></extra>"
            ))
            # Titik Marker Drop (Warna Hitam, Tebal)
            fig_drop.add_trace(go.Scatter(
                x=[data['MinDropDate']], y=[data['MinDropPrice']], mode='markers',
                marker=dict(size=12, symbol='triangle-down', color='black', 
                            line=dict(width=2, color=data['Color'])),
                name=f"DROP {data['Bank']}",
                hovertemplate=f"<b>DROP {data['Bank']}</b><br>Tanggal: {data['MinDropDate'].strftime('%Y-%m-%d')}<br>Return: {data['MinDropRet']:.2f}%<extra></extra>"
            ))

        fig_drop.update_layout(height=450, title="Perbandingan Hari Penurunan Ekstrem", template="plotly_white")
        st.plotly_chart(fig_drop, use_container_width=True)

    # --- Tabel Ringkasan ---
    st.markdown("#### Tabel Ringkasan Ekstrem")
    st.table(pd.DataFrame(extremes_data).set_index('Bank'))

with tab5:
    st.subheader("📑 Laporan Analisis & Rekomendasi Investasi")
    st.caption(f"Periode Analisis: {date_range[0].strftime('%d %B %Y')} s.d {date_range[1].strftime('%d %B %Y')}")

    # --- 1. PREPARASI DATA AGREGAT (LOGIC) ---
    reco_stats = []
    for bank in selected_banks:
        df_bank = df_filtered_metrics[df_filtered_metrics['Bank'] == bank]
        if df_bank.empty: continue
        
        # Hitung Return Total (Point-to-Point)
        start_price = df_bank.iloc[0]['Harga']
        end_price = df_bank.iloc[-1]['Harga']
        total_ret = (end_price - start_price) / start_price
        
        # Hitung Volatilitas Tahunan
        annual_vol = df_bank['Return'].std() * np.sqrt(252)
        
        # Hitung Rasio Return/Risk (Sederhana) untuk logika 'Balanced'
        risk_reward_ratio = total_ret / annual_vol if annual_vol != 0 else 0
        
        reco_stats.append({
            'Bank': bank,
            'Total Return': total_ret,
            'Volatility': annual_vol,
            'RiskReward': risk_reward_ratio
        })
    
    if not reco_stats:
        st.warning("Data tidak cukup untuk melakukan analisis rekomendasi.")
    else:
        df_reco = pd.DataFrame(reco_stats)
        
        # Sorting Data
        df_sorted_ret = df_reco.sort_values('Total Return', ascending=False)
        df_sorted_vol = df_reco.sort_values('Volatility', ascending=True) # Paling rendah volatilitasnya di atas
        
        # Identifikasi Pemain Kunci (Dynamic Variables)
        best_return_bank = df_sorted_ret.iloc[0]
        worst_return_bank = df_sorted_ret.iloc[-1]
        
        most_stable_bank = df_sorted_vol.iloc[0]
        highest_risk_bank = df_sorted_vol.iloc[-1]
        
        # Mencari Balanced (Top 2 return tapi volatilitas lebih rendah dari Top 1, atau sekadar Top 1 jika dominan)
        # Logic: Bank dengan RiskReward Ratio tertinggi
        balanced_bank = df_reco.sort_values('RiskReward', ascending=False).iloc[0]

        # --- BAGIAN A: RINGKASAN KINERJA ---
        st.markdown("### 📊 Bagian A: Ringkasan Kinerja Investasi")
        st.info("Tabel ini mengurutkan Bank berdasarkan Total Return tertinggi selama periode terpilih.")
        
        # Format Tabel Markdown Manual agar rapi seperti laporan
        md_table_header = "| Peringkat | Kode Bank | Total Return (%) | Annualized Volatility (%) |\n| :--- | :--- | :--- | :--- |"
        md_table_rows = ""
        
        for idx, row in enumerate(df_sorted_ret.itertuples(), 1):
            # Highlight baris pertama dengan bold
            bank_name = f"**{row.Bank}**" if idx == 1 else row.Bank
            ret_str = f"**{row._2 * 100:.2f}%**" if row._2 > 0 else f"{row._2 * 100:.2f}%"
            vol_str = f"{row.Volatility * 100:.2f}%"
            md_table_rows += f"\n| #{idx} | {bank_name} | {ret_str} | {vol_str} |"
            
        st.markdown(md_table_header + md_table_rows)
        st.write("") # Spacer

        # --- BAGIAN B: ANALISIS UTAMA ---
        st.markdown("### 🔍 Bagian B: Analisis Utama (Insight Investasi)")
        
        # Logic Text Generation
        insight_return_txt = (f"Mencatatkan performa paling agresif dengan keuntungan **{best_return_bank['Total Return']*100:.2f}%**. "
                              f"Saham ini menjadi *top performer* yang menggerakkan portofolio pada periode ini.")
        
        insight_stable_txt = (f"Menunjukkan stabilitas harga terbaik dengan volatilitas terendah (**{most_stable_bank['Volatility']*100:.2f}%**). "
                              f"Pilihan paling defensif saat pasar sedang tidak menentu.")
        
        insight_risk_txt = (f"Memiliki fluktuasi harga tertinggi (**{highest_risk_bank['Volatility']*100:.2f}%**). "
                            f"Risiko *drawdown* (penurunan) lebih besar, membutuhkan *timing* masuk yang presisi.")
        
        insight_corr_txt = "Secara umum, saham perbankan BUMN memiliki korelasi positif yang kuat terhadap IHSG dan kondisi makroekonomi Indonesia."

        # Tabel Analisis
        insight_data = [
            {"Aspek Analisis": "**Return Tertinggi (Growth)**", "Saham Kunci": f"`{best_return_bank['Bank']}`", "Rasional": insight_return_txt},
            {"Aspek Analisis": "**Paling Stabil (Low Risk)**", "Saham Kunci": f"`{most_stable_bank['Bank']}`", "Rasional": insight_stable_txt},
            {"Aspek Analisis": "**Volatilitas Tertinggi**", "Saham Kunci": f"`{highest_risk_bank['Bank']}`", "Rasional": insight_risk_txt},
            {"Aspek Analisis": "Korelasi Sektoral", "Saham Kunci": "Semua Saham", "Rasional": insight_corr_txt}
        ]
        
        df_insight = pd.DataFrame(insight_data)
        st.table(df_insight.set_index('Aspek Analisis'))

        # --- BAGIAN C: REKOMENDASI KEPUTUSAN ---
        st.markdown("### 📋 Bagian C: Rekomendasi Keputusan Investasi")
        st.caption("Rekomendasi di bawah ini didasarkan murni pada data historis kuantitatif (Rule-Based).")

        # Logic Rekomendasi
        rec_conservative = most_stable_bank['Bank']
        rec_aggressive = best_return_bank['Bank']
        
        # Logic 'Hindari': Jika Return Rendah DAN Volatilitas Tinggi -> Sangat buruk.
        # Atau sekadar return terendah.
        avoid_bank = worst_return_bank['Bank']
        avoid_reason = f"Mencatatkan total return terendah ({worst_return_bank['Total Return']*100:.2f}%) pada periode ini, menjadikannya opsi yang kurang menarik dibandingkan *peers*."
        
        if avoid_bank == highest_risk_bank['Bank']:
             avoid_reason += " Ditambah lagi, volatilitasnya paling tinggi (Risiko ganda)."

        rec_data = [
            {
                "Tipe Investor": "🐢 **Konservatif / Jangka Panjang**", 
                "Rekomendasi Saham": f"**{rec_conservative}**", 
                "Rasional": f"Pilihan terbaik untuk keamanan modal. Risiko fluktuasi harga paling minim ({most_stable_bank['Volatility']*100:.2f}%) dengan kinerja yang terukur."
            },
            {
                "Tipe Investor": "🐅 **Agresif / Growth Seeker**", 
                "Rekomendasi Saham": f"**{rec_aggressive}**", 
                "Rasional": f"Potensi keuntungan maksimal. Terbukti mampu memberikan *capital gain* tertinggi ({best_return_bank['Total Return']*100:.2f}%) bagi investor yang berani mengambil risiko."
            },
            {
                "Tipe Investor": "⚖️ **Balanced (Risk-Adjusted)**",
                "Rekomendasi Saham": f"**{balanced_bank['Bank']}**",
                "Rasional": f"Menawarkan keseimbangan terbaik antara risiko dan keuntungan (Risk-Reward Ratio tertinggi: {balanced_bank['RiskReward']:.2f})."
            },
            {
                "Tipe Investor": "⛔ **Penghindaran Risiko (Avoid)**", 
                "Rekomendasi Saham": f"Hindari **{avoid_bank}**", 
                "Rasional": avoid_reason
            }
        ]
        
        df_rec = pd.DataFrame(rec_data)
        
        # Menggunakan HTML table untuk styling text wrap yang lebih baik jika diperlukan, atau st.table standar
        st.table(df_rec.set_index('Tipe Investor'))
        
        st.info("💡 **Catatan Penting:** Kinerja masa lalu tidak menjamin hasil di masa depan. Gunakan laporan ini sebagai data pendukung analisis fundamental Anda.")

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.caption("Dashboard app: Adapted from Colab visualizations.")
