import yfinance as yf
import pandas as pd
import numpy as np
import riskfolio as rp
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')
pd.options.display.float_format = '{:.4%}'.format

# --- 1. DEFINICION DEL UNIVERSO DE ACTIVOS (37 Activos) ---
tickers = [
    # --- Renta Variable (S&P 500 - Diversos Sectores) ---
    'AAPL', 'MSFT', 'NVDA', 'ADBE',       # Tecnologia
    'AMZN', 'TSLA', 'HD', 'MCD',          # Consumo Discrecional
    'PG', 'KO', 'PEP', 'WMT',             # Consumo Basico
    'JPM', 'BAC', 'V', 'MA',              # Finanzas
    'JNJ', 'PFE', 'UNH', 'MRK',           # Salud
    'XOM', 'CVX',                         # Energia
    'GOOGL', 'META', 'NFLX', 'DIS',       # Comunicacion
    'CAT', 'BA',                          # Industrial
    'NEE',                                # Utilities
    'AMT',                                # Real Estate

    # --- Criptoactivos ---
    'BTC-USD', 'ETH-USD', 'BNB-USD', 'XRP-USD', 'ADA-USD',

    # --- Activos de Control (Refugio / Renta Fija) ---
    'GLD',   # Oro (SPDR Gold Shares)
    'TLT'    # Bonos Tesoro EEUU 20+ Anos
]

nombres = {
    'BTC-USD': 'Bitcoin', 'ETH-USD': 'Ethereum', 'BNB-USD': 'BinanceCoin',
    'XRP-USD': 'Ripple', 'ADA-USD': 'Cardano', 'GLD': 'Oro', 'TLT': 'Bonos 20Y'
}

# --- 2. DESCARGA DE DATOS ---
start_date = '2019-01-01'
end_date = '2024-12-31'
# Descargamos solo el precio de cierre ajustado
data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=False)['Adj Close']

data.rename(columns=nombres, inplace=True)

# --- 3. LIMPIEZA Y SINCRONIZACION ---
# Las criptos tienen datos Sabados y Domingos, las acciones no
# Eliminamos cualquier fila que tenga al menos un NaN (Fines de semana y festivos de bolsa)
df_clean = data.dropna()

# --- 4. CALCULO DE RENDIMIENTOS ---
# Usamos rendimientos simples para Riskfolio
returns = df_clean.pct_change().dropna()

# --- 5. GUARDAR DATOS LIMPIOS ---
returns.to_csv("datos_limpios_proyecto.csv")