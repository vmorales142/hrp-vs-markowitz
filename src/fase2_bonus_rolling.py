import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# 1. Cargar Datos
returns = pd.read_csv("datos_limpios_proyecto.csv", index_col=0, parse_dates=True)

# 2. Configurar ventana (6 meses)
window = 126

# 3. CREAR INDICES SINTETICOS
# Promedio de las "7 Magnificas" + otras Tech
tech_tickers = ['MSFT', 'AAPL', 'NVDA', 'AMZN', 'GOOG', 'META', 'TSLA', 'AMD']
valid_tech = [t for t in tech_tickers if t in returns.columns]

# Indice Tech Sintetico
tech_index_ret = returns[valid_tech].mean(axis=1)

# Bitcoin (Nuestro activo a analizar)
btc_ret = returns['Bitcoin']

# Ethereum (Otro activo a analizar)
eth_ret = returns['Ethereum']

# Oro (Refugio)
gold_ret = returns['Oro']

# 4. Calcular Correlaciones Rodantes
corr_btc_tech = btc_ret.rolling(window).corr(tech_index_ret)
corr_btc_gold = btc_ret.rolling(window).corr(gold_ret)
corr_eth_tech = eth_ret.rolling(window).corr(tech_index_ret)
corr_eth_gold = eth_ret.rolling(window).corr(gold_ret)

# 5. Graficar Resultados
plt.figure(figsize=(12, 6))

plt.plot(corr_btc_tech, label='Correlacion Bitcoin - Sector Tech (Sintetico)', color='#1f77b4', linewidth=2)
plt.plot(corr_btc_gold, label='Correlacion Bitcoin - Oro (GLD)', color='#FFD700', linestyle='--', linewidth=2)
plt.plot(corr_eth_tech, label='Correlacion Ethereum - Sector Tech (Sintetico)', color='#ff7f0e', linewidth=2)
plt.plot(corr_eth_gold, label='Correlacion Ethereum - Oro (GLD)', color='#DAA520', linestyle='--', linewidth=2)

plt.axhline(0, color='black', linewidth=1, alpha=0.5)
plt.title('Dinamica Estructural: Migracion de Bitcoin hacia el Sector Tech', fontsize=16)
plt.ylabel('Correlacion de Pearson (Rolling 6M)')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("grafico_bonus_rolling_corr.png", dpi=300)