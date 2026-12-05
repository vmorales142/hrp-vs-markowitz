import pandas as pd
import riskfolio as rp
import matplotlib.pyplot as plt
import numpy as np
import warnings

warnings.filterwarnings('ignore')
pd.options.display.float_format = '{:.2%}'.format

# 1. CARGA Y LIMPIEZA DE DATOS
returns = pd.read_csv("datos_limpios_proyecto.csv", index_col=0, parse_dates=True)
returns = returns.astype('float64')
returns = returns.loc[:, returns.var() > 0]
returns = returns.replace([np.inf, -np.inf], np.nan).dropna()


# 2. CONSTRUCCION DE BENCHMARKS

# A) Benchmark Naive 1/N (Equiponderado de todo)
bench_1n_ret = returns.mean(axis=1)

# B) Benchmark Clasico 60/40
bond_col = 'Bonos 20Y'
crypto_cols = ['Bitcoin', 'Ethereum', 'BinanceCoin', 'Ripple', 'Cardano']
gold_col = 'Oro'
equity_cols = [c for c in returns.columns if c not in crypto_cols and c != gold_col and c != bond_col]

equity_ret = returns[equity_cols].mean(axis=1)
bond_ret = returns[bond_col]
bench_6040_ret = 0.60 * equity_ret + 0.40 * bond_ret


# 3. OPTIMIZACION DE MODELOS

# Markowitz
port_mv = rp.Portfolio(returns=returns)
port_mv.assets_stats(method_mu='hist', method_cov='hist')
w_mv = port_mv.optimization(model='Classic', rm='MV', obj='MinRisk', rf=0.0)

# HRP
hc_port = rp.HCPortfolio(returns=returns)
w_hrp = hc_port.optimization(model='HRP', rm='MV', linkage='ward')


# 4. CALCULOS DE CURVAS Y DRAWDOWNS

ret_mv = (returns @ w_mv).squeeze()
ret_hrp = (returns @ w_hrp).squeeze()

# Base 100
equity_mv = 100 * (1 + ret_mv).cumprod()
equity_hrp = 100 * (1 + ret_hrp).cumprod()
equity_1n = 100 * (1 + bench_1n_ret).cumprod()
equity_6040 = 100 * (1 + bench_6040_ret).cumprod()

# Calcular Drawdowns
def calc_drawdown(equity_curve):
    rolling_max = equity_curve.cummax()
    drawdown = (equity_curve / rolling_max) - 1
    return drawdown

dd_mv = calc_drawdown(equity_mv)
dd_hrp = calc_drawdown(equity_hrp)
dd_1n = calc_drawdown(equity_1n)
dd_6040 = calc_drawdown(equity_6040)

# Guardar CSVs
df_equity = pd.DataFrame({
    'Markowitz': equity_mv,
    'HRP': equity_hrp,
    'Benchmark 1/N': equity_1n,
    'Benchmark 60/40': equity_6040
})
df_equity.to_csv("tabla_equity_curves.csv")

df_drawdowns = pd.DataFrame({
    'Markowitz': dd_mv,
    'HRP': dd_hrp,
    'Benchmark 1/N': dd_1n,
    'Benchmark 60/40': dd_6040
})
df_drawdowns.to_csv("tabla_drawdowns_diarios.csv")


# 5. GRAFICOS

# Grafico 1: Equity
plt.figure(figsize=(14, 8))
plt.plot(equity_hrp, label='HRP (Nuestro Modelo)', color='green', linewidth=2.5)
plt.plot(equity_mv, label='Markowitz (Min Varianza)', color='blue', linestyle='--', linewidth=1.5)
plt.plot(equity_1n, label='Benchmark 1/N (Agresivo)', color='purple', alpha=0.6, linewidth=1)
plt.plot(equity_6040, label='Benchmark 60/40 (Clasico)', color='gray', alpha=0.8, linewidth=2, linestyle=':')
plt.title('Backtesting Completo: HRP vs Markowitz vs Benchmarks (2019-2024)', fontsize=16)
plt.ylabel('Valor de la Inversion (Base 100)')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("grafico4_backtest.png", dpi=300)

# Grafico 2: Drawdown
plt.figure(figsize=(14, 6))
plt.plot(dd_hrp, label='HRP (Nuestro Modelo)', color='green', linewidth=1.5)
plt.plot(dd_mv, label='Markowitz', color='blue', linestyle='--', linewidth=1, alpha=0.7)
plt.plot(dd_6040, label='Benchmark 60/40', color='gray', linestyle=':', linewidth=1.5)
plt.plot(dd_1n, label='Benchmark 1/N', color='purple', alpha=0.3)
plt.fill_between(dd_hrp.index, dd_hrp, 0, color='green', alpha=0.1)

plt.title('Perfil de Riesgo: Drawdown (Caida desde Maximos)', fontsize=16)
plt.ylabel('Caida (%)')
plt.axhline(0, color='black', linewidth=1)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("grafico5_drawdown.png", dpi=300)


# 6. TABLA DE RESULTADOS

def get_advanced_metrics(ret_series, name):
    total_ret = (1 + ret_series).prod() - 1 # Retorno Total
    volatility = ret_series.std() * (252**0.5) # Volatilidad Anualizada
    sharpe = (ret_series.mean() / ret_series.std()) * (252**0.5) # Sharpe Ratio Anualizado

    cum_ret = (1 + ret_series).cumprod() # Curva de Retorno Acumulado
    dd = (cum_ret / cum_ret.cummax()) - 1 # Drawdown
    max_dd = dd.min() # Maximo Drawdown
    
    downside_returns = ret_series[ret_series < 0] # Retornos Negativos para Sortino
    downside_vol = downside_returns.std() * (252**0.5) # Volatilidad a la Baja Anualizada
    sortino = (ret_series.mean() * 252) / downside_vol if downside_vol != 0 else 0 # Sortino Ratio Anualizado
    
    # Calmar (usamos retorno anualizado compuesto CAGR)
    years = len(ret_series) / 252
    cagr = (1 + total_ret) ** (1/years) - 1
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0
    
    # VaR 95%
    var_95 = np.percentile(ret_series, 5)
    
    return [name, total_ret, volatility, sharpe, max_dd, sortino, calmar, var_95]

metrics = pd.DataFrame([
    get_advanced_metrics(ret_mv, "Markowitz (GMV)"),
    get_advanced_metrics(ret_hrp, "HRP (Modelo)"),
    get_advanced_metrics(bench_1n_ret, "Bench 1/N (Agresivo)"),
    get_advanced_metrics(bench_6040_ret, "Bench 60/40 (Clasico)")
], columns=["Estrategia", "Ret Total", "Volatilidad", "Sharpe", "Max DD", "Sortino", "Calmar", "VaR 95%"])

metrics.to_csv("tabla_resultados_finales.csv")