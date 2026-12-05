import pandas as pd
import riskfolio as rp
import matplotlib.pyplot as plt
import numpy as np
import warnings

warnings.filterwarnings('ignore')
pd.options.display.float_format = '{:.4%}'.format

returns = pd.read_csv("datos_limpios_proyecto.csv", index_col=0, parse_dates=True)
returns = returns.astype('float64')
returns = returns.loc[:, returns.var() > 0]
returns = returns.replace([np.inf, -np.inf], np.nan).dropna()

# --- MARKOWITZ ---
port_mv = rp.Portfolio(returns=returns)
port_mv.assets_stats(method_mu='hist', method_cov='hist')
w_mv = port_mv.optimization(model='Classic', rm='MV', obj='MinRisk', rf=0.0)

# --- HRP ---
hc_port = rp.HCPortfolio(returns=returns)
w_hrp = hc_port.optimization(model='HRP', rm='MV', linkage='ward')

comparativa = pd.concat([w_mv, w_hrp], axis=1)
comparativa.columns = ['Pesos_Markowitz', 'Pesos_HRP']
comparativa.index.name = 'Activo'

comparativa = comparativa.sort_values(by='Pesos_HRP', ascending=False)

comparativa.to_csv("tabla_pesos_optimos.csv")

# --- VISUALIZACION ---
fig, ax = plt.subplots(1, 2, figsize=(18, 8))
rp.plot_pie(w=w_mv, title='Cartera Markowitz (Concentrada)', ax=ax[0], cmap='tab20', height=6, width=10)
rp.plot_pie(w=w_hrp, title='Cartera HRP (Diversificada)', ax=ax[1], cmap='tab20', height=6, width=10)
plt.tight_layout()
plt.savefig("grafico3_comparacion_pesos.png", dpi=300)
plt.show()