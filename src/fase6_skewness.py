import pandas as pd
import numpy as np
import scipy.stats as stats

# 1. Cargar Datos
returns = pd.read_csv("datos_limpios_proyecto.csv", index_col=0, parse_dates=True)

# 2. Seleccionamos representativos de cada cluster
selected_assets = [
    'Bitcoin', 'Ethereum',       # Cluster Cripto (Alta Asimetria esperada)
    'NVDA', 'TSLA', 'MSFT',      # Cluster Tech (Crecimiento)
    'Oro', 'Bonos 20Y',          # Activos Refugio
    'KO', 'JPM'                  # Economia Tradicional (Coca-Cola, bancos)
]

# Filtrar solo si existen en tu dataset (por seguridad)
valid_assets = [a for a in selected_assets if a in returns.columns]
df_sel = returns[valid_assets]

# 3. Calcular Estadisticos
metrics = []

for asset in df_sel.columns:
    r = df_sel[asset]
    
    # Retorno Total Acumulado
    total_ret = (1 + r).prod() - 1
    
    # Volatilidad Anualizada
    vol = r.std() * (252**0.5)
    
    # Skewness (Asimetria)
    skew = r.skew()
    
    # Kurtosis (Exceso de Curtosis)
    kurt = r.kurtosis()
    
    metrics.append([asset, total_ret, vol, skew, kurt])

# 4. Crear DataFrame
df_metrics = pd.DataFrame(metrics, columns=["Activo", "Retorno Total", "Volatilidad", "Skewness (Asimetria)", "Kurtosis"])
df_metrics = df_metrics.set_index("Activo")

# Ordenar por Retorno Total para ver la correlacion visualmente
df_metrics = df_metrics.sort_values(by="Retorno Total", ascending=False)

pd.options.display.float_format = '{:.4f}'.format

df_metrics.to_csv("tabla_skewness_asimetria.csv")