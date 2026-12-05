import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# 1. Cargar las curvas generadas en la Fase 4
try:
    df_equity = pd.read_csv("tabla_equity_curves.csv", index_col=0, parse_dates=True)
except FileNotFoundError:
    print("Error: No se encuentra 'tabla_equity_curves.csv'.")
    exit()

# 2. Obtener los retornos diarios originales
returns = df_equity.pct_change().dropna()

# 3. Configuracion del Bootstrap
n_simulations = 10000
rf = 0.0 

# Diccionario para guardar los resultados
bootstrap_results = {
    'Markowitz': [],
    'HRP': [],
    'Benchmark': []
}

# 4. Bucle de Bootstrap
np.random.seed(42) # Semilla para que siempre salga lo mismo

for i in range(n_simulations):
    # Muestreo CON REEMPLAZO (Tecnica Bootstrap)
    sample = returns.sample(n=len(returns), replace=True)
    
    # Calculamos el Sharpe de esa muestra simulada
    # Formula: Media / Desv * sqrt(252)
    means = sample.mean()
    stds = sample.std()
    sharpes = (means / stds) * np.sqrt(252)
    
    bootstrap_results['Markowitz'].append(sharpes['Markowitz'])
    bootstrap_results['HRP'].append(sharpes['HRP'])
    bootstrap_results['Benchmark'].append(sharpes['Benchmark'])

# Convertimos a DataFrame
df_boot = pd.DataFrame(bootstrap_results)

# 5. Calcular Intervalos de Confianza (IC 95%)
ci_results = []

for strategy in df_boot.columns:
    # Percentiles 2.5% y 97.5% (dejamos fuera el 5% de extremos)
    lower_bound = np.percentile(df_boot[strategy], 2.5)
    upper_bound = np.percentile(df_boot[strategy], 97.5)
    mean_sharpe = np.mean(df_boot[strategy])
    
    ci_results.append({
        'Estrategia': strategy,
        'Sharpe Medio': mean_sharpe,
        'IC 95% Inferior': lower_bound,
        'IC 95% Superior': upper_bound
    })

df_ci = pd.DataFrame(ci_results)
df_ci.to_csv("tabla_bootstrap_confianza.csv")

# 6. GRAFICO DE DISTRIBUCIONES (HISTOGRAMA)
plt.figure(figsize=(12, 7))

# Pintamos las distribuciones (Campanas de Gauss)
plt.hist(df_boot['Markowitz'], bins=70, alpha=0.6, label='Markowitz', color='blue', density=True, edgecolor='black', linewidth=0.5)
plt.hist(df_boot['HRP'], bins=70, alpha=0.6, label='HRP (Nuestro Modelo)', color='green', density=True, edgecolor='black', linewidth=0.5)

# Pintamos las medias verticales
plt.axvline(df_ci.loc[0, 'Sharpe Medio'], color='blue', linestyle='--', linewidth=2)
plt.axvline(df_ci.loc[1, 'Sharpe Medio'], color='green', linestyle='--', linewidth=2)

plt.title('Validacion Estadistica: Distribucion del Ratio de Sharpe (10,000 Simulaciones Bootstrap)', fontsize=16)
plt.xlabel('Ratio de Sharpe Estimado')
plt.ylabel('Densidad de Probabilidad')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("grafico6_bootstrap_sharpe.png", dpi=300)
plt.show()