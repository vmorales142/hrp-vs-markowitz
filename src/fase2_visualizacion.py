import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
import numpy as np

# 1. Cargar los datos limpios que generaste ayer
df_returns = pd.read_csv("datos_limpios_proyecto.csv", index_col=0, parse_dates=True)

# 2. Calcular la Matriz de Correlacion
# Usamos correlacion de Pearson (estandar)
corr_matrix = df_returns.corr()

# 3. GRAFICO 1: Heatmap de Correlacion (Mapa de Calor)
plt.figure(figsize=(16, 14))
sns.heatmap(corr_matrix, 
            annot=False,
            cmap='coolwarm',   # Rojo = Alta correlacion, Azul = Baja/Negativa
            vmin=-1, vmax=1,   # Escala de -1 a 1
            square=True)

plt.title('Mapa de Calor de Correlaciones de Activos (2019-2024)', fontsize=16)
plt.tight_layout()
plt.savefig("grafico1_heatmap.png", dpi=300)
plt.show()

# 4. GRAFICO 2: Dendrograma (Clustering Jerarquico - Cap. 12 ISLR)
# Calculamos la distancia euclidea basada en correlacion
# Distancia = sqrt(2 * (1 - correlacion))
distancia = np.sqrt(2 * (1 - corr_matrix))

# Hacemos el Clustering usando el metodo 'ward' (minimiza varianza intra-cluster)
linkage_matrix = sch.linkage(distancia, method='ward')

plt.figure(figsize=(16, 8))
dendrogram = sch.dendrogram(linkage_matrix, 
                            labels=df_returns.columns, 
                            leaf_rotation=90, 
                            leaf_font_size=10)

plt.title('Dendrograma de Clustering Jerarquico: Estructura del Mercado', fontsize=16)
plt.ylabel('Distancia Euclidea (Disimilitud)')
plt.tight_layout()
plt.savefig("grafico2_dendrograma.png", dpi=300)
plt.show()