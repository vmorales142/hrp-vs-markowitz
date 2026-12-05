import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.decomposition import PCA
from matplotlib.lines import Line2D
import warnings

warnings.filterwarnings('ignore')

# 1. Cargar Datos
returns = pd.read_csv("datos_limpios_proyecto.csv", index_col=0, parse_dates=True)
# Limpieza estandar - eliminar columnas con varianza cero
returns = returns.loc[:, returns.var() > 0] 

# GRAFICO 1: ANALISIS PCA (REDUCCION DE DIMENSIONALIDAD)
pca = PCA()
pca.fit(returns.corr()) # Aplicamos PCA a la matriz de correlacion

# Varianza explicada acumulada
explained_variance = np.cumsum(pca.explained_variance_ratio_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, len(explained_variance) + 1), explained_variance, marker='o', linestyle='--')
plt.axhline(y=0.95, color='r', linestyle='-')
plt.text(5, 0.90, '95% Varianza Explicada', color='red', fontsize=12)

plt.title('Analisis PCA: Reduccion de Dimensionalidad', fontsize=16)
plt.xlabel('Numero de Componentes Principales')
plt.ylabel('Varianza Explicada Acumulada')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("grafico_extra_pca.png", dpi=300)


# GRAFICO 2: MINIMUM SPANNING TREE (MST)

# 1. Matriz de Distancia (basada en correlacion)
# Distancia = sqrt(2*(1 - rho))
corr_matrix = returns.corr()
dist_matrix = np.sqrt(2 * (1 - corr_matrix))

# 2. Crear el Grafo
G = nx.Graph()
assets = returns.columns

for i in range(len(assets)):
    for j in range(i + 1, len(assets)):
        # Incluimos aristas con el peso = distancia
        G.add_edge(assets[i], assets[j], weight=dist_matrix.iloc[i, j])

# 3. Calcular el Arbol de Expansion Minima (MST)
mst = nx.minimum_spanning_tree(G)

crypto_list = ['Bitcoin', 'Ethereum', 'BinanceCoin', 'Ripple', 'Cardano']
safe_haven = ['Oro', 'Bonos 20Y']

node_colors = []
node_sizes = []

for node in mst.nodes():
    if node in crypto_list:
        node_colors.append('#FF9900')
        node_sizes.append(900)       
    elif node in safe_haven:
        node_colors.append('#00CC00') 
        node_sizes.append(900)
    else:
        node_colors.append('#1f77b4')
        node_sizes.append(500)

# 5. DIBUJAR LA RED
plt.figure(figsize=(16, 12))
pos = nx.spring_layout(mst, seed=42, k=0.5) # Algoritmo de fuerza para distribuir nodos

# Dibujar nodos y etiquetas
nx.draw_networkx_nodes(mst, pos, node_color=node_colors, node_size=node_sizes, alpha=0.9)
nx.draw_networkx_labels(mst, pos, font_size=9, font_weight='bold', font_color='black')

# Dibujar conexiones (aristas)
nx.draw_networkx_edges(mst, pos, width=1.5, alpha=0.6, edge_color='gray')


legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#1f77b4', markersize=15, label='Acciones S&P 500'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#FF9900', markersize=15, label='Criptoactivos'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#00CC00', markersize=15, label='Activos Refugio (Oro/Bonos)')
]
plt.legend(handles=legend_elements, loc='upper left', fontsize=12)

plt.title('Topologia del Mercado: Minimum Spanning Tree (MST)', fontsize=20)
plt.axis('off') # Quitar ejes

plt.tight_layout()
plt.savefig("grafico_extra_mst.png", dpi=300)