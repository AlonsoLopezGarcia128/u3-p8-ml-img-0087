# Alonso López García NC = 0087 | Fecha 2/12/2026
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

print("Alonso López García NC = 0087 | Fecha 2/12/2026")

# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

datos_sql = {
    "Query_ID": [f"QRY-{i:03d}" for i in range(1, 13)],
    "Tiempo_Ejecucion_ms": [2, 4, 3, 5, 4500, 5200, 4800, 6000, 350, 420, 310, 400],
    "Filas_Escaneadas": [10, 25, 15, 30, 5000000, 6500000, 5800000, 7000000, 15000, 18000, 12000, 16000],
    "Optimizacion": ["Indexada", "Caché", "Indexada", "Clave Primaria", "Full Table Scan", "Sin Índice", "Reporte Pesado", "Full Table Scan","Join Moderado", "Filtro Fecha", "Join Moderado", "Subconsulta"]
}

df = pd.DataFrame(datos_sql)

# Guardamos los datos originales en un archivo CSV
df.to_csv("datos/consultas_sql.csv", index=False)

print("\n--- DATOS ORIGINALES DE CONSULTAS SQL --- 0087|")
print(df.head(6))

# Seleccionamos las variables numéricas para entrenar el modelo
X = df[["Tiempo_Ejecucion_ms", "Filas_Escaneadas"]]

# Estandarizamos los datos
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos de consultas SQL
modelo_kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Entrenamos el modelo y asignamos cada consulta a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- CONSULTAS SQL AGRUPADAS POR EL MODELO --- 0087")
print(df[[
    "Query_ID",
    "Tiempo_Ejecucion_ms",
    "Filas_Escaneadas",
    "Segmento"
]])

# --------------------------------------------------
# CLASIFICACIÓN DE LOS SEGMENTOS POR RENDIMIENTO
# --------------------------------------------------

# Calculamos el tiempo promedio de ejecución de cada grupo
promedios = df.groupby("Segmento")["Tiempo_Ejecucion_ms"].mean()

# Ordenamos los segmentos desde el más rápido al más lento
segmentos_ordenados = promedios.sort_values().index.tolist()

# Diccionario de recomendaciones estratégicas
catalogo_recomendaciones = {
    segmentos_ordenados[0]: (
        "Mantener la optimización actual y monitorear el rendimiento"
    ),

    segmentos_ordenados[1]: (
        "Revisar índices y optimizar consultas para reducir el tiempo"
    ),

    segmentos_ordenados[2]: (
        "Priorizar la optimización: revisar índices, filtros y Full Table Scan"
    )
}

# Asignamos una categoría de rendimiento a cada segmento
categorias_rendimiento = {
    segmentos_ordenados[0]: "Alto rendimiento",
    segmentos_ordenados[1]: "Rendimiento medio",
    segmentos_ordenados[2]: "Bajo rendimiento"
}

# Asignamos las recomendaciones y categorías a cada consulta
df["Rendimiento"] = df["Segmento"].map(categorias_rendimiento)

df["Recomendacion"] = df["Segmento"].map(
    catalogo_recomendaciones
)

print("\n--- SISTEMA DE CLASIFICACIÓN ACTIVO --- 0087")

for _, fila in df.iterrows():
    print(
        f"Consulta {fila['Query_ID']} "
        f"(Grupo {fila['Segmento']}) -> "
        f"{fila['Rendimiento']} | "
        f"Recomendación: {fila['Recomendacion']}"
    )

# Guardamos los resultados de la clasificación
df.to_csv("datos/consultas_sql_clasificadas.csv", index=False)

# --------------------------------------------------
# GRÁFICA DE CLASIFICACIÓN
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Filas_Escaneadas",
    y="Tiempo_Ejecucion_ms",
    hue="Rendimiento",
    style="Rendimiento",
    palette="viridis",
    s=150
)

plt.title(
    "Clasificación de Consultas SQL por Rendimiento 0087",
    fontsize=14
)

plt.xlabel("Filas Escaneadas", fontsize=11)
plt.ylabel("Tiempo de Ejecución (ms)", fontsize=11)

plt.legend(title="Rendimiento")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

plt.show()

print("Alonso López García NC = 0087 | Fecha 2/12/2026")