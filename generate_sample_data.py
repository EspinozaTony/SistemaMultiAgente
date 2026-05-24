"""
Script auxiliar para generar un dataset de ejemplo de retail.
Ejecutar con: python generate_sample_data.py
"""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 500

categories  = ["Electrónica", "Ropa", "Alimentos", "Hogar", "Deportes", "Libros"]
regions     = ["Norte", "Sur", "Este", "Oeste", "Centro"]
channels    = ["Online", "Tienda Física", "Catálogo"]

df = pd.DataFrame({
    "producto_id":  np.arange(1, n + 1),
    "fecha":        pd.date_range("2023-01-01", periods=n, freq="D").astype(str),
    "categoria":    np.random.choice(categories, n),
    "region":       np.random.choice(regions, n),
    "canal":        np.random.choice(channels, n),
    "precio_unit":  np.round(np.random.uniform(5, 500, n), 2),
    "cantidad":     np.random.randint(1, 50, n),
    "descuento":    np.round(np.random.uniform(0, 0.4, n), 2),
    "costo":        np.round(np.random.uniform(2, 300, n), 2),
})

df["ventas"] = np.round(
    df["precio_unit"] * df["cantidad"] * (1 - df["descuento"]) + np.random.normal(0, 20, n),
    2
)
df["ventas"] = df["ventas"].clip(lower=0)

# Introducir algunos nulos para demostrar la limpieza
idx_null = np.random.choice(n, 30, replace=False)
df.loc[idx_null[:15], "descuento"] = np.nan
df.loc[idx_null[15:], "region"]    = np.nan

# Algunos duplicados
df = pd.concat([df, df.sample(10, random_state=7)], ignore_index=True)

df.to_csv("sample_retail_data.csv", index=False)
print(f"[OK] Dataset generado: sample_retail_data.csv ({len(df)} filas x {len(df.columns)} columnas)")
