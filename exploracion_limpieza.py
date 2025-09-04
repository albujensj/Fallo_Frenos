import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Cargar dataset
df_raw = pd.read_csv('falla_frenos.csv', header=None)
df_split = df_raw[0].str.split(',', expand=True)

df_split.columns = df_split.iloc[0]

df_split = df_split.drop(0).reset_index(drop=True)

# Convertir a numérico
df_split = df_split.apply(pd.to_numeric, errors="ignore")

# Eliminar filas donde falten datos
df_split = df_split.dropna(how="any")

# Eliminar duplicados
df_split = df_split.drop_duplicates()

# Verificación final
print("\nDataset limpio:")
print(df_split.info())
print(df_split.head(10))

# Crear CSV limpio
df_split.to_csv('falla_frenos_limpio.csv', index=False)
