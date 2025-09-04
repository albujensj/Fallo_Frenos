import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import joblib

# Cargar datos
df = pd.read_csv('falla_frenos_limpio.csv')

# Variables independientes
X = df[["kms_recorridos", "años_uso", "ultima_revision", 
        "temperatura_frenos", "cambios_pastillas", 
        "estilo_conduccion", "carga_promedio", "luz_alarma_freno"]]

# Variable dependiente
y = df["falla_frenos"]

# Modelo
modelo = LogisticRegression()
modelo.fit(X, y)

# Predicciones
predicciones = modelo.predict(X)

for i, fila in df.iterrows():
    esperado = "no falla" if fila["falla_frenos"] == 0 else "falla"
    predicho = "no falla" if predicciones[i] == 0 else "falla"
    print(f"Auto {i+1}: Esperado: {esperado} - Predicho: {predicho}")
    
# Precisión
precision = accuracy_score(y, predicciones)
print(f"Precisión del modelo: {precision*100:.1f}%")


nuevo_auto = [[50000, 6, 8, 45, 2, 0, 400, 0]]
# Predicción
prediccion = modelo.predict(nuevo_auto)
resultado = "no falla" if prediccion[i] == 0 else "falla"
print(f"Predicción para el nuevo auto: {resultado}")

joblib.dump(modelo, "./modelo_frenos.pkl")
joblib.dump(X.columns.tolist(), "./columnas_frenos.pkl")
