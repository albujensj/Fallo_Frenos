import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import joblib 

modelo = joblib.load('./modelo_frenos.pkl')
columnas = joblib.load('./columnas_frenos.pkl')

app = FastAPI(tittle='Predicción falla de frenos')

class Carro(BaseModel):
    kms_recorridos: int
    años_uso: int
    ultima_revision: int
    temperatura_frenos: int
    cambios_pastillas: int
    estilo_conduccion: int
    carga_promedio: int
    luz_alarma_freno: int

@app.post("/predict/")
def predict(data: Carro):
    x_new = pd.DataFrame([[data.kms_recorridos, data.años_uso, data.ultima_revision, data.temperatura_frenos, data.cambios_pastillas, data.estilo_conduccion, data.carga_promedio, data.luz_alarma_freno]], columns=columnas)
    prediccion = modelo.predict(x_new)
    if prediccion[0] == 0:
        mensaje = "no falla"
    else:
        mensaje = "falla"
        return{f"predicción: {mensaje}"}
    
@app.get("/")
def home():
    return {"message": "API de predicción de fallas en freno"}