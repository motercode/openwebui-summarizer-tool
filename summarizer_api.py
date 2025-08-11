from fastapi import FastAPI
from pydantic import BaseModel
from huggingface_hub import snapshot_download
from transformers import pipeline
import torch

# --- Carga del Modelo (se hace una sola vez al iniciar la API) ---
MODEL_ID = "Falconsai/text_summarization"
print("Iniciando API de resumen...")
print(f"Descargando/Cargando el modelo '{MODEL_ID}'. Esto puede tardar...")

# Determinar si usar GPU (cuda) o CPU
device = 0 if torch.cuda.is_available() else -1
print(f"Usando dispositivo: {'GPU' if device == 0 else 'CPU'}")

local_model_path = snapshot_download(repo_id=MODEL_ID)
summarizer = pipeline(
    "summarization",
    model=local_model_path,
    device=device
)
print("✅ Modelo cargado y listo para recibir peticiones.")
# --- Fin de la carga del modelo ---


# Define el modelo de datos para la petición
class TextToSummarize(BaseModel):
    text: str
    min_length: int = 30
    max_length: int = 150

# Crea la aplicación FastAPI
app = FastAPI(
    title="API de Resumen de Texto",
    description="Una API que usa Falconsai/text_summarization para resumir texto."
)

@app.post("/summarize")
def summarize_text(data: TextToSummarize):
    """
    Recibe un texto y devuelve su resumen.
    """
    print(f"Recibida petición para resumir texto de {len(data.text)} caracteres.")
    summary_list = summarizer(
        data.text,
        min_length=data.min_length,
        max_length=data.max_length,
        do_sample=False
    )
    summary = summary_list[0].get("summary_text", "No se pudo generar el resumen.")
    print("Resumen generado con éxito.")
    return {"summary": summary}
