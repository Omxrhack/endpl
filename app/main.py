
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import uuid
from .plate_recognition import recognize_plate, PlateRecognitionError

# Crear instancia de FastAPI
app = FastAPI(
    title="API de Detección de Placas",
    description="Backend en FastAPI para detección y lectura de matrículas usando OpenCV + EasyOCR.",
    version="1.0.0",
)

# Configurar CORS (puedes ajustar los orígenes permitidos)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "tmp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/health", tags=["Sistema"])
async def health_check():
    return {"status": "ok"}


@app.post("/api/v1/plate/detect", tags=["Placas"])
async def detect_plate(file: UploadFile = File(...)):
    # Validar tipo de archivo
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Solo se permiten imágenes JPEG o PNG")

    # Guardar archivo temporalmente
    file_ext = os.path.splitext(file.filename)[1] or ".jpg"
    temp_filename = f"{uuid.uuid4().hex}{file_ext}"
    temp_path = os.path.join(UPLOAD_DIR, temp_filename)

    try:
        with open(temp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # Procesar imagen
        result = recognize_plate(temp_path)

        return JSONResponse(
            {
                "success": True,
                "plate_text": result["text"],
                "confidence": result["confidence"],
                "bbox": result["bbox"],
            }
        )
    except PlateRecognitionError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno del servidor: {e}")
    finally:
        # Eliminar archivo temporal
        if os.path.exists(temp_path):
            os.remove(temp_path)
