
# Backend - Sistema de Detección de Placas

Backend en **FastAPI** que recibe una imagen, detecta la matrícula y usa **OpenCV + EasyOCR** para leer el texto.

## 1. Requisitos

- Python 3.10+
- pip
- (Opcional) entorno virtual `venv`

### Dependencias

Instalar dependencias:

```bash
pip install -r requirements.txt
```

> **Nota:** EasyOCR descarga modelos la primera vez que se ejecuta. Asegúrate de tener buena conexión a internet cuando lo corras por primera vez.

## 2. Ejecutar el servidor

Desde la carpeta del proyecto (`plate_backend/`):

```bash
uvicorn app.main:app --reload
```

El servidor quedará en:

- Documentación interactiva (Swagger): http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## 3. Endpoint principal

### `POST /api/v1/plate/detect`

- **Tipo:** `multipart/form-data`
- **Campo:** `file` (imagen `.jpg` o `.png`)

Ejemplo con `curl`:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/plate/detect"   -H "accept: application/json"   -H "Content-Type: multipart/form-data"   -F "file=@/ruta/a/tu/imagen.jpg"
```

Respuesta ejemplo:

```json
{
  "success": true,
  "plate_text": "VNP1234",
  "confidence": 0.87,
  "bbox": {
    "x": 120,
    "y": 200,
    "w": 300,
    "h": 80
  }
}
```

## 4. Notas de calidad

- El modelo de OCR se carga **una sola vez** (mejor rendimiento).
- Se usan filtros de contornos para intentar detectar la **región de la placa**.
- Si no se detecta contorno similar a una placa, se aplica OCR a **toda la imagen** como fallback.
- Los errores específicos de detección lanzan excepciones claras (`PlateRecognitionError`).

Si quieres, luego podemos conectar este backend con tu frontend (Flutter, web o móvil).
# endplaca
