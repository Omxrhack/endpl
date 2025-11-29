
import cv2
import numpy as np
import easyocr
from typing import Dict, Any


class PlateRecognitionError(Exception):
    """Error específico para problemas en el reconocimiento de placas."""
    pass


# Cargar el modelo de OCR una sola vez
reader = easyocr.Reader(["en", "es"], gpu=False)


def _preprocess_image(image_path: str):
    image = cv2.imread(image_path)
    if image is None:
        raise PlateRecognitionError("No se pudo leer la imagen. Verifica la ruta o el archivo.")

    # Redimensionar para normalizar tamaños
    height, width = image.shape[:2]
    max_dim = 800
    scale = max_dim / max(height, width)
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 100, 200)

    return image, gray, edges


def _find_plate_contour(image, edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    possible_plates = []

    for cnt in contours:
        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * perimeter, True)

        # Buscamos contornos aproximadamente rectangulares
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = w / float(h + 1e-5)
            area = w * h

            # Filtros típicos para matrículas (ajustables)
            if 2.0 < aspect_ratio < 6.0 and area > 1500:
                possible_plates.append((x, y, w, h))

    # Si encontramos varios candidatos, nos quedamos con el de mayor área
    if not possible_plates:
        return None

    possible_plates.sort(key=lambda b: b[2] * b[3], reverse=True)
    return possible_plates[0]  # x, y, w, h


def recognize_plate(image_path: str) -> Dict[str, Any]:
    """
    Detecta la matrícula dentro de una imagen y realiza OCR.

    :param image_path: Ruta al archivo de imagen.
    :return: Diccionario con texto detectado, confianza y bounding box.
    """
    image, gray, edges = _preprocess_image(image_path)
    bbox = _find_plate_contour(image, edges)

    if bbox is not None:
        x, y, w, h = bbox
        plate_roi = gray[y : y + h, x : x + w]
    else:
        # Si no encontramos contorno, intentamos con la imagen completa
        plate_roi = gray
        x, y, w, h = 0, 0, gray.shape[1], gray.shape[0]

    # Aplicar un poco de procesamiento a la ROI
    plate_roi = cv2.resize(plate_roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    plate_roi = cv2.bilateralFilter(plate_roi, 11, 17, 17)
    _, plate_roi = cv2.threshold(plate_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # EasyOCR devuelve una lista de [bbox, text, confidence]
    results = reader.readtext(plate_roi)

    if not results:
        raise PlateRecognitionError("No se detectó texto en la placa. Intenta con otra imagen o mejor iluminación.")

    # Tomamos el resultado con mayor confianza
    results.sort(key=lambda r: r[2], reverse=True)
    best_bbox, best_text, best_conf = results[0]

    # Limpiar texto (quitar espacios extra)
    best_text_clean = best_text.replace(" ", "").upper()

    return {
        "text": best_text_clean,
        "confidence": float(best_conf),
        "bbox": {
            "x": int(x),
            "y": int(y),
            "w": int(w),
            "h": int(h),
        },
    }
