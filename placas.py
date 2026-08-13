from ultralytics import YOLO
import cv2
import numpy as np
import pytesseract
import re
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

class ALPRSystem:
    def __init__(self, vehicle_model_path='yolov8n.pt', plate_model_path='license_plate_detector.pt'):
        """
        Sistema mejorado de Reconocimiento Automático de Placas (ALPR)
        - Detección real de placas usando modelo YOLOv8 entrenado
        - OCR optimizado con pytesseract
        """
        print("Inicializando sistema ALPR mejorado...")

        # Cargar modelos YOLOv8
        self.vehicle_model = YOLO(vehicle_model_path)
        self.plate_model = YOLO(plate_model_path)

        self.vehicle_conf = 0.4
        self.plate_conf = 0.4

        print("Modelos cargados correctamente")

    # ------------------------------
    # DETECCIÓN DE VEHÍCULOS
    # ------------------------------
    def detect_vehicles(self, frame):
        results = self.vehicle_model(frame, verbose=False)
        vehicles = []

        vehicle_classes = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

        for result in results:
            for box in result.boxes:
                conf = box.conf.item()
                cls = int(box.cls.item())

                if conf > self.vehicle_conf and cls in vehicle_classes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    vehicles.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': conf,
                        'type': vehicle_classes[cls]
                    })

        return vehicles

    # ------------------------------
    # DETECCIÓN DE PLACAS
    # ------------------------------
    def detect_plates(self, frame):
        results = self.plate_model(frame, verbose=False)
        plates = []

        for result in results:
            for box in result.boxes:
                conf = box.conf.item()
                if conf > self.plate_conf:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    plates.append({'bbox': [x1, y1, x2, y2], 'confidence': conf})
        return plates

    # ------------------------------
    # PREPROCESAMIENTO PARA OCR
    # ------------------------------
    def preprocess_plate(self, plate_image):
        if plate_image.size == 0:
            return None

        gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contrast = clahe.apply(gray)

        binary = cv2.adaptiveThreshold(
            contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 15, 8
        )

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return cleaned

    # ------------------------------
    # OCR Y LIMPIEZA DE TEXTO
    # ------------------------------
    def recognize_plate_text(self, plate_image):
        if plate_image is None:
            return ""

        # MODIFICACIÓN CLAVE 1:
        # Incluir el guion '-' en la lista blanca de caracteres.
        config = (
            '--oem 3 --psm 7 '
            '-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-'
        )

        text = pytesseract.image_to_string(plate_image, config=config)
        cleaned = self.clean_text(text)
        return cleaned

    def clean_text(self, text):
        # MODIFICACIÓN CLAVE 2:
        # Permitir letras, números y el guion (-).
        cleaned = re.sub(r'[^A-Z0-9-]', '', text.upper())
        
        # Validación de longitud (ajustada para placas largas con guiones)
        if 5 <= len(cleaned) <= 12: # Aumentar el límite a 12 para placas tipo NMW-006-A (9 caracteres)
            return cleaned
        return ""

    # ------------------------------
    # PROCESAMIENTO DE FRAME COMPLETO
    # ------------------------------
    def process_frame(self, frame):
        results = {'vehicles': [], 'plates': []}

        vehicles = self.detect_vehicles(frame)
        plates = self.detect_plates(frame)

        results['vehicles'] = vehicles

        for plate in plates:
            x1, y1, x2, y2 = plate['bbox']
            # Asegurar que el recorte no se salga de los límites del frame
            h, w, _ = frame.shape
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            plate_crop = frame[y1:y2, x1:x2]

            processed = self.preprocess_plate(plate_crop)
            plate_text = self.recognize_plate_text(processed)

            if plate_text:
                results['plates'].append({
                    'text': plate_text,
                    'bbox': plate['bbox'],
                    'confidence': plate['confidence'],
                    'crop': plate_crop # Añadir el recorte para dibujarlo en grande
                })

        return results


# --------------------------------------------------
# FUNCIÓN PRINCIPAL
# --------------------------------------------------
def main():
    alpr = ALPRSystem(
        vehicle_model_path="yolov8n.pt",
        plate_model_path="license_plate_detector.pt"
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: No se pudo acceder a la fuente de video/cámara.")
        return

    print("Sistema ALPR activo. Presiona 'q' para salir.")

    detected_plates_for_log = set() 

    TEXT_BOX_WIDTH = 250
    TEXT_BOX_HEIGHT = 80
    TEXT_SCALE = 1.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = alpr.process_frame(frame)

        num_vehicles = len(results['vehicles'])
        num_plates = len(results['plates'])

        # Dibujar detecciones de vehículos (manteniendo el contador)
        for vehicle in results['vehicles']:
            x1, y1, x2, y2 = vehicle['bbox']
            # Dibujar recuadro verde para el vehículo
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{vehicle['type']}",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Dibujar detecciones de placas y sus recuadros ampliados
        for i, plate in enumerate(results['plates']):
            text = plate['text']
            x1, y1, x2, y2 = plate['bbox']
            plate_crop = plate['crop']

            # 1. Recuadro rojo para la placa detectada en el vehículo
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # LÓGICA DE IMPRESIÓN EN CONSOLA (Desencadenada tras OCR)
            if text and text not in detected_plates_for_log:
                print(f"Placa detectada: {text}")
                detected_plates_for_log.add(text) # Agregar al set para no imprimir de nuevo

            # --- DIBUJAR RECUADRO GRANDE CON TEXTO Y PLACA AMPLIADA ---
            frame_h, frame_w, _ = frame.shape
            
            box_x = frame_w - TEXT_BOX_WIDTH - 20
            box_y = 50 + i * (TEXT_BOX_HEIGHT * 2 + 10) 

            if box_x < 0 or box_y + (TEXT_BOX_HEIGHT * 2) > frame_h:
                box_x = 20
                box_y = 50 + i * (TEXT_BOX_HEIGHT * 2 + 10)
                if box_y + (TEXT_BOX_HEIGHT * 2) > frame_h:
                    continue 

            # Dibujar el recuadro de fondo blanco
            cv2.rectangle(frame, (box_x, box_y), 
                          (box_x + TEXT_BOX_WIDTH, box_y + TEXT_BOX_HEIGHT), 
                          (255, 255, 255), cv2.FILLED)
            
            # Dibujar el texto de la placa en el recuadro blanco
            text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, 2)
            text_x = box_x + (TEXT_BOX_WIDTH - text_size[0]) // 2
            text_y = box_y + (TEXT_BOX_HEIGHT + text_size[1]) // 2
            cv2.putText(frame, text, (text_x, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, (0, 0, 0), 2)

            # Intentar redimensionar el recorte de la placa para mostrarlo debajo del texto
            try:
                plate_h, plate_w, _ = plate_crop.shape
                new_h = int((TEXT_BOX_WIDTH / plate_w) * plate_h)
                
                if new_h > TEXT_BOX_HEIGHT:
                    new_h = TEXT_BOX_HEIGHT
                    new_w = int((TEXT_BOX_HEIGHT / plate_h) * plate_w)
                else:
                    new_w = TEXT_BOX_WIDTH

                resized_plate = cv2.resize(plate_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

                plate_draw_x = box_x + (TEXT_BOX_WIDTH - new_w) // 2
                plate_draw_y = box_y + TEXT_BOX_HEIGHT + 5 

                cv2.rectangle(frame, (box_x, plate_draw_y - 2), 
                              (box_x + TEXT_BOX_WIDTH, plate_draw_y + new_h + 2), 
                              (255, 255, 255), cv2.FILLED)

                frame[plate_draw_y:plate_draw_y + new_h, 
                      plate_draw_x:plate_draw_x + new_w] = resized_plate
                
                cv2.rectangle(frame, (plate_draw_x - 1, plate_draw_y - 1), 
                              (plate_draw_x + new_w + 1, plate_draw_y + new_h + 1), 
                              (0, 0, 0), 1)

            except Exception as e:
                # Si falla el resize (e.g., dimensiones 0), se salta el dibujo ampliado
                # print(f"Error al redimensionar/dibujar la placa ampliada: {e}")
                pass
            

        # Mostrar conteo 
        cv2.putText(frame, f"Vehiculos: {num_vehicles}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Placas/Frame: {num_plates}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("ALPR System - YOLOv8 + OCR", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Sistema cerrado correctamente.")


if __name__ == "__main__":
    main()