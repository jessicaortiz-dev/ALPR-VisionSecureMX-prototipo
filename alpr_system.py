from ultralytics import YOLO
import cv2
import numpy as np
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from PIL import Image
import re

class ALPRSystem:
    def __init__(self, model_type='yolov8n.pt'):
        """
        Sistema de reconocimiento automatico de matriculas
        """
        print("Inicializamos sistema ALPR...")

        #Cargar modelo YOLOv8
        self.model=YOLO(model_type)
        self.conf_threshold=0.5

        print("Sistema de detección de matriculas ALPR inicializando correctamente")

    def detect_vehicles(self, frame):
        """
        Detecta vehículos en el frame
        """
        results= self.model(frame, verbose=False)

        vehicles=[]

        for result in results:
            for box in result.boxes:
                confidence=box.conf.item()
                class_id=int(box.cls.item())

                #Clases de vehículos en COCO dataset
                vehicle_classes={
                    2:'car',            #coche
                    3:'motorcycle',     #motocicleta
                    5:'bus',            #autobus
                    7:'truck'           #camion
                }

                if confidence > self.conf_threshold and class_id in vehicle_classes:
                    x1,y1,x2,y2= map(int,box.xyxy[0].tolist())

                    vehicles.append({
                        'bbox':[x1,y1,x2,y2],
                        'confidence':confidence,
                        'type':vehicle_classes[class_id],
                        'class_id': class_id
                    })

        return vehicles
    
    def extract_plate_region(self,frame,vehicle_bbox):
        """
        Extrae la region donde porbablemente esta la placa
        """

        x1,y1,x2,y2=vehicle_bbox

        #calcular region de placa(parte inferior del vehículo)
        height=y2-y1
        plate_height=int(height*0.25)  #25% de altura

        plate_y1=y2-plate_height
        plate_y2=y2

        #Asegurar que este dentro del frame
        plate_y1=max(plate_y1,y1)
        plate_y2=min(plate_y2,frame.shape[0])

        plate_region=frame[plate_y1:plate_y2,x1:x2]
        return plate_region,(x1,plate_y1,x2,plate_y2)
    
    def preprocess_plate(self,plate_image):
        """
        Preprocesa la imagen de la placa para OCR
        """
        if plate_image.size==0:
            return None
        
        #Convertir a escala de grises
        gray=cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        contrast_enhanced = clahe.apply(gray)

        # Binarización adaptativa
        binary = cv2.adaptiveThreshold(
            contrast_enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        # Operaciones morfológicas
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


        #Operaciones morfologicas para limpiar
        kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(2,2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return cleaned
    
    def recognize_plate_text(self, plate_image):
        """
        Reconoce el texto de la placa usando OCR
        """
        if plate_image is None:
            return ""
        
        try:
            # Configuración optimizada para placas
            config = (
                '--oem 3 --psm 8 -c '
                'tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 '
                'tessedit_char_blacklist=abcdefghijklmnopqrstuvwxyz!@#$%^&*()_+-=[]{}|;:,.<>?/'
            )
            
            text = pytesseract.image_to_string(plate_image, config=config)
            cleaned_text = self.clean_text(text)
            
            return cleaned_text
        except Exception as e:
            print(f"Error en OCR: {e}")
            return ""
    
    def clean_text(self, text):
        """
        Limpia y valida el texto reconocido
        """
        # Eliminar caracteres no alfanuméricos
        cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Validar formato básico (3-8 caracteres)
        if 3 <= len(cleaned) <= 8:
            return cleaned
        return ""
    
    def process_frame(self, frame):
        """
        Procesa un frame completo
        """
        # Detectar vehículos
        vehicles = self.detect_vehicles(frame)
        
        results = {
            'vehicles': vehicles,
            'plates': []
        }
        
        # Procesar cada vehículo detectado
        for vehicle in vehicles:
            bbox = vehicle['bbox']
            
            # Extraer región de placa
            plate_region, plate_bbox = self.extract_plate_region(frame, bbox)
            
            if plate_region.size > 0:
                # Preprocesar placa
                processed_plate = self.preprocess_plate(plate_region)
                
                if processed_plate is not None:
                    # Reconocer texto
                    plate_text = self.recognize_plate_text(processed_plate)
                    
                    if plate_text:
                        plate_info = {
                            'text': plate_text,
                            'vehicle_bbox': bbox,
                            'plate_bbox': plate_bbox,
                            'vehicle_type': vehicle['type'],
                            'confidence': vehicle['confidence']
                        }
                        results['plates'].append(plate_info)
        
        return results

def main():
    """
    Función principal - Sistema en tiempo real
    """
    # Configurar Tesseract (Windows)
    # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    
    # Inicializar sistema
    alpr = ALPRSystem('yolov8n.pt')
    
    # Inicializar cámara
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara")
        return
    
    print("Sistema ALPR iniciado. Presiona 'q' para salir.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Procesar frame
        results = alpr.process_frame(frame)
        
        # Dibujar resultados
        for vehicle in results['vehicles']:
            x1, y1, x2, y2 = vehicle['bbox']
            
            # Dibujar bounding box del vehículo
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{vehicle['type']} {vehicle['confidence']:.2f}", 
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Dibujar placas detectadas
        for plate in results['plates']:
            px1, py1, px2, py2 = plate['plate_bbox']
            
            # Dibujar bounding box de la placa
            cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 0, 255), 2)
            
            # Dibujar texto reconocido
            cv2.putText(frame, plate['text'], (px1, py1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            print(f"Placa detectada: {plate['text']}")
        
        # Mostrar estadísticas
        cv2.putText(frame, f"Vehiculos: {len(results['vehicles'])}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Placas: {len(results['plates'])}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Mostrar frame
        cv2.imshow('ALPR System - Reconocimiento de Matrículas', frame)
        
        # Salir con 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Liberar recursos
    cap.release()
    cv2.destroyAllWindows()
    print("Sistema cerrado.")

if __name__ == "__main__":
    main()





        

