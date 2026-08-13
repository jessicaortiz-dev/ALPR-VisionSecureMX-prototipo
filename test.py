from ultralytics import YOLO
model = YOLO("/Users/jessi/Documents/VIS_COMP/license_plate_detector.pt")
results = model("auto.jpg", show=True)


