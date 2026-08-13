import cv2

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

ret, frame = cap.read()
if ret:
    cv2.imshow("Vista previa", frame)
    print("Resolución:", frame.shape[1], "x", frame.shape[0])
    cv2.imwrite("test_camara.jpg", frame)
    print("Imagen guardada como test_camara.jpg")

cv2.waitKey(0)
cap.release()
cv2.destroyAllWindows()
