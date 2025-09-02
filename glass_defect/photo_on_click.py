import cv2
import os

# Inizializza la videocamera
cap = cv2.VideoCapture(1, cv2.CAP_V4L2)
if not cap.isOpened():
    print("Errore: Impossibile aprire la videocamera.")
    exit()

# Variabile per memorizzare l'ultimo frame
last_frame = None
photo_counter = 1

# Funzione callback per il mouse
def scatta_foto(event, x, y, flags, param):
    global photo_counter
    if event == cv2.EVENT_LBUTTONDOWN:
        if last_frame is not None:
            filename = f"photo_{photo_counter}.jpg"
            cv2.imwrite(filename, last_frame)
            print(f"📸 Foto salvata come {filename}")
            photo_counter += 1

# Crea la finestra e registra la callback
cv2.namedWindow("Test Camera")
cv2.setMouseCallback("Test Camera", scatta_foto)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Errore: Impossibile leggere il frame.")
        break

    last_frame = frame.copy()
    cv2.imshow("Test Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
