#!/usr/bin/env python3
#############################################################################
# @file camera-test-csi-click.py
# @brief Test CSI Camera IMX219 sulla Jetson Xavier NX con salvataggio immagine al click
#############################################################################

import cv2

# Funzione per generare la pipeline GStreamer
def gstreamer_pipeline(
    capture_width=640,
    capture_height=480,
    display_width=640,
    display_height=480,
    framerate=30,
    flip_method=0,
):
    return (
        "nvarguscamerasrc ! "
        "video/x-raw(memory:NVMM), "
        "width=(int)%d, height=(int)%d, "
        "format=(string)NV12, framerate=(fraction)%d/1 ! "
        "nvvidconv flip-method=%d ! "
        "video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink"
        % (
            capture_width,
            capture_height,
            framerate,
            flip_method,
            display_width,
            display_height,
        )
    )

# Inizializza videocamera CSI con pipeline GStreamer
cap = cv2.VideoCapture(gstreamer_pipeline(flip_method=2), cv2.CAP_GSTREAMER)
if not cap.isOpened():
    print("Errore: impossibile aprire la videocamera CSI.")
    exit()

# Variabili globali
last_frame = None
photo_counter = 1

# Callback del click mouse
def scatta_foto(event, x, y, flags, param):
    global photo_counter
    if event == cv2.EVENT_LBUTTONDOWN:
        if last_frame is not None:
            filename = f"photo_csi_{photo_counter}.jpg"
            cv2.imwrite(filename, last_frame)
            print(f"📸 Foto salvata come {filename}")
            photo_counter += 1

# Finestra e callback
cv2.namedWindow("CSI Camera")
cv2.setMouseCallback("CSI Camera", scatta_foto)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Errore: Impossibile leggere il frame.")
        break

    last_frame = frame.copy()
    cv2.imshow("CSI Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
