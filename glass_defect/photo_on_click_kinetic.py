#!/usr/bin/env python3
import cv2, freenect, os
from datetime import datetime

window_name = "Kinect v1 RGB (click o 's' per salvare, 'q' per uscire)"
last_frame = None
photo_counter = 1

def get_rgb_bgr():
    """Acquisisce un frame RGB dal Kinect e lo converte in BGR (OpenCV)."""
    frame_rgb, _ = freenect.sync_get_video(format=freenect.VIDEO_RGB)
    if frame_rgb is None:
        return None
    return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

def save_frame(img):
    """Salva il frame BGR su disco nella cartella corrente."""
    global photo_counter
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"kinect_{ts}_{photo_counter:04d}.jpg"
    filepath = os.path.join(os.getcwd(), filename)
    ok = cv2.imwrite(filepath, img)
    print(("📸 Salvata: " if ok else "❌ Errore salvataggio: ") + filepath)
    photo_counter += 1

def on_mouse(event, x, y, flags, userdata):
    """Callback mouse: salva al click sinistro."""
    if event == cv2.EVENT_LBUTTONDOWN and last_frame is not None:
        save_frame(last_frame)

def main():
    global last_frame
    print("Avvio preview... (q per uscire, s per salvare, click per salvare)")

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        img = get_rgb_bgr()
        if img is None:
            print("Nessun frame dal Kinect (controlla alimentazione/adattatore).")
            break

        last_frame = img.copy()
        cv2.imshow(window_name, img)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('s') and last_frame is not None:
            save_frame(last_frame)

    cv2.destroyAllWindows()
    freenect.sync_stop()

if __name__ == "__main__":
    main()
