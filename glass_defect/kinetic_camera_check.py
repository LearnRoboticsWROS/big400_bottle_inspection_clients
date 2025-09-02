import cv2, freenect
import numpy as np

def get_rgb():
    frame, _ = freenect.sync_get_video(format=freenect.VIDEO_RGB)
    if frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # OpenCV usa BGR

def main():
    print("Avvio preview... (q per uscire, s per snapshot)")
    while True:
        img = get_rgb()
        if img is None:
            print("Nessun frame dal Kinect (controlla alimentazione/adattatore).")
            break
        cv2.imshow("Kinect v1 RGB", img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('s'):
            cv2.imwrite("snapshot_kinect.jpg", img)
            print("Salvata snapshot_kinect.jpg")
    cv2.destroyAllWindows()
    freenect.sync_stop()

if __name__ == "__main__":
    main()
