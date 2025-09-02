import cv2
import asyncio
import numpy as np
from inference_sdk import InferenceHTTPClient

# Inizializza il client per l'inferenza (server locale sulla Jetson)
CLIENT = InferenceHTTPClient(
    api_url="http://localhost:9001",
    api_key="EC9puzE6crcRm7buAF1S"
)

# --- Pipeline CSI (uguale alla tua) ---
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
        f"width=(int){capture_width}, height=(int){capture_height}, "
        "format=(string)NV12, "
        f"framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink drop=true max-buffers=1"
    )

# Apri la CSI via GStreamer
cap = cv2.VideoCapture(gstreamer_pipeline(flip_method=2), cv2.CAP_GSTREAMER)

if not cap.isOpened():
    print("Errore: Impossibile aprire la videocamera CSI (GStreamer).")
    raise SystemExit(1)

# Funzione asincrona per eseguire inferenza
async def process_frame(frame):
    # stessa firma che ti funzionava
    return await CLIENT.infer_async(frame, model_id="glass-defect/5")

async def main():
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Errore: Impossibile leggere il frame dalla CSI.")
            break

        frame_count += 1
        if frame_count % 2 == 0:  # elabora un frame ogni 2
            # la pipeline già esce a display_width x display_height; ridimensiono comunque, nel dubbio
            frame_resized = cv2.resize(frame, (640, 480))
            try:
                result = await process_frame(frame_resized)
            except TypeError:
                # fallback per eventuali firme diverse
                result = await CLIENT.infer_async(frame_resized, "glass-defect/5")

            if 'predictions' in result and len(result['predictions']) > 0:
                for p in result['predictions']:
                    x = p.get('x'); y = p.get('y')
                    w = p.get('width'); h = p.get('height')
                    label = p.get('class', 'obj')
                    conf = p.get('confidence', 0.0)
                    if None in (x, y, w, h):
                        continue
                    x_min = int(x - w/2); y_min = int(y - h/2)
                    x_max = int(x + w/2); y_max = int(y + h/2)
                    color = (0, 255, 0) if label == 'bottle' else (0, 0, 255)
                    cv2.rectangle(frame_resized, (x_min, y_min), (x_max, y_max), color, 2)
                    cv2.putText(frame_resized, f'{label} ({conf:.2f})',
                                (x_min, max(20, y_min - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.imshow("Inference (CSI)", frame_resized)
        else:
            cv2.imshow("Inference (CSI)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Avvia il loop principale asincrono
asyncio.run(main())
