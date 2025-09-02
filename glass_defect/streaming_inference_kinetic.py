import cv2, freenect
import asyncio
import numpy as np
from inference_sdk import InferenceHTTPClient

# Inizializza il client per l'inferenza (server locale sulla Jetson)
CLIENT = InferenceHTTPClient(
    api_url="http://localhost:9001",
    api_key="EC9puzE6crcRm7buAF1S"
)

def get_rgb():
    frame, _ = freenect.sync_get_video(format=freenect.VIDEO_RGB)
    if frame is None:
        return None
    # libfreenect -> RGB; OpenCV usa BGR
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

# Funzione asincrona per eseguire inferenza
async def process_frame(frame):
    # usa la stessa firma che ti funzionava
    return await CLIENT.infer_async(frame, model_id="glass-defect/5")

async def main():
    frame_count = 0
    while True:
        frame = get_rgb()
        if frame is None:
            print("Errore: Impossibile leggere il frame dalla Kinect.")
            break

        frame_count += 1
        if frame_count % 2 == 0:  # elabora ogni 2° frame
            # riduci la risoluzione per velocità
            frame_resized = cv2.resize(frame, (640, 480))
            try:
                result = await process_frame(frame_resized)
            except TypeError:
                # fallback nel caso la tua versione accetti solo posizionali
                result = await CLIENT.infer_async(frame_resized, "glass-defect/5")

            # disegna bbox se presenti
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
                    color = (0,255,0) if label == 'bottle' else (0,0,255)
                    cv2.rectangle(frame_resized, (x_min, y_min), (x_max, y_max), color, 2)
                    cv2.putText(frame_resized, f'{label} ({conf:.2f})',
                                (x_min, max(20, y_min-10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            # mostra il frame (ridimensionato con eventuali bbox)
            cv2.imshow("Inference", frame_resized)
        else:
            # mostra i frame dispari non elaborati per fluidità
            cv2.imshow("Inference", frame)

        # tasto 'q' per uscire
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    freenect.sync_stop()
    cv2.destroyAllWindows()

# Avvia il loop principale asincrono
asyncio.run(main())
