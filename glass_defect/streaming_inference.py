import cv2
import asyncio
import numpy as np
from inference_sdk import InferenceHTTPClient

# Inizializza il client per l'inferenza
CLIENT = InferenceHTTPClient(
    api_url="http://localhost:9001",  # Assicurati che il server sia in esecuzione
    api_key="EC9puzE6crcRm7buAF1S"   # Usa la tua API key
)

# Configura la videocamera
cap = cv2.VideoCapture(1, cv2.CAP_V4L2)  # Usa CAP_V4L2 per Jetson

if not cap.isOpened():
    print("Errore: Impossibile aprire la videocamera.")
    exit()

# Funzione asincrona per eseguire inferenza
async def process_frame(frame):
    result = await CLIENT.infer_async(frame, model_id="glass-defect/5")  # Usa infer_async
    return result

async def main():
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Errore: Impossibile leggere il frame.")
            break

        frame_count += 1
        if frame_count % 2 == 0:  # Elabora ogni 2° frame
            # Riduci la risoluzione per migliorare la velocità
            frame = cv2.resize(frame, (640, 480))

            # Chiamata asincrona per eseguire l'inferenza sul frame
            result = await process_frame(frame)

            # Controlla se ci sono predizioni nel risultato
            if 'predictions' in result and len(result['predictions']) > 0:
                # Disegna i bounding box su ogni oggetto rilevato
                for prediction in result['predictions']:
                    x = prediction.get('x')
                    y = prediction.get('y')
                    width = prediction.get('width')
                    height = prediction.get('height')
                    label = prediction.get('class')  # La classe del rilevamento
                    confidence = prediction.get('confidence', 0)  # Probabilità della previsione

                    if x is not None and y is not None and width is not None and height is not None:
                        # Calcola i bordi del bounding box
                        x_min = int(x - width / 2)
                        y_min = int(y - height / 2)
                        x_max = int(x + width / 2)
                        y_max = int(y + height / 2)

                        # Determina il colore del bounding box in base alla classe
                        if label == 'bottle':
                            color = (0, 255, 0)  # Verde
                        else:
                            color = (0, 0, 255)  # Rosso

                        # Disegna il bounding box sull'immagine
                        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
                        # Aggiungi il testo con il nome della classe e la probabilità
                        cv2.putText(frame, f'{label} ({confidence:.2f})', 
                                    (x_min, y_min - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            # Mostra l'immagine con il bounding box
            cv2.imshow("Inference", frame)

        # Se premi 'q', esci dal loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Rilascia la videocamera e chiudi la finestra
    cap.release()
    cv2.destroyAllWindows()

# Avvia il loop principale asincrono
asyncio.run(main())