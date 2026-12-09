# OBSOLETO: este archivo llama a `detect_target_person`, un método que no existe en
# VisionDetector, y no usa el protocolo del hub. Usa `websocket/vision_node.py`.
import asyncio
import json
import cv2
import numpy as np
import websockets
from detector import VisionDetector

vision_detector = VisionDetector()


async def run_vision_node():
    # Conexión directa al servidor WebSocket local
    async with websockets.connect("ws://localhost:8766", max_size=None) as websocket:
        async for incoming_message in websocket:
            if not isinstance(incoming_message, bytes):
                continue

            image_buffer = np.frombuffer(incoming_message, dtype=np.uint8)
            decoded_frame = cv2.imdecode(image_buffer, cv2.IMREAD_COLOR)
            if decoded_frame is None:
                continue

            detection_result = await asyncio.to_thread(
                vision_detector.detect_target_person,
                decoded_frame
            )

            await websocket.send(json.dumps({"detection": detection_result}))


if __name__ == "__main__":
    asyncio.run(run_vision_node())
    
#Este websocker no tiene nada bien definido, es solo una base de un websocket que recibe imagenes