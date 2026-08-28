from fastapi import WebSocket
from collections import defaultdict
import uuid

class Notifier:
    def __init__(self):
        # Map patient_id to a list of active websocket connections
        self.active_connections: dict[str, list[WebSocket]] = defaultdict(list)

    async def connect(self, websocket: WebSocket, patient_id: str):
        await websocket.accept()
        self.active_connections[patient_id].append(websocket)

    def disconnect(self, websocket: WebSocket, patient_id: str):
        if websocket in self.active_connections[patient_id]:
            self.active_connections[patient_id].remove(websocket)

    async def notify(self, patient_id: str, message: str = "UPDATE"):
        """Push a message to all connected devices for this patient."""
        for connection in self.active_connections[patient_id]:
            try:
                await connection.send_text(message)
            except Exception:
                pass

# Global singleton
notifier = Notifier()
