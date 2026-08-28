import { useEffect } from 'react';
import { API_URL } from '../services/api';

// Convert http://localhost:8000 to ws://localhost:8000
const getWsUrl = (patientId: string) => {
  const wsBase = API_URL.replace('http://', 'ws://').replace('https://', 'wss://');
  return `${wsBase}/ws/${patientId}`;
};

export const useWebSocketSync = (patientId: string | null, onSyncRequired: () => void) => {
  useEffect(() => {
    if (!patientId) return;

    let ws: WebSocket;
    let reconnectTimer: ReturnType<typeof setTimeout>;

    const connect = () => {
      ws = new WebSocket(getWsUrl(patientId));

      ws.onmessage = (event) => {
        if (event.data === 'UPDATE') {
          onSyncRequired();
        }
      };

      ws.onerror = (error) => {
        console.warn('WebSocket error', error);
      };

      ws.onclose = () => {
        // Simple reconnect logic
        reconnectTimer = setTimeout(connect, 3000);
      };
    };

    connect();

    return () => {
      clearTimeout(reconnectTimer);
      if (ws) {
        ws.onclose = null; // Prevent reconnect on unmount
        ws.close();
      }
    };
  }, [patientId, onSyncRequired]);
};
