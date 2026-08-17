import { useState, useEffect, useCallback } from 'react';
import { getAnomalies, Anomaly } from '../services/api';

export const useAnomalies = (patientId: string) => {
  const [anomalies, setAnomalies] = useState<Anomaly[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchAnomalies = useCallback(async () => {
    if (!patientId) return;
    setIsLoading(true);
    setError(null);
    try {
      const response = await getAnomalies(patientId);
      setAnomalies(response.data);
    } catch (err: any) {
      setError(err.message || 'Failed to fetch anomalies');
    } finally {
      setIsLoading(false);
    }
  }, [patientId]);

  useEffect(() => {
    fetchAnomalies();
  }, [fetchAnomalies]);

  return { anomalies, isLoading, error, refetch: fetchAnomalies };
};
