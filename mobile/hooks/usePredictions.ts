import { useState, useEffect, useCallback } from 'react';
import { getPredictions, triggerInference, Prediction } from '../services/api';

export const usePredictions = (patientId: string) => {
  const [predictions, setPredictions] = useState<Prediction[] | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchPredictions = useCallback(async () => {
    if (!patientId) return;
    setIsLoading(true);
    setError(null);
    try {
      const response = await getPredictions(patientId);
      setPredictions(response.data);
    } catch (err: any) {
      setError(err.message || 'Failed to fetch predictions');
    } finally {
      setIsLoading(false);
    }
  }, [patientId]);

  useEffect(() => {
    fetchPredictions();
  }, [fetchPredictions]);

  const runNewInference = async () => {
    try {
      setIsLoading(true);
      await triggerInference(patientId);
      await fetchPredictions();
    } catch (err: any) {
      setError(err.message || 'Failed to trigger inference');
      setIsLoading(false);
    }
  };

  return { predictions, isLoading, error, refetch: fetchPredictions, triggerInference: runNewInference };
};
