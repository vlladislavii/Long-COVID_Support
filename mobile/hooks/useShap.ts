import { useState, useEffect, useCallback } from 'react';
import { getShapValues, ShapValues } from '../services/api';

export const useShap = (patientId: string) => {
  const [shapValues, setShapValues] = useState<ShapValues | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fetchShapValues = useCallback(async () => {
    if (!patientId) return;
    setIsLoading(true);
    setError(null);
    try {
      const response = await getShapValues(patientId);
      setShapValues(response.data);
    } catch (err: any) {
      setError(err.message || 'Failed to fetch SHAP values');
    } finally {
      setIsLoading(false);
    }
  }, [patientId]);

  useEffect(() => {
    fetchShapValues();
  }, [fetchShapValues]);

  return { shapValues, isLoading, error, refetch: fetchShapValues };
};
