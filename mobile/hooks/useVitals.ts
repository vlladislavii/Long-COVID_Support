import { useState, useEffect, useCallback } from 'react';
import { getMeasurements, getPatientBaseline, Measurement } from '../services/api';

export const useVitals = (patientId: string) => {
  const [latestMeasurement, setLatestMeasurement] = useState<Measurement | null>(null);
  const [baseline, setBaseline] = useState<Record<string, number>>({});
  const [isLoading, setIsLoading] = useState(false);

  const fetchVitals = useCallback(async () => {
    if (!patientId) return;
    setIsLoading(true);
    try {
      const mRes = await getMeasurements(patientId);
      if (mRes.data && mRes.data.length > 0) {
        setLatestMeasurement(mRes.data[0]);
      }
      const bRes = await getPatientBaseline(patientId);
      if (bRes.data) {
        setBaseline(bRes.data);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setIsLoading(false);
    }
  }, [patientId]);

  useEffect(() => {
    fetchVitals();
  }, [fetchVitals]);

  return { latestMeasurement, baseline, isLoading, refetch: fetchVitals };
};
