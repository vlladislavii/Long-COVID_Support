import { useState } from 'react';
import { createSymptomLog, SymptomLogPayload } from '../services/api';

export const useSymptoms = () => {
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState(false);

  const submitSymptoms = async (data: SymptomLogPayload) => {
    setIsSubmitting(true);
    setError(null);
    setSuccess(false);
    try {
      await createSymptomLog(data);
      setSuccess(true);
    } catch (err: any) {
      setError(err.message || 'Failed to submit symptom log');
    } finally {
      setIsSubmitting(false);
    }
  };

  return { submitSymptoms, isSubmitting, error, success };
};
