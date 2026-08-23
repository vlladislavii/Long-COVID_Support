import { useState } from 'react';
import { createCrashReport, CrashReportPayload } from '../services/api';

export const useSymptoms = () => {
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState(false);

  const submitSymptoms = async (data: CrashReportPayload) => {
    setIsSubmitting(true);
    setError(null);
    setSuccess(false);
    try {
      await createCrashReport(data);
      setSuccess(true);
    } catch (err: any) {
      setError(err.message || 'Failed to log crash report');
    } finally {
      setIsSubmitting(false);
    }
  };

  return { submitSymptoms, isSubmitting, error, success };
};
