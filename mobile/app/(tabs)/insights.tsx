import React from 'react';
import {
  View,
  Text,
  ScrollView,
  StyleSheet,
  ActivityIndicator,
} from 'react-native';
import { ShapChart } from '../../components/ShapChart';
import { useShap } from '../../hooks/useShap';
import { usePredictions } from '../../hooks/usePredictions';
import { useAuth } from '../../hooks/useAuth';

const COLORS = {
  primary: '#2D8A4E',
  lightGreenBg: '#F0F9F4',
  muted: '#A8D5BA',
  darkText: '#1A3C2A',
  bodyText: '#4A6B5A',
  white: '#FFFFFF',
  background: '#F5F5F5',
};

export default function InsightsScreen() {
  const { patientId } = useAuth();
  const { shapValues, isLoading: shapLoading, refetch: refetchShap } = useShap(patientId || '');
  const { predictions, isLoading: predLoading, refetch: refetchPredictions } = usePredictions(patientId || '');

  React.useEffect(() => {
    const intervalId = setInterval(() => {
      if (patientId) {
        Promise.all([refetchPredictions(), refetchShap()]).catch(console.error);
      }
    }, 10000);
    return () => clearInterval(intervalId);
  }, [refetchPredictions, refetchShap, patientId]);

  const latestPrediction = predictions?.[0];
  const isLoading = shapLoading || predLoading;

  if (isLoading) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={COLORS.primary} />
        <Text style={styles.loadingText}>Analysing your data...</Text>
      </View>
    );
  }

  return (
    <ScrollView
      style={styles.container}
      contentContainerStyle={styles.content}
    >
      {/* Header */}
      <Text style={styles.headerText}>Why is my risk score this level?</Text>
      <Text style={styles.subText}>
        The AI explains which signals from your watch and symptom logs
        contributed most to today's forecast.
      </Text>

      {/* SHAP Feature Importance */}
      <View style={styles.card}>
        <Text style={styles.cardTitle}>Feature Importance</Text>
        <Text style={styles.cardSubtitle}>
          Which signals contributed most to today's forecast
        </Text>
        {shapValues && Object.keys(shapValues).length > 0 ? (
          <ShapChart shapValues={shapValues} />
        ) : (
          <View style={styles.emptyState}>
            <Text style={styles.emptyText}>
              No SHAP analysis available yet. Run a prediction from the
              Dashboard first.
            </Text>
          </View>
        )}
      </View>

      {/* Model Confidence */}
      {latestPrediction && (
        <View style={styles.card}>
          <Text style={styles.cardTitle}>Model Confidence</Text>
          <Text style={styles.cardSubtitle}>
            How certain is the AI about its prediction
          </Text>
          <View style={styles.confidenceRow}>
            <View style={styles.confidenceItem}>
              <Text style={styles.confidenceLabel}>Uncertainty</Text>
              <Text style={styles.confidenceValue}>
                ±{((latestPrediction.uncertainty ?? 0) * 100).toFixed(1)}%
              </Text>
            </View>
            <View style={styles.confidenceItem}>
              <Text style={styles.confidenceLabel}>Model Version</Text>
              <Text style={styles.confidenceValue}>
                {latestPrediction.model_version ?? 'N/A'}
              </Text>
            </View>
          </View>
          <View style={styles.confidenceBar}>
            <View
              style={[
                styles.confidenceFill,
                {
                  width: `${Math.max(10, (1 - (latestPrediction.uncertainty ?? 0)) * 100)}%`,
                },
              ]}
            />
          </View>
          <View style={styles.confidenceLabels}>
            <Text style={styles.confidenceLabelSmall}>Low confidence</Text>
            <Text style={styles.confidenceLabelSmall}>High confidence</Text>
          </View>
        </View>
      )}

      {/* Disclaimer */}
      <View style={styles.disclaimerCard}>
        <Text style={styles.disclaimerTitle}>About these insights</Text>
        <Text style={styles.disclaimerBody}>
          SHAP (SHapley Additive exPlanations) values show how much each
          input signal pushed the risk score up or down. Larger bars mean a
          stronger influence on the prediction. This is a research tool — 
          always consult your healthcare provider for medical decisions.
        </Text>
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: COLORS.background,
  },
  content: {
    padding: 20,
    paddingBottom: 40,
  },
  loadingContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: COLORS.background,
    gap: 12,
  },
  loadingText: {
    fontSize: 14,
    color: COLORS.bodyText,
    letterSpacing: 0.3,
  },
  headerText: {
    fontSize: 22,
    fontWeight: '700',
    color: COLORS.darkText,
    letterSpacing: 0.2,
  },
  subText: {
    fontSize: 14,
    color: COLORS.bodyText,
    marginTop: 6,
    marginBottom: 24,
    lineHeight: 20,
    letterSpacing: 0.2,
  },
  card: {
    backgroundColor: COLORS.white,
    borderRadius: 16,
    padding: 20,
    marginBottom: 16,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 2,
  },
  cardTitle: {
    fontSize: 17,
    fontWeight: '700',
    color: COLORS.darkText,
    letterSpacing: 0.2,
  },
  cardSubtitle: {
    fontSize: 13,
    color: COLORS.bodyText,
    marginTop: 4,
    marginBottom: 16,
    letterSpacing: 0.2,
  },
  emptyState: {
    paddingVertical: 24,
    alignItems: 'center',
  },
  emptyText: {
    fontSize: 14,
    color: COLORS.bodyText,
    textAlign: 'center',
    lineHeight: 20,
  },
  confidenceRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 16,
  },
  confidenceItem: {
    alignItems: 'center',
    flex: 1,
  },
  confidenceLabel: {
    fontSize: 12,
    color: COLORS.bodyText,
    letterSpacing: 0.3,
    marginBottom: 4,
  },
  confidenceValue: {
    fontSize: 18,
    fontWeight: '700',
    color: COLORS.darkText,
  },
  confidenceBar: {
    height: 8,
    backgroundColor: COLORS.muted + '30',
    borderRadius: 4,
    overflow: 'hidden',
  },
  confidenceFill: {
    height: '100%',
    backgroundColor: COLORS.primary,
    borderRadius: 4,
  },
  confidenceLabels: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 6,
  },
  confidenceLabelSmall: {
    fontSize: 11,
    color: COLORS.bodyText + '80',
    letterSpacing: 0.2,
  },
  disclaimerCard: {
    backgroundColor: COLORS.lightGreenBg,
    borderRadius: 16,
    padding: 20,
    marginTop: 8,
    borderWidth: 1,
    borderColor: COLORS.muted + '40',
  },
  disclaimerTitle: {
    fontSize: 14,
    fontWeight: '600',
    color: COLORS.darkText,
    marginBottom: 8,
  },
  disclaimerBody: {
    fontSize: 13,
    color: COLORS.bodyText,
    lineHeight: 19,
    letterSpacing: 0.2,
  },
});
