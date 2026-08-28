import React from 'react';
import { View, Text, ScrollView, StyleSheet, ActivityIndicator } from 'react-native';
import { ShapChart } from '../../components/ShapChart';
import { useShap } from '../../hooks/useShap';
import { usePredictions } from '../../hooks/usePredictions';
import { useAuth } from '../../hooks/useAuth';
import { useWebSocketSync } from '../../hooks/useWebSocketSync';
import { colors, radius, space, tabular } from '../../theme';

export default function InsightsScreen() {
  const { patientId } = useAuth();
  const { shapValues, isLoading: shapLoading, refetch: refetchShap } = useShap(patientId || '');
  const {
    predictions,
    isLoading: predLoading,
    refetch: refetchPredictions,
  } = usePredictions(patientId || '');

  const handleSync = React.useCallback(() => {
    Promise.all([refetchPredictions(), refetchShap()]).catch(console.error);
  }, [refetchPredictions, refetchShap]);

  useWebSocketSync(patientId || null, handleSync);

  const latestPrediction = predictions?.[0];
  const isLoading = shapLoading || predLoading;

  if (isLoading) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={colors.low} />
        <Text style={styles.loadingText}>Analysing your data…</Text>
      </View>
    );
  }

  const uncertainty = latestPrediction?.uncertainty ?? 0;
  const confidence = Math.max(10, (1 - uncertainty) * 100);

  return (
    <ScrollView
      style={styles.container}
      contentContainerStyle={styles.content}
      showsVerticalScrollIndicator={false}
    >
      <View style={styles.intro}>
        <Text style={styles.title}>Why is my risk this level?</Text>
        <Text style={styles.subtitle}>
          The signals from your watch and check-ins that the model leaned on most for
          today's forecast.
        </Text>
      </View>

      <View style={styles.card}>
        <View style={styles.cardHead}>
          <Text style={styles.cardTitle}>Signal influence</Text>
          <Text style={styles.cardSubtitle}>
            Each signal's share of the model's total attention, strongest first.
          </Text>
        </View>
        {shapValues && Object.keys(shapValues).length > 0 ? (
          <ShapChart shapValues={shapValues} />
        ) : (
          <View style={styles.emptyState}>
            <Text style={styles.emptyText}>
              No analysis available yet. Run a prediction from the Dashboard first.
            </Text>
          </View>
        )}
      </View>

      {latestPrediction && (
        <View style={styles.card}>
          <View style={styles.cardHead}>
            <Text style={styles.cardTitle}>Model confidence</Text>
            <Text style={styles.cardSubtitle}>
              How certain the model is about today's forecast.
            </Text>
          </View>

          <View style={styles.statRow}>
            <View style={styles.stat}>
              <Text style={styles.statLabel}>Uncertainty</Text>
              <Text style={styles.statValue}>±{(uncertainty * 100).toFixed(1)}%</Text>
            </View>
            <View style={styles.stat}>
              <Text style={styles.statLabel}>Model version</Text>
              <Text style={styles.statValue}>{latestPrediction.model_version ?? 'N/A'}</Text>
            </View>
          </View>

          <View style={styles.meter}>
            <View style={[styles.meterFill, { flex: confidence }]} />
            <View style={{ flex: 100 - confidence }} />
          </View>
          <View style={styles.meterLabels}>
            <Text style={styles.meterLabel}>Low confidence</Text>
            <Text style={styles.meterLabel}>High confidence</Text>
          </View>
        </View>
      )}

      <View style={styles.about}>
        <Text style={styles.aboutTitle}>About these insights</Text>
        <Text style={styles.aboutBody}>
          Influence is measured by muting each signal in turn and seeing how far the
          model's output moves. It tells you which signals mattered, not whether they
          pushed your risk up or down. This is a research tool — always consult your
          healthcare provider for medical decisions.
        </Text>
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: colors.background,
  },
  content: {
    padding: space.xl,
    paddingBottom: space.xxxl,
    gap: 14,
  },
  loadingContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: colors.background,
    gap: space.md,
  },
  loadingText: {
    fontSize: 14,
    color: colors.textMuted,
    letterSpacing: 0.3,
  },
  intro: {
    gap: 6,
    marginBottom: space.xs,
  },
  title: {
    fontSize: 26,
    fontWeight: '700',
    letterSpacing: -0.6,
    lineHeight: 30,
    color: colors.text,
  },
  subtitle: {
    fontSize: 14,
    lineHeight: 20,
    color: colors.textMuted,
  },
  card: {
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: radius.card,
    padding: space.xl,
  },
  cardHead: {
    gap: space.xs,
    marginBottom: space.lg + 2,
  },
  cardTitle: {
    fontSize: 16,
    fontWeight: '600',
    letterSpacing: -0.1,
    color: colors.text,
  },
  cardSubtitle: {
    fontSize: 13,
    lineHeight: 17,
    color: colors.textMuted,
  },
  emptyState: {
    paddingVertical: space.xxl,
    alignItems: 'center',
  },
  emptyText: {
    fontSize: 14,
    color: colors.textMuted,
    textAlign: 'center',
    lineHeight: 20,
  },
  statRow: {
    flexDirection: 'row',
    gap: 10,
  },
  stat: {
    flex: 1,
    backgroundColor: colors.inset,
    borderRadius: radius.input,
    paddingVertical: space.md,
    paddingHorizontal: 14,
    gap: 5,
  },
  statLabel: {
    fontSize: 11,
    fontWeight: '600',
    color: colors.textMuted,
  },
  statValue: {
    fontSize: 21,
    fontWeight: '700',
    letterSpacing: -0.4,
    color: colors.text,
    ...tabular,
  },
  meter: {
    flexDirection: 'row',
    height: 8,
    borderRadius: 4,
    backgroundColor: colors.inset,
    overflow: 'hidden',
    marginTop: space.lg,
  },
  meterFill: {
    height: '100%',
    borderRadius: 4,
    backgroundColor: colors.low,
  },
  meterLabels: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 7,
  },
  meterLabel: {
    fontSize: 11,
    color: colors.textDim,
  },
  about: {
    backgroundColor: colors.inset,
    borderWidth: 1,
    borderColor: colors.lineStrong,
    borderRadius: radius.card,
    paddingVertical: 18,
    paddingHorizontal: space.xl,
  },
  aboutTitle: {
    fontSize: 13,
    fontWeight: '600',
    color: colors.text,
  },
  aboutBody: {
    fontSize: 13,
    lineHeight: 19,
    color: colors.textMuted,
    marginTop: 9,
  },
});
