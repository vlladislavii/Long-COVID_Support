import React, { useCallback, useState } from 'react';
import {
  View,
  Text,
  ScrollView,
  RefreshControl,
  StyleSheet,
  ActivityIndicator,
  TouchableOpacity,
} from 'react-native';
import { RiskBadge } from '../../components/RiskBadge';
import { ForecastChart } from '../../components/ForecastChart';
import { RiskTrendChart } from '../../components/RiskTrendChart';
import { AnomalyAlert } from '../../components/AnomalyAlert';
import { usePredictions } from '../../hooks/usePredictions';
import { useAnomalies } from '../../hooks/useAnomalies';
import { useAuth } from '../../hooks/useAuth';
import { useVitals } from '../../hooks/useVitals';
import { useWebSocketSync } from '../../hooks/useWebSocketSync';
import { colors, radius, space, tabular } from '../../theme';

/** How many vitals show before the reader asks for the rest. */
const PRIMARY_VITALS = 6;

interface VitalSpec {
  label: string;
  /** Reads the value off a measurement or baseline record. */
  read: (source: any) => number | undefined;
  unit?: string;
  decimals: number;
  /** Which direction of change is a good sign. */
  higherIsBetter: boolean;
}

const VITALS: VitalSpec[] = [
  { label: 'Heart rate', read: (s) => s?.heart_rate, unit: 'bpm', decimals: 0, higherIsBetter: false },
  { label: 'HRV (RMSSD)', read: (s) => s?.rmssd, unit: 'ms', decimals: 0, higherIsBetter: true },
  {
    label: 'Blood oxygen',
    read: (s) => (s?.average_spo2_value != null ? s.average_spo2_value * 100 : undefined),
    unit: '%',
    decimals: 0,
    higherIsBetter: true,
  },
  { label: 'Steps', read: (s) => s?.steps_count, decimals: 0, higherIsBetter: true },
  { label: 'Body temp', read: (s) => s?.body_temperature_avg, unit: '°C', decimals: 1, higherIsBetter: false },
  { label: 'Sleep quality', read: (s) => s?.how_sleep, decimals: 1, higherIsBetter: true },
  { label: 'Breathing', read: (s) => s?.s_covid_breath, unit: '/ 6', decimals: 0, higherIsBetter: false },
  { label: 'Fatigue', read: (s) => s?.s_covid_fatigue, unit: '/ 6', decimals: 0, higherIsBetter: false },
  { label: 'Pain', read: (s) => s?.s_covid_pain, unit: '/ 6', decimals: 0, higherIsBetter: false },
  { label: 'Brain fog', read: (s) => s?.s_covid_confusion, unit: '/ 6', decimals: 0, higherIsBetter: false },
];

function VitalTile({
  spec,
  current,
  baseline,
}: {
  spec: VitalSpec;
  current: number;
  baseline?: number;
}) {
  const format = (n: number) =>
    spec.decimals === 0 ? Math.round(n).toLocaleString() : n.toFixed(spec.decimals);

  const diff = baseline === undefined ? undefined : current - baseline;
  const rounded =
    diff === undefined
      ? undefined
      : Number(diff.toFixed(spec.decimals));

  let deltaColor: string = colors.textDim;
  let deltaText = '—';
  if (rounded !== undefined && rounded !== 0) {
    const improving = spec.higherIsBetter ? rounded > 0 : rounded < 0;
    deltaColor = improving ? colors.low : colors.elevated;
    deltaText = `${rounded > 0 ? '+' : '−'}${format(Math.abs(rounded))}`;
  }

  return (
    <View style={styles.tile}>
      <View style={styles.tileHead}>
        <Text style={styles.tileLabel} numberOfLines={1}>
          {spec.label}
        </Text>
        <Text style={[styles.tileDelta, { color: deltaColor }]}>{deltaText}</Text>
      </View>
      <View style={styles.tileValueRow}>
        <Text style={styles.tileValue}>{format(current)}</Text>
        {spec.unit ? <Text style={styles.tileUnit}>{spec.unit}</Text> : null}
      </View>
      <Text style={styles.tileBaseline}>
        {baseline === undefined ? 'no baseline yet' : `normal ${format(baseline)}`}
      </Text>
    </View>
  );
}

export default function DashboardScreen() {
  const { patientId } = useAuth();
  const { predictions, isLoading, refetch } = usePredictions(patientId || '');
  const { anomalies, refetch: refetchAnomalies } = useAnomalies(patientId || '');
  const { latestMeasurement, baseline, refetch: refetchVitals } = useVitals(patientId || '');
  const [refreshing, setRefreshing] = useState(false);
  const [showAllVitals, setShowAllVitals] = useState(false);

  const latestPrediction = predictions?.[0];
  const recentAnomalies = anomalies?.slice(0, 3) || [];

  const onRefresh = useCallback(async () => {
    setRefreshing(true);
    await Promise.all([refetch(), refetchVitals(), refetchAnomalies()]);
    setRefreshing(false);
  }, [refetch, refetchVitals, refetchAnomalies]);

  const handleSync = useCallback(() => {
    Promise.all([refetch(), refetchVitals(), refetchAnomalies()]).catch(console.error);
  }, [refetch, refetchVitals, refetchAnomalies]);

  useWebSocketSync(patientId || null, handleSync);

  if (isLoading) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={colors.low} />
        <Text style={styles.loadingText}>Loading your forecast…</Text>
      </View>
    );
  }

  const available = latestMeasurement
    ? VITALS.filter((spec) => spec.read(latestMeasurement) !== undefined)
    : [];
  const visible = showAllVitals ? available : available.slice(0, PRIMARY_VITALS);

  return (
    <ScrollView
      style={styles.container}
      showsVerticalScrollIndicator={false}
      contentContainerStyle={styles.content}
      refreshControl={
        <RefreshControl
          refreshing={refreshing}
          onRefresh={onRefresh}
          tintColor={colors.low}
          colors={[colors.low]}
        />
      }
    >
      {latestPrediction && (
        <RiskBadge
          riskScore={latestPrediction.risk_12h ?? 0}
          predictedAt={latestPrediction.predicted_at}
          uncertainty={latestPrediction.uncertainty ?? undefined}
          modelVersion={latestPrediction.model_version ?? undefined}
        />
      )}

      {predictions && predictions.length > 1 && (
        <RiskTrendChart predictions={predictions} />
      )}

      <View style={styles.card}>
        <View style={styles.cardHead}>
          <Text style={styles.cardTitle}>48-hour forecast</Text>
          <Text style={styles.cardSubtitle}>
            {latestPrediction?.uncertainty
              ? `The pale band on each bar is the model's ±${(
                  latestPrediction.uncertainty * 100
                ).toFixed(1)}% uncertainty.`
              : 'Pull down to refresh with the latest watch data.'}
          </Text>
        </View>
        {latestPrediction ? (
          <ForecastChart
            risk12h={latestPrediction.risk_12h ?? 0}
            risk24h={latestPrediction.risk_24h ?? 0}
            risk48h={latestPrediction.risk_48h ?? 0}
            uncertainty={latestPrediction.uncertainty ?? 0}
          />
        ) : (
          <View style={styles.emptyState}>
            <Text style={styles.emptyText}>
              No predictions yet. Pull down to generate your first forecast.
            </Text>
          </View>
        )}
      </View>

      {available.length > 0 && (
        <View style={styles.card}>
          <View style={styles.cardHead}>
            <Text style={styles.cardTitle}>Vitals vs your baseline</Text>
            <Text style={styles.cardSubtitle}>
              Latest watch sync against your low-risk normal.
            </Text>
          </View>

          <View style={styles.grid}>
            {visible.map((spec) => (
              <VitalTile
                key={spec.label}
                spec={spec}
                current={spec.read(latestMeasurement) as number}
                baseline={spec.read(baseline)}
              />
            ))}
          </View>

          {available.length > PRIMARY_VITALS && (
            <TouchableOpacity
              style={styles.moreButton}
              onPress={() => setShowAllVitals((value) => !value)}
              activeOpacity={0.7}
            >
              <Text style={styles.moreText}>
                {showAllVitals ? 'Show fewer' : `Show all ${available.length} signals`}
              </Text>
            </TouchableOpacity>
          )}
        </View>
      )}

      {recentAnomalies.length > 0 && (
        <View style={styles.section}>
          <Text style={styles.sectionTitle}>Recent alerts</Text>
          {recentAnomalies.map((anomaly) => (
            <AnomalyAlert
              key={anomaly.id}
              signal={anomaly.signal_name ?? 'Unknown'}
              score={anomaly.severity ?? 0}
              detectedAt={anomaly.detected_at}
              baseline={baseline}
            />
          ))}
        </View>
      )}

      {latestPrediction && (
        <Text style={styles.lastUpdated}>
          Last synced {new Date(latestPrediction.predicted_at).toLocaleString()}
        </Text>
      )}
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
  section: {
    gap: space.md,
    marginTop: space.sm,
  },
  sectionTitle: {
    fontSize: 16,
    fontWeight: '600',
    letterSpacing: -0.1,
    color: colors.text,
  },
  emptyState: {
    paddingVertical: space.xxxl,
    alignItems: 'center',
  },
  emptyText: {
    fontSize: 14,
    color: colors.textMuted,
    textAlign: 'center',
    lineHeight: 20,
  },
  grid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-between',
    rowGap: 10,
  },
  tile: {
    width: '48%',
    backgroundColor: colors.inset,
    borderRadius: radius.input,
    paddingVertical: space.md,
    paddingHorizontal: 14,
    gap: space.xs,
  },
  tileHead: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 6,
  },
  tileLabel: {
    flex: 1,
    fontSize: 11,
    fontWeight: '600',
    color: colors.textMuted,
  },
  tileDelta: {
    fontSize: 11,
    fontWeight: '700',
    ...tabular,
  },
  tileValueRow: {
    flexDirection: 'row',
    alignItems: 'baseline',
    gap: space.xs,
  },
  tileValue: {
    fontSize: 21,
    fontWeight: '700',
    letterSpacing: -0.4,
    color: colors.text,
    ...tabular,
  },
  tileUnit: {
    fontSize: 11,
    fontWeight: '600',
    color: colors.textMuted,
  },
  tileBaseline: {
    fontSize: 11,
    color: colors.textFaint,
    ...tabular,
  },
  moreButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 5,
    marginTop: 14,
    paddingVertical: 6,
  },
  moreText: {
    fontSize: 13,
    fontWeight: '600',
    color: colors.low,
  },
  lastUpdated: {
    fontSize: 12,
    color: colors.textDim,
    textAlign: 'center',
    marginTop: space.sm,
    ...tabular,
  },
});
