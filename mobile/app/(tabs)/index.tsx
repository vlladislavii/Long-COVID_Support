import React, { useCallback, useState, useEffect } from 'react';
import {
  View,
  Text,
  ScrollView,
  RefreshControl,
  StyleSheet,
  ActivityIndicator,
} from 'react-native';
import { RiskBadge } from '../../components/RiskBadge';
import { ForecastChart } from '../../components/ForecastChart';
import { AnomalyAlert } from '../../components/AnomalyAlert';
import { usePredictions } from '../../hooks/usePredictions';
import { useAnomalies } from '../../hooks/useAnomalies';
import { useAuth } from '../../hooks/useAuth';
import { useVitals } from '../../hooks/useVitals';

const COLORS = {
  primary: '#2D8A4E',
  lightGreenBg: '#F0F9F4',
  muted: '#A8D5BA',
  darkText: '#1A3C2A',
  bodyText: '#4A6B5A',
  white: '#FFFFFF',
  background: '#F5F5F5',
  alert: '#C25050',
};

function VitalComparison({ label, current, baseline, unit }: any) {
  if (current === undefined || baseline === undefined) return null;
  const currentVal = Math.round(current);
  const baseVal = Math.round(baseline);
  const diff = currentVal - baseVal;
  
  return (
    <View style={styles.vitalItem}>
      <Text style={styles.vitalLabel}>{label}</Text>
      <View style={styles.vitalValues}>
        <Text style={styles.vitalCurrent}>{currentVal} {unit}</Text>
        <Text style={styles.vitalBaseline}>Normal: {baseVal}</Text>
      </View>
      <Text style={[styles.vitalDiff, { color: diff === 0 ? 'transparent' : (label === 'HRV (RMSSD)' ? diff < 0 : diff > 0) ? COLORS.alert : COLORS.primary }]}>
        {diff > 0 ? '+' : ''}{diff} {unit}
      </Text>
    </View>
  );
}

export default function DashboardScreen() {
  const { patientId } = useAuth();
  const { predictions, isLoading, refetch } = usePredictions(patientId || '');
  const { anomalies } = useAnomalies(patientId || '');
  const { latestMeasurement, baseline, refetch: refetchVitals } = useVitals(patientId || '');
  const [refreshing, setRefreshing] = useState(false);

  const latestPrediction = predictions?.[0];

  const recentAnomalies = anomalies?.filter((a) => {
    if (!latestMeasurement) return true;
    const measurementTime = new Date(latestMeasurement.time).getTime();
    const anomalyTime = new Date(a.detected_at).getTime();
    // Only show anomalies if their timestamp matches the very latest measurement in the system
    // (allowing a small 1-minute buffer for floating point or timestamp differences)
    return Math.abs(measurementTime - anomalyTime) < 60 * 1000;
  });

  const onRefresh = useCallback(async () => {
    setRefreshing(true);
    await Promise.all([refetch(), refetchVitals()]);
    setRefreshing(false);
  }, [refetch, refetchVitals]);

  // Auto-refresh polling every 10 seconds
  useEffect(() => {
    const intervalId = setInterval(() => {
      // Background refresh without triggering the loading spinner
      Promise.all([refetch(), refetchVitals()]).catch(console.error);
    }, 10000);
    return () => clearInterval(intervalId);
  }, [refetch, refetchVitals]);

  if (isLoading && !predictions) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={COLORS.primary} />
        <Text style={styles.loadingText}>Loading your forecast...</Text>
      </View>
    );
  }

  return (
    <ScrollView
      style={styles.container}
      contentContainerStyle={styles.content}
      refreshControl={
        <RefreshControl
          refreshing={refreshing}
          onRefresh={onRefresh}
          tintColor={COLORS.primary}
          colors={[COLORS.primary]}
        />
      }
    >
      {/* Risk Badge */}
      {latestPrediction && (
        <RiskBadge riskScore={latestPrediction.risk_12h ?? 0} />
      )}

      {/* Current Vitals vs Baseline */}
      {latestMeasurement && (
        <View style={styles.card}>
          <Text style={styles.cardTitle}>Current Vitals vs Normal Baseline</Text>
          <Text style={styles.cardSubtitle}>
            Comparing your latest wearable data to your low-risk baseline
          </Text>
          <ScrollView style={{ maxHeight: 180 }} nestedScrollEnabled showsVerticalScrollIndicator={true}>
            <View style={styles.vitalsGrid}>
              <VitalComparison 
                label="Heart Rate" 
                current={latestMeasurement.heart_rate} 
                baseline={baseline.heart_rate} 
                unit="bpm" 
              />
              <VitalComparison 
                label="HRV (RMSSD)" 
                current={latestMeasurement.rmssd} 
                baseline={baseline.rmssd} 
                unit="ms" 
              />
              <VitalComparison 
                label="Blood Oxygen" 
                current={latestMeasurement.average_spo2_value ? latestMeasurement.average_spo2_value * 100 : undefined} 
                baseline={baseline.average_spo2_value ? baseline.average_spo2_value * 100 : undefined} 
                unit="%" 
              />
              <VitalComparison 
                label="Steps" 
                current={latestMeasurement.steps_count} 
                baseline={baseline.steps_count} 
                unit="steps" 
              />
              <VitalComparison 
                label="Body Temp" 
                current={latestMeasurement.body_temperature_avg} 
                baseline={baseline.body_temperature_avg} 
                unit="°C" 
              />
              <VitalComparison 
                label="Sleep Quality" 
                current={latestMeasurement.how_sleep} 
                baseline={baseline.how_sleep} 
                unit="" 
              />
              <VitalComparison 
                label="Breathing Difficulty" 
                current={latestMeasurement.s_covid_breath} 
                baseline={baseline.s_covid_breath} 
                unit="/ 6" 
              />
              <VitalComparison 
                label="Fatigue Severity" 
                current={latestMeasurement.s_covid_fatigue} 
                baseline={baseline.s_covid_fatigue} 
                unit="/ 6" 
              />
              <VitalComparison 
                label="Pain Level" 
                current={latestMeasurement.s_covid_pain} 
                baseline={baseline.s_covid_pain} 
                unit="/ 6" 
              />
              <VitalComparison 
                label="Brain Fog" 
                current={latestMeasurement.s_covid_confusion} 
                baseline={baseline.s_covid_confusion} 
                unit="/ 6" 
              />
            </View>
          </ScrollView>
        </View>
      )}

      {/* Forecast Chart */}
      <View style={styles.card}>
        <Text style={styles.cardTitle}>48-Hour Risk Forecast</Text>
        <Text style={styles.cardSubtitle}>
          Pull down to refresh with latest watch data
        </Text>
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

      {/* Anomaly Alerts */}
      {recentAnomalies && recentAnomalies.length > 0 && (
        <View style={styles.section}>
          <Text style={styles.sectionTitle}>Recent Alerts</Text>
          {recentAnomalies.slice(0, 3).map((anomaly) => (
            <AnomalyAlert
              key={anomaly.id}
              signal={anomaly.signal_name ?? 'Unknown'}
              score={anomaly.severity ?? 0}
              detectedAt={anomaly.detected_at}
            />
          ))}
        </View>
      )}

      {/* Last Updated */}
      {latestPrediction && (
        <Text style={styles.lastUpdated}>
          Last updated:{' '}
          {new Date(latestPrediction.predicted_at).toLocaleString()}
        </Text>
      )}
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
  disclaimerBanner: {
    backgroundColor: COLORS.lightGreenBg,
    paddingVertical: 8,
    paddingHorizontal: 16,
    borderRadius: 8,
    marginBottom: 20,
    borderWidth: 1,
    borderColor: COLORS.muted + '60',
  },
  disclaimerText: {
    fontSize: 12,
    color: COLORS.bodyText,
    textAlign: 'center',
    letterSpacing: 0.3,
    fontWeight: '500',
  },
  card: {
    backgroundColor: COLORS.white,
    borderRadius: 16,
    padding: 20,
    marginTop: 16,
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
  section: {
    marginTop: 24,
  },
  sectionTitle: {
    fontSize: 17,
    fontWeight: '700',
    color: COLORS.darkText,
    marginBottom: 12,
    letterSpacing: 0.2,
  },
  emptyState: {
    paddingVertical: 32,
    alignItems: 'center',
  },
  emptyText: {
    fontSize: 14,
    color: COLORS.bodyText,
    textAlign: 'center',
    lineHeight: 20,
  },
  lastUpdated: {
    fontSize: 12,
    color: COLORS.bodyText,
    textAlign: 'center',
    marginTop: 24,
    letterSpacing: 0.3,
  },
  vitalsGrid: {
    marginTop: 8,
    gap: 12,
  },
  vitalItem: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingVertical: 8,
    borderBottomWidth: 1,
    borderBottomColor: COLORS.muted + '30',
  },
  vitalLabel: {
    flex: 1,
    fontSize: 14,
    fontWeight: '600',
    color: COLORS.darkText,
  },
  vitalValues: {
    flex: 1,
    alignItems: 'center',
  },
  vitalCurrent: {
    fontSize: 16,
    fontWeight: '700',
    color: COLORS.darkText,
  },
  vitalBaseline: {
    fontSize: 11,
    color: COLORS.bodyText,
    marginTop: 2,
  },
  vitalDiff: {
    flex: 1,
    textAlign: 'right',
    fontSize: 14,
    fontWeight: '700',
  },
});
