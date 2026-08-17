import React, { useCallback, useState } from 'react';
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

// Hardcoded for now — in a real app this comes from auth/context
const PATIENT_ID = 'f0f65e96-ba24-477a-8f6e-a639499916a5';

const COLORS = {
  primary: '#2D8A4E',
  lightGreenBg: '#F0F9F4',
  muted: '#A8D5BA',
  darkText: '#1A3C2A',
  bodyText: '#4A6B5A',
  white: '#FFFFFF',
  background: '#F5F5F5',
};

export default function DashboardScreen() {
  const { predictions, isLoading, refetch } = usePredictions(PATIENT_ID);
  const { anomalies } = useAnomalies(PATIENT_ID);
  const [refreshing, setRefreshing] = useState(false);

  const latestPrediction = predictions?.[0];

  const onRefresh = useCallback(async () => {
    setRefreshing(true);
    await refetch();
    setRefreshing(false);
  }, [refetch]);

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
      {/* Disclaimer */}
      <View style={styles.disclaimerBanner}>
        <Text style={styles.disclaimerText}>
          Research tool only · Consult your healthcare provider
        </Text>
      </View>

      {/* Risk Badge */}
      {latestPrediction && (
        <RiskBadge riskScore={latestPrediction.risk_12h ?? 0} />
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
      {anomalies && anomalies.length > 0 && (
        <View style={styles.section}>
          <Text style={styles.sectionTitle}>Recent Alerts</Text>
          {anomalies.slice(0, 3).map((anomaly) => (
            <AnomalyAlert
              key={anomaly.id}
              signal={anomaly.signal ?? 'Unknown'}
              score={anomaly.anomaly_score ?? 0}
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
});
