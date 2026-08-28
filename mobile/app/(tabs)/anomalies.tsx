import React, { useCallback, useState } from 'react';
import {
  View,
  Text,
  ScrollView,
  RefreshControl,
  StyleSheet,
  ActivityIndicator,
} from 'react-native';
import { AnomalyAlert } from '../../components/AnomalyAlert';
import { useAnomalies } from '../../hooks/useAnomalies';
import { useAuth } from '../../hooks/useAuth';
import { useWebSocketSync } from '../../hooks/useWebSocketSync';

const COLORS = {
  primary: '#2D8A4E',
  lightGreenBg: '#F0F9F4',
  muted: '#A8D5BA',
  darkText: '#1A3C2A',
  bodyText: '#4A6B5A',
  white: '#FFFFFF',
  background: '#F5F5F5',
};

export default function AnomaliesScreen() {
  const { patientId } = useAuth();
  const { anomalies, isLoading, refetch } = useAnomalies(patientId || '');
  const [refreshing, setRefreshing] = useState(false);

  const onRefresh = useCallback(async () => {
    setRefreshing(true);
    await refetch();
    setRefreshing(false);
  }, [refetch]);

  const handleSync = React.useCallback(() => {
    refetch().catch(console.error);
  }, [refetch]);

  useWebSocketSync(patientId || null, handleSync);

  if (isLoading) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={COLORS.primary} />
        <Text style={styles.loadingText}>Loading history...</Text>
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
      <View style={styles.header}>
        <Text style={styles.headerText}>Anomaly History</Text>
        <Text style={styles.subText}>
          A historical record of all instant rule-based alerts triggered by your wearable data.
        </Text>
      </View>

      {anomalies && anomalies.length > 0 ? (
        <View style={styles.section}>
          {anomalies.map((anomaly) => (
            <AnomalyAlert
              key={anomaly.id}
              signal={anomaly.signal_name ?? 'Unknown'}
              score={anomaly.severity ?? 0}
              detectedAt={anomaly.detected_at}
            />
          ))}
        </View>
      ) : (
        <View style={styles.emptyState}>
          <Text style={styles.emptyText}>
            No anomalies recorded in your history.
          </Text>
        </View>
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
  header: {
    marginBottom: 24,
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
    lineHeight: 20,
    letterSpacing: 0.2,
  },
  section: {
    marginTop: 8,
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
});
