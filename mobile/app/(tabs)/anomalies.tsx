import React, { useCallback, useMemo, useState } from 'react';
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
import { useVitals } from '../../hooks/useVitals';
import { Anomaly } from '../../services/api';
import { colors, space } from '../../theme';

/** "Today" / "Yesterday" / "26 August", so a long history stays scannable. */
function dayHeading(iso: string): string {
  const date = new Date(iso);
  const today = new Date();
  const yesterday = new Date();
  yesterday.setDate(today.getDate() - 1);

  if (date.toDateString() === today.toDateString()) return 'TODAY';
  if (date.toDateString() === yesterday.toDateString()) return 'YESTERDAY';
  return date
    .toLocaleDateString(undefined, { day: 'numeric', month: 'long' })
    .toUpperCase();
}

export default function AnomaliesScreen() {
  const { patientId } = useAuth();
  const { anomalies, isLoading, refetch } = useAnomalies(patientId || '');
  const { baseline } = useVitals(patientId || '');
  const [refreshing, setRefreshing] = useState(false);

  const onRefresh = useCallback(async () => {
    setRefreshing(true);
    await refetch();
    setRefreshing(false);
  }, [refetch]);

  const handleSync = useCallback(() => {
    refetch().catch(console.error);
  }, [refetch]);

  useWebSocketSync(patientId || null, handleSync);

  const groups = useMemo(() => {
    const buckets: { heading: string; items: Anomaly[] }[] = [];
    for (const anomaly of anomalies || []) {
      const heading = dayHeading(anomaly.detected_at);
      const last = buckets[buckets.length - 1];
      if (last && last.heading === heading) {
        last.items.push(anomaly);
      } else {
        buckets.push({ heading, items: [anomaly] });
      }
    }
    return buckets;
  }, [anomalies]);

  if (isLoading) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={colors.low} />
        <Text style={styles.loadingText}>Loading history…</Text>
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
          tintColor={colors.low}
          colors={[colors.low]}
        />
      }
      showsVerticalScrollIndicator={false}
    >
      <View style={styles.intro}>
        <Text style={styles.title}>Alert history</Text>
        <Text style={styles.subtitle}>
          Every rule-based alert your wearable data and check-ins have triggered.
        </Text>
      </View>

      {groups.length > 0 ? (
        groups.map((group) => (
          <View key={group.heading} style={styles.group}>
            <Text style={styles.groupHeading}>{group.heading}</Text>
            <View style={styles.groupItems}>
              {group.items.map((anomaly) => (
                <AnomalyAlert
                  key={anomaly.id}
                  signal={anomaly.signal_name ?? 'Unknown'}
                  score={anomaly.severity ?? 0}
                  detectedAt={anomaly.detected_at}
                  baseline={baseline}
                />
              ))}
            </View>
          </View>
        ))
      ) : (
        <View style={styles.emptyState}>
          <Text style={styles.emptyText}>No alerts recorded in your history.</Text>
        </View>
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
  group: {
    marginTop: 22,
  },
  groupHeading: {
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 1,
    color: colors.textFaint,
  },
  groupItems: {
    gap: 10,
    marginTop: 10,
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
});
