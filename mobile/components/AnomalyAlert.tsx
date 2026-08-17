import React from 'react';
import { View, Text, StyleSheet } from 'react-native';

interface AnomalyAlertProps {
  signal: string;
  score: number;
  detectedAt: string;
}

export function AnomalyAlert({ signal, score, detectedAt }: AnomalyAlertProps) {
  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.title}>⚠️ Anomaly Detected</Text>
        <Text style={styles.time}>{detectedAt}</Text>
      </View>
      <View style={styles.content}>
        <Text style={styles.signalName}>Signal: {signal}</Text>
        <Text style={styles.score}>Severity: {score.toFixed(2)}</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    backgroundColor: '#FFF8E1', // Subtle amber background
    borderRadius: 12,
    padding: 16,
    borderLeftWidth: 4,
    borderLeftColor: '#D4A017',
    marginVertical: 8,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 1 },
    shadowOpacity: 0.05,
    shadowRadius: 4,
    elevation: 2,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 8,
  },
  title: {
    color: '#D4A017',
    fontWeight: 'bold',
    fontSize: 16,
  },
  time: {
    color: '#4A6B5A',
    fontSize: 12,
  },
  content: {
    flexDirection: 'column',
    gap: 4,
  },
  signalName: {
    color: '#1A3C2A',
    fontSize: 14,
    fontWeight: '600',
  },
  score: {
    color: '#C25050',
    fontSize: 14,
    fontWeight: '500',
  }
});
