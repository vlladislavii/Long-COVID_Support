import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import {
  colors,
  radius,
  space,
  tabular,
  RiskLevel,
  riskColor,
  riskTint,
  riskName,
} from '../theme';

interface AnomalyAlertProps {
  signal: string;
  score: number;
  detectedAt: string;
  baseline?: Record<string, number> | null;
}

interface AnomalyDetail {
  title: string;
  description: string;
  level: RiskLevel;
}

function describe(
  signal: string,
  value: number,
  baseline?: Record<string, number> | null
): AnomalyDetail {
  const base = (key: string) => baseline?.[key];

  switch (signal) {
    case 'rmssd': {
      const normal = base('rmssd');
      return {
        title: 'HRV crash detected',
        description: normal
          ? `Heart-rate variability fell to ${value.toFixed(1)} ms against your ${normal.toFixed(1)} ms baseline.`
          : `Heart-rate variability fell to ${value.toFixed(1)} ms.`,
        level: 'high',
      };
    }
    case 'heart_rate': {
      const normal = base('heart_rate');
      return {
        title: 'Resting HR spike',
        description: normal
          ? `Resting heart rate reached ${Math.round(value)} bpm — ${Math.round(
              value - normal
            )} above your ${Math.round(normal)} bpm baseline.`
          : `Resting heart rate reached ${Math.round(value)} bpm.`,
        level: 'elevated',
      };
    }
    case 's_covid_fatigue':
      return {
        title: 'Severe fatigue',
        description: `You logged fatigue at ${Math.round(value)} of 6 in your check-in.`,
        level: 'high',
      };
    case 's_covid_pain':
      return {
        title: 'Severe pain',
        description: `You logged pain at ${Math.round(value)} of 6 in your check-in.`,
        level: 'high',
      };
    case 's_covid_breath':
      return {
        title: 'Breathing difficulty',
        description: `You logged breathing difficulty at ${Math.round(value)} of 6.`,
        level: 'high',
      };
    case 's_covid_confusion':
      return {
        title: 'Severe brain fog',
        description: `You logged brain fog at ${Math.round(value)} of 6 in your check-in.`,
        level: 'high',
      };
    default:
      return {
        title: 'Signal anomaly',
        description: `Abnormal readings detected in ${signal}.`,
        level: 'elevated',
      };
  }
}

export function AnomalyAlert({ signal, score, detectedAt, baseline }: AnomalyAlertProps) {
  const detail = describe(signal, score, baseline);
  const accent = riskColor[detail.level];

  const time = new Date(detectedAt).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  });

  return (
    <View style={[styles.card, { borderLeftColor: accent }]}>
      <View style={styles.head}>
        {/* Severity is named as well as coloured, so it survives greyscale. */}
        <View style={[styles.chip, { backgroundColor: riskTint[detail.level] }]}>
          <Text style={[styles.chipText, { color: accent }]}>
            {riskName[detail.level]}
          </Text>
        </View>
        <Text style={styles.title} numberOfLines={1}>
          {detail.title}
        </Text>
        <Text style={styles.time}>{time}</Text>
      </View>
      <Text style={styles.description}>{detail.description}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
    borderLeftWidth: 3,
    borderRadius: 14,
    padding: 14,
    gap: space.sm,
  },
  head: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: space.sm,
  },
  chip: {
    borderRadius: radius.pill,
    paddingVertical: 3,
    paddingHorizontal: 9,
  },
  chipText: {
    fontSize: 11,
    fontWeight: '700',
  },
  title: {
    flex: 1,
    fontSize: 14,
    fontWeight: '600',
    color: colors.text,
  },
  time: {
    fontSize: 12,
    color: colors.textFaint,
    ...tabular,
  },
  description: {
    fontSize: 13,
    lineHeight: 18,
    color: colors.textMuted,
  },
});
