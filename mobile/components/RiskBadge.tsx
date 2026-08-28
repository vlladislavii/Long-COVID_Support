import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import {
  colors,
  radius,
  space,
  tabular,
  riskLevel,
  riskColor,
  riskTint,
  riskName,
} from '../theme';

interface RiskBadgeProps {
  /** 0 to 1. */
  riskScore: number;
  predictedAt?: string;
  uncertainty?: number;
  modelVersion?: string;
}

/** Where the three zones sit on the 0-100 gauge. */
const LOW_MAX = 30;
const ELEVATED_MAX = 70;

export function RiskBadge({
  riskScore,
  predictedAt,
  uncertainty,
  modelVersion,
}: RiskBadgeProps) {
  const percentage = riskScore * 100;
  const level = riskLevel(riskScore);
  const accent = riskColor[level];

  // Each zone fills only as far as the score reaches into it, so the gauge
  // reads as one continuous 0-100 scale split at the risk thresholds.
  const lowFill = Math.min(percentage / LOW_MAX, 1) * 100;
  const elevatedFill =
    Math.min(Math.max(percentage - LOW_MAX, 0) / (ELEVATED_MAX - LOW_MAX), 1) * 100;
  const highFill =
    Math.min(Math.max(percentage - ELEVATED_MAX, 0) / (100 - ELEVATED_MAX), 1) * 100;

  const footer = [
    predictedAt
      ? `Updated ${new Date(predictedAt).toLocaleTimeString([], {
          hour: '2-digit',
          minute: '2-digit',
        })}`
      : null,
    uncertainty !== undefined ? `±${(uncertainty * 100).toFixed(1)}% uncertainty` : null,
    modelVersion ? `model ${modelVersion}` : null,
  ]
    .filter(Boolean)
    .join('  ·  ');

  return (
    <View style={styles.card}>
      <View style={styles.head}>
        <View style={styles.headLeft}>
          <Text style={styles.eyebrow}>12-HOUR RISK</Text>
          <Text style={[styles.metric, { color: accent }]}>
            {percentage.toFixed(1)}%
          </Text>
        </View>
        <View style={[styles.chip, { backgroundColor: riskTint[level] }]}>
          <Text style={[styles.chipText, { color: accent }]}>{riskName[level]}</Text>
        </View>
      </View>

      <View style={styles.gauge}>
        <View style={styles.zones}>
          <View style={[styles.zone, styles.zoneLow, { flex: LOW_MAX }]}>
            <View style={[styles.zoneFill, { flex: lowFill, backgroundColor: colors.low }]} />
            <View style={{ flex: 100 - lowFill }} />
          </View>
          <View
            style={[styles.zone, styles.zoneElevated, { flex: ELEVATED_MAX - LOW_MAX }]}
          >
            <View
              style={[
                styles.zoneFill,
                { flex: elevatedFill, backgroundColor: colors.elevated },
              ]}
            />
            <View style={{ flex: 100 - elevatedFill }} />
          </View>
          <View style={[styles.zone, styles.zoneHigh, { flex: 100 - ELEVATED_MAX }]}>
            <View style={[styles.zoneFill, { flex: highFill, backgroundColor: colors.high }]} />
            <View style={{ flex: 100 - highFill }} />
          </View>
        </View>

        <View style={styles.zoneLabels}>
          <Text
            style={[
              styles.zoneLabel,
              { flex: LOW_MAX, color: level === 'low' ? colors.low : colors.textDim },
            ]}
          >
            LOW
          </Text>
          <Text
            style={[
              styles.zoneLabel,
              {
                flex: ELEVATED_MAX - LOW_MAX,
                textAlign: 'center',
                color: level === 'elevated' ? colors.elevated : colors.textDim,
              },
            ]}
          >
            ELEVATED
          </Text>
          <Text
            style={[
              styles.zoneLabel,
              {
                flex: 100 - ELEVATED_MAX,
                textAlign: 'right',
                color: level === 'high' ? colors.high : colors.textDim,
              },
            ]}
          >
            HIGH
          </Text>
        </View>
      </View>

      {footer ? <Text style={styles.footer}>{footer}</Text> : null}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: radius.card,
    padding: space.xl,
    gap: space.lg,
  },
  head: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    justifyContent: 'space-between',
    gap: space.md,
  },
  headLeft: {
    gap: 7,
  },
  eyebrow: {
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 1,
    color: colors.textFaint,
  },
  metric: {
    fontSize: 46,
    fontWeight: '700',
    letterSpacing: -1.8,
    lineHeight: 48,
    ...tabular,
  },
  chip: {
    borderRadius: radius.pill,
    paddingVertical: 7,
    paddingHorizontal: 13,
  },
  chipText: {
    fontSize: 12,
    fontWeight: '700',
    letterSpacing: 0.2,
  },
  gauge: {
    gap: 7,
  },
  zones: {
    flexDirection: 'row',
    gap: 4,
  },
  zone: {
    flexDirection: 'row',
    height: 8,
    borderRadius: 4,
    overflow: 'hidden',
  },
  zoneLow: {
    backgroundColor: colors.inset,
  },
  zoneElevated: {
    backgroundColor: colors.elevatedTrack,
  },
  zoneHigh: {
    backgroundColor: colors.highTrack,
  },
  zoneFill: {
    height: '100%',
    borderRadius: 4,
  },
  zoneLabels: {
    flexDirection: 'row',
    gap: 4,
  },
  zoneLabel: {
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.6,
  },
  footer: {
    borderTopWidth: 1,
    borderTopColor: colors.divider,
    paddingTop: space.lg - 2,
    fontSize: 12,
    color: colors.textFaint,
    ...tabular,
  },
});
