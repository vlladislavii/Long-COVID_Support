import React from 'react';
import { View, Text, StyleSheet } from 'react-native';

interface RiskBadgeProps {
  riskScore: number; // 0 to 1
}

export function RiskBadge({ riskScore }: RiskBadgeProps) {
  const percentage = (riskScore * 100).toFixed(1);
  
  let backgroundColor = '#2D8A4E'; // green
  if (riskScore >= 0.7) backgroundColor = '#C25050'; // red
  else if (riskScore >= 0.3) backgroundColor = '#D4A017'; // amber
  
  return (
    <View style={[styles.container, { backgroundColor }]}>
      <Text style={styles.text}>12h Risk: {percentage}%</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    paddingHorizontal: 16,
    paddingVertical: 8,
    borderRadius: 20,
    alignSelf: 'flex-start',
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 4,
    elevation: 3,
  },
  text: {
    color: '#FFFFFF',
    fontWeight: '600',
    fontSize: 14,
  },
});
