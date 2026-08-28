import React, { useState, useEffect, useCallback } from 'react';
import {
  View,
  Text,
  ScrollView,
  TextInput,
  TouchableOpacity,
  StyleSheet,
  Alert,
  KeyboardAvoidingView,
  Platform,
  RefreshControl,
  ActivityIndicator,
} from 'react-native';
import { useSymptoms } from '../../hooks/useSymptoms';
import { useAuth } from '../../hooks/useAuth';
import { getCrashReports, CrashReport } from '../../services/api';
import { useWebSocketSync } from '../../hooks/useWebSocketSync';
import {
  colors,
  radius,
  space,
  tabular,
  severityLevel,
  riskColor,
  riskTint,
  SEVERITY_LABELS,
} from '../../theme';

const SCALE = [1, 2, 3, 4, 5, 6];

interface SymptomScaleProps {
  label: string;
  description: string;
  value: number;
  onValueChange: (value: number) => void;
}

/**
 * A six-step selector rather than a continuous slider: the scale is ordinal
 * with six named levels, so discrete targets are both more accurate and easier
 * to hit than dragging a thumb.
 */
function SymptomScale({ label, description, value, onValueChange }: SymptomScaleProps) {
  const accent = riskColor[severityLevel(value)];

  return (
    <View style={styles.scaleCard}>
      <View style={styles.scaleHead}>
        <Text style={styles.scaleLabel}>{label}</Text>
        <View style={[styles.severityChip, { backgroundColor: riskTint[severityLevel(value)] }]}>
          <Text style={[styles.severityText, { color: accent }]}>
            {SEVERITY_LABELS[value]}
          </Text>
        </View>
      </View>
      <Text style={styles.scaleDescription}>{description}</Text>

      <View style={styles.steps}>
        {SCALE.map((step) => {
          const selected = step === value;
          return (
            <TouchableOpacity
              key={step}
              style={[styles.step, selected && { backgroundColor: accent }]}
              onPress={() => onValueChange(step)}
              activeOpacity={0.7}
              accessibilityRole="button"
              accessibilityState={{ selected }}
              accessibilityLabel={`${label}: ${step}, ${SEVERITY_LABELS[step]}`}
            >
              <Text style={[styles.stepText, selected && styles.stepTextSelected]}>
                {step}
              </Text>
            </TouchableOpacity>
          );
        })}
      </View>

      <View style={styles.scaleEnds}>
        <Text style={styles.scaleEndText}>None</Text>
        <Text style={styles.scaleEndText}>Extreme</Text>
      </View>
    </View>
  );
}

export default function SymptomsScreen() {
  const { patientId } = useAuth();
  const [fatigue, setFatigue] = useState(1);
  const [pain, setPain] = useState(1);
  const [breath, setBreath] = useState(1);
  const [confusion, setConfusion] = useState(1);
  const [notes, setNotes] = useState('');
  const [history, setHistory] = useState<CrashReport[]>([]);
  const [refreshing, setRefreshing] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);

  const { submitSymptoms, isSubmitting } = useSymptoms();

  const fetchHistory = useCallback(async () => {
    if (!patientId) return;
    setIsLoadingHistory(true);
    try {
      const response = await getCrashReports(patientId);
      setHistory(response.data);
      // Auto-populate today's status if it exists
      if (response.data.length > 0) {
        const latest = response.data[0];
        const latestDate = new Date(latest.reported_at).toDateString();
        const today = new Date().toDateString();
        if (latestDate === today) {
          setFatigue(latest.s_covid_fatigue);
          setPain(latest.s_covid_pain);
          setBreath(latest.s_covid_breath);
          setConfusion(latest.s_covid_confusion);
          setNotes(latest.notes || '');
        }
      }
    } catch (error) {
      console.error('Failed to fetch history', error);
    } finally {
      setIsLoadingHistory(false);
    }
  }, [patientId]);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  const handleSync = useCallback(() => {
    fetchHistory().catch(console.error);
  }, [fetchHistory]);

  useWebSocketSync(patientId || null, handleSync);

  const onRefresh = async () => {
    setRefreshing(true);
    await fetchHistory();
    setRefreshing(false);
  };

  const handleSubmit = async () => {
    if (!patientId) return;
    await submitSymptoms({
      patient_id: patientId,
      s_covid_fatigue: fatigue,
      s_covid_pain: pain,
      s_covid_breath: breath,
      s_covid_confusion: confusion,
      notes: notes.trim() || undefined,
    });

    Alert.alert(
      'Check-in saved',
      'Your symptoms have been recorded. Thank you for contributing to your health profile.',
      [{ text: 'OK' }]
    );
    fetchHistory();
  };

  const formatDay = (dateString: string) =>
    new Date(dateString).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });

  const formatTime = (dateString: string) =>
    new Date(dateString).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  const maxSeverity = (item: CrashReport) =>
    Math.max(
      item.s_covid_fatigue,
      item.s_covid_pain,
      item.s_covid_breath,
      item.s_covid_confusion
    );

  if (isLoadingHistory) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={colors.low} />
        <Text style={styles.loadingText}>Syncing history…</Text>
      </View>
    );
  }

  return (
    <KeyboardAvoidingView
      style={{ flex: 1 }}
      behavior={Platform.OS === 'ios' ? 'padding' : undefined}
    >
      <ScrollView
        style={styles.container}
        contentContainerStyle={styles.content}
        keyboardShouldPersistTaps="handled"
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={onRefresh} />}
        showsVerticalScrollIndicator={false}
      >
        <View style={styles.intro}>
          <Text style={styles.title}>How are you feeling today?</Text>
          <Text style={styles.subtitle}>
            Rate each symptom from 1 (none) to 6 (extreme). Your check-in teaches the
            model your personal patterns.
          </Text>
        </View>

        <View style={styles.scales}>
          <SymptomScale
            label="Fatigue"
            description="Overall tiredness and lack of energy"
            value={fatigue}
            onValueChange={setFatigue}
          />
          <SymptomScale
            label="Pain"
            description="Chest pain or pressure"
            value={pain}
            onValueChange={setPain}
          />
          <SymptomScale
            label="Breathing"
            description="Shortness of breath or difficulty"
            value={breath}
            onValueChange={setBreath}
          />
          <SymptomScale
            label="Brain fog"
            description="Confusion, difficulty concentrating"
            value={confusion}
            onValueChange={setConfusion}
          />
        </View>

        <View style={styles.notesCard}>
          <Text style={styles.notesLabel}>
            Notes <Text style={styles.notesOptional}>(optional)</Text>
          </Text>
          <TextInput
            style={styles.notesInput}
            value={notes}
            onChangeText={setNotes}
            placeholder="Anything worth remembering — activity, sleep, stress…"
            placeholderTextColor={colors.textDim}
            multiline
            textAlignVertical="top"
          />
        </View>

        <TouchableOpacity
          style={[styles.submitButton, isSubmitting && styles.submitDisabled]}
          onPress={handleSubmit}
          disabled={isSubmitting}
          activeOpacity={0.8}
        >
          <Text style={[styles.submitText, isSubmitting && styles.submitTextDisabled]}>
            {isSubmitting ? 'Saving…' : "Save today's check-in"}
          </Text>
        </TouchableOpacity>

        <View style={styles.historyCard}>
          <Text style={styles.historyTitle}>Your history</Text>
          {history.length === 0 ? (
            <Text style={styles.emptyHistory}>No check-ins recorded yet.</Text>
          ) : (
            history.map((item, index) => {
              const crash = maxSeverity(item) >= 4;
              const scores = [
                { key: 'F', value: item.s_covid_fatigue },
                { key: 'P', value: item.s_covid_pain },
                { key: 'B', value: item.s_covid_breath },
                { key: 'C', value: item.s_covid_confusion },
              ];
              return (
                <View
                  key={item.id}
                  style={[
                    styles.historyRow,
                    index < history.length - 1 && styles.historyRowDivider,
                  ]}
                >
                  <View style={styles.historyDate}>
                    <Text style={styles.historyDay}>{formatDay(item.reported_at)}</Text>
                    <Text style={styles.historyTime}>{formatTime(item.reported_at)}</Text>
                  </View>
                  <View style={styles.historyBody}>
                    <View
                      style={[
                        styles.statusChip,
                        { backgroundColor: crash ? colors.highTint : colors.lowTint },
                      ]}
                    >
                      <Text
                        style={[
                          styles.statusText,
                          { color: crash ? colors.high : colors.low },
                        ]}
                      >
                        {crash ? 'PEM crash' : 'Normal'}
                      </Text>
                    </View>
                    <View style={styles.scoreRow}>
                      {scores.map((score) => {
                        const severe = score.value >= 4;
                        return (
                          <View
                            key={score.key}
                            style={[
                              styles.scorePill,
                              severe && { backgroundColor: colors.highTint },
                            ]}
                          >
                            <Text
                              style={[
                                styles.scoreText,
                                severe && { color: colors.high },
                              ]}
                            >
                              {score.key} {score.value}
                            </Text>
                          </View>
                        );
                      })}
                    </View>
                    {item.notes ? (
                      <Text style={styles.historyNotes}>{item.notes}</Text>
                    ) : null}
                  </View>
                </View>
              );
            })
          )}
        </View>
      </ScrollView>
    </KeyboardAvoidingView>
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
  scales: {
    gap: 10,
    marginTop: 18,
  },
  scaleCard: {
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: 14,
    padding: space.lg,
  },
  scaleHead: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 10,
  },
  scaleLabel: {
    fontSize: 15,
    fontWeight: '600',
    color: colors.text,
  },
  scaleDescription: {
    fontSize: 12,
    lineHeight: 16,
    color: colors.textFaint,
    marginTop: space.xs,
  },
  severityChip: {
    borderRadius: radius.pill,
    paddingVertical: 4,
    paddingHorizontal: 10,
  },
  severityText: {
    fontSize: 11,
    fontWeight: '700',
  },
  steps: {
    flexDirection: 'row',
    gap: 6,
    marginTop: space.md,
  },
  step: {
    flex: 1,
    height: 44,
    borderRadius: radius.step,
    backgroundColor: colors.inset,
    alignItems: 'center',
    justifyContent: 'center',
  },
  stepText: {
    fontSize: 15,
    fontWeight: '600',
    color: colors.textMuted,
    ...tabular,
  },
  stepTextSelected: {
    fontWeight: '700',
    color: colors.onAccent,
  },
  scaleEnds: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 7,
  },
  scaleEndText: {
    fontSize: 10,
    fontWeight: '500',
    color: colors.textDim,
  },
  notesCard: {
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: 14,
    padding: space.lg,
    marginTop: 14,
  },
  notesLabel: {
    fontSize: 13,
    fontWeight: '600',
    color: colors.text,
  },
  notesOptional: {
    fontWeight: '400',
    color: colors.textFaint,
  },
  notesInput: {
    backgroundColor: colors.inset,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: radius.input,
    paddingVertical: 13,
    paddingHorizontal: 14,
    minHeight: 90,
    marginTop: 10,
    fontSize: 14,
    lineHeight: 20,
    color: colors.text,
  },
  submitButton: {
    height: 52,
    borderRadius: radius.input,
    backgroundColor: colors.low,
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: space.xl,
  },
  submitDisabled: {
    backgroundColor: colors.disabledSurface,
  },
  submitText: {
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: 0.1,
    color: colors.onAccent,
  },
  submitTextDisabled: {
    color: colors.disabledText,
  },
  historyCard: {
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: radius.card,
    padding: space.xl,
    marginTop: 28,
  },
  historyTitle: {
    fontSize: 16,
    fontWeight: '600',
    letterSpacing: -0.1,
    color: colors.text,
  },
  emptyHistory: {
    fontSize: 14,
    color: colors.textFaint,
    marginTop: space.md,
  },
  historyRow: {
    flexDirection: 'row',
    gap: 14,
    paddingVertical: 14,
  },
  historyRowDivider: {
    borderBottomWidth: 1,
    borderBottomColor: colors.divider,
  },
  historyDate: {
    width: 60,
    gap: 2,
  },
  historyDay: {
    fontSize: 13,
    fontWeight: '700',
    color: colors.text,
    ...tabular,
  },
  historyTime: {
    fontSize: 11,
    color: colors.textFaint,
    ...tabular,
  },
  historyBody: {
    flex: 1,
    gap: 7,
    alignItems: 'flex-start',
  },
  statusChip: {
    borderRadius: radius.pill,
    paddingVertical: 3,
    paddingHorizontal: 9,
  },
  statusText: {
    fontSize: 11,
    fontWeight: '700',
  },
  scoreRow: {
    flexDirection: 'row',
    gap: 6,
  },
  scorePill: {
    backgroundColor: colors.inset,
    borderRadius: 6,
    paddingVertical: 3,
    paddingHorizontal: 7,
  },
  scoreText: {
    fontSize: 11,
    fontWeight: '600',
    color: colors.textMuted,
    ...tabular,
  },
  historyNotes: {
    fontSize: 12,
    lineHeight: 17,
    color: colors.textFaint,
  },
});
