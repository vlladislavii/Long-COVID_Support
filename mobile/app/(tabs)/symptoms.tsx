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
import Slider from '@react-native-community/slider';
import { useSymptoms } from '../../hooks/useSymptoms';
import { useAuth } from '../../hooks/useAuth';
import { getCrashReports, CrashReport } from '../../services/api';
import { useWebSocketSync } from '../../hooks/useWebSocketSync';

const COLORS = {
  primary: '#2D8A4E',
  lightGreenBg: '#F0F9F4',
  muted: '#A8D5BA',
  darkText: '#1A3C2A',
  bodyText: '#4A6B5A',
  white: '#FFFFFF',
  background: '#F5F5F5',
  alertRed: '#C25050',
  warningOrange: '#E89B3B',
};

const SEVERITY_LABELS: Record<number, string> = {
  1: 'None',
  2: 'Very Mild',
  3: 'Mild',
  4: 'Moderate',
  5: 'Severe',
  6: 'Extreme',
};

const getSeverityColor = (value: number) => {
  if (value <= 2) return COLORS.primary;
  if (value <= 3) return COLORS.warningOrange;
  return COLORS.alertRed;
};

interface SymptomSliderProps {
  label: string;
  description: string;
  value: number;
  onValueChange: (val: number) => void;
}

function SymptomSlider({ label, description, value, onValueChange }: SymptomSliderProps) {
  return (
    <View style={styles.sliderCard}>
      <View style={styles.sliderHeader}>
        <Text style={styles.sliderLabel}>{label}</Text>
        <View style={[styles.severityBadge, { backgroundColor: getSeverityColor(value) + '20' }]}>
          <Text style={[styles.severityText, { color: getSeverityColor(value) }]}>
            {SEVERITY_LABELS[value]}
          </Text>
        </View>
      </View>
      <Text style={styles.sliderDescription}>{description}</Text>
      <Slider
        style={styles.slider}
        minimumValue={1}
        maximumValue={6}
        step={1}
        value={value}
        onValueChange={onValueChange}
        minimumTrackTintColor={getSeverityColor(value)}
        maximumTrackTintColor={COLORS.muted + '40'}
        thumbTintColor={getSeverityColor(value)}
      />
      <View style={styles.scaleLabels}>
        <Text style={styles.scaleText}>1</Text>
        <Text style={styles.scaleText}>2</Text>
        <Text style={styles.scaleText}>3</Text>
        <Text style={styles.scaleText}>4</Text>
        <Text style={styles.scaleText}>5</Text>
        <Text style={styles.scaleText}>6</Text>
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
      console.error("Failed to fetch history", error);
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
      'Logged Successfully',
      'Your symptoms have been recorded. Thank you for contributing to your health profile.',
      [{ text: 'OK' }]
    );
    fetchHistory();
  };

  const formatDate = (dateString: string) => {
    const d = new Date(dateString);
    return d.toLocaleDateString(undefined, { 
      month: 'short', 
      day: 'numeric', 
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  const getMaxSeverity = (item: CrashReport) => {
    return Math.max(item.s_covid_fatigue, item.s_covid_pain, item.s_covid_breath, item.s_covid_confusion);
  };

  if (isLoadingHistory) {
    return (
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={COLORS.primary} />
        <Text style={styles.loadingText}>Syncing history...</Text>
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
      >
        {/* Header */}
        <Text style={styles.headerText}>
          How are you feeling today?
        </Text>
        <Text style={styles.subText}>
          Rate each symptom on a scale of 1 (none) to 6 (extremely severe).
          Your daily check-in helps the AI learn your personal patterns.
        </Text>

        {/* Symptom Sliders */}
        <SymptomSlider
          label="Fatigue"
          description="Overall tiredness and lack of energy"
          value={fatigue}
          onValueChange={setFatigue}
        />
        <SymptomSlider
          label="Pain"
          description="Chest pain or pressure"
          value={pain}
          onValueChange={setPain}
        />
        <SymptomSlider
          label="Breathing"
          description="Shortness of breath or difficulty"
          value={breath}
          onValueChange={setBreath}
        />
        <SymptomSlider
          label="Brain Fog"
          description="Confusion, difficulty concentrating"
          value={confusion}
          onValueChange={setConfusion}
        />

        {/* Notes */}
        <View style={styles.notesCard}>
          <Text style={styles.notesLabel}>Notes (optional)</Text>
          <TextInput
            style={styles.notesInput}
            value={notes}
            onChangeText={setNotes}
            placeholder="Any additional context about how you feel..."
            placeholderTextColor={COLORS.bodyText + '80'}
            multiline
            numberOfLines={3}
            textAlignVertical="top"
          />
        </View>

        {/* Submit */}
        <TouchableOpacity
          style={[styles.submitButton, isSubmitting && styles.submitDisabled]}
          onPress={handleSubmit}
          disabled={isSubmitting}
          activeOpacity={0.8}
        >
          <Text style={styles.submitText}>
            {isSubmitting ? 'Saving...' : 'Log Symptoms'}
          </Text>
        </TouchableOpacity>

        {/* History Section */}
        <View style={styles.historyContainer}>
          <Text style={styles.historyTitle}>Your History</Text>
          {history.length === 0 ? (
            <Text style={styles.emptyHistory}>No logs recorded yet.</Text>
          ) : (
            history.map((item) => {
              const maxSev = getMaxSeverity(item);
              const isCrash = maxSev >= 4;
              return (
                <View key={item.id} style={styles.historyRow}>
                  <View style={styles.historyDateCol}>
                    <Text style={styles.historyDate}>{formatDate(item.reported_at)}</Text>
                  </View>
                  <View style={styles.historyStatusCol}>
                    <View style={[styles.statusBadge, isCrash ? styles.statusCrash : styles.statusNormal]}>
                      <Text style={[styles.statusBadgeText, isCrash ? styles.statusCrashText : styles.statusNormalText]}>
                        {isCrash ? 'PEM Crash' : 'Normal'}
                      </Text>
                    </View>
                    <Text style={styles.historyScores}>
                      F:{item.s_covid_fatigue} P:{item.s_covid_pain} B:{item.s_covid_breath} C:{item.s_covid_confusion}
                    </Text>
                    {item.notes && <Text style={styles.historyNotes}>{item.notes}</Text>}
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
    marginBottom: 24,
    lineHeight: 20,
    letterSpacing: 0.2,
  },
  sliderCard: {
    backgroundColor: COLORS.white,
    borderRadius: 16,
    padding: 20,
    marginBottom: 12,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 2,
  },
  sliderHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 4,
  },
  sliderLabel: {
    fontSize: 16,
    fontWeight: '700',
    color: COLORS.darkText,
    letterSpacing: 0.2,
  },
  sliderDescription: {
    fontSize: 12,
    color: COLORS.bodyText,
    marginBottom: 12,
    lineHeight: 16,
  },
  severityBadge: {
    paddingHorizontal: 10,
    paddingVertical: 3,
    borderRadius: 8,
  },
  severityText: {
    fontSize: 12,
    fontWeight: '700',
  },
  slider: {
    width: '100%',
    height: 40,
  },
  scaleLabels: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingHorizontal: 10,
  },
  scaleText: {
    fontSize: 11,
    color: COLORS.bodyText,
    fontWeight: '500',
  },
  notesCard: {
    backgroundColor: COLORS.white,
    borderRadius: 16,
    padding: 20,
    marginTop: 4,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 2,
  },
  notesLabel: {
    fontSize: 14,
    fontWeight: '600',
    color: COLORS.darkText,
    marginBottom: 10,
    letterSpacing: 0.2,
  },
  notesInput: {
    backgroundColor: COLORS.lightGreenBg,
    borderRadius: 12,
    padding: 14,
    fontSize: 14,
    color: COLORS.darkText,
    minHeight: 80,
    borderWidth: 1,
    borderColor: COLORS.muted + '40',
    lineHeight: 20,
  },
  submitButton: {
    backgroundColor: COLORS.primary,
    paddingVertical: 16,
    borderRadius: 14,
    alignItems: 'center',
    marginTop: 24,
    shadowColor: COLORS.primary,
    shadowOffset: { width: 0, height: 4 },
    shadowOpacity: 0.25,
    shadowRadius: 8,
    elevation: 4,
  },
  submitDisabled: {
    opacity: 0.6,
  },
  submitText: {
    color: COLORS.white,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: 0.5,
  },
  historyContainer: {
    marginTop: 40,
    backgroundColor: COLORS.white,
    borderRadius: 16,
    padding: 20,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 2,
  },
  historyTitle: {
    fontSize: 18,
    fontWeight: '700',
    color: COLORS.darkText,
    marginBottom: 16,
  },
  emptyHistory: {
    color: COLORS.bodyText,
    fontStyle: 'italic',
  },
  historyRow: {
    flexDirection: 'row',
    paddingVertical: 12,
    borderBottomWidth: 1,
    borderBottomColor: COLORS.background,
  },
  historyDateCol: {
    width: 90,
    justifyContent: 'center',
  },
  historyDate: {
    fontSize: 14,
    fontWeight: '600',
    color: COLORS.bodyText,
  },
  historyStatusCol: {
    flex: 1,
    alignItems: 'flex-start',
  },
  statusBadge: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
    marginBottom: 4,
  },
  statusNormal: {
    backgroundColor: COLORS.lightGreenBg,
  },
  statusCrash: {
    backgroundColor: COLORS.alertRed + '20',
  },
  statusBadgeText: {
    fontSize: 12,
    fontWeight: '700',
  },
  statusNormalText: {
    color: COLORS.primary,
  },
  statusCrashText: {
    color: COLORS.alertRed,
  },
  historyScores: {
    fontSize: 12,
    color: COLORS.bodyText,
    fontFamily: Platform.OS === 'ios' ? 'Menlo' : 'monospace',
    marginTop: 2,
  },
  historyNotes: {
    fontSize: 13,
    color: COLORS.bodyText,
    marginTop: 4,
  },
});
