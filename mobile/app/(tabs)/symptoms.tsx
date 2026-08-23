import React, { useState, useEffect, useCallback } from 'react';
import {
  View,
  Text,
  ScrollView,
  TextInput,
  TouchableOpacity,
  Switch,
  StyleSheet,
  Alert,
  KeyboardAvoidingView,
  Platform,
  RefreshControl,
} from 'react-native';
import { useSymptoms } from '../../hooks/useSymptoms';
import { useAuth } from '../../hooks/useAuth';
import { getCrashReports, CrashReport } from '../../services/api';

const COLORS = {
  primary: '#2D8A4E',
  lightGreenBg: '#F0F9F4',
  muted: '#A8D5BA',
  darkText: '#1A3C2A',
  bodyText: '#4A6B5A',
  white: '#FFFFFF',
  background: '#F5F5F5',
  alertRed: '#C25050',
};

export default function SymptomsScreen() {
  const { patientId } = useAuth();
  const [pemEvent, setPemEvent] = useState(false);
  const [notes, setNotes] = useState('');
  const [history, setHistory] = useState<CrashReport[]>([]);
  const [refreshing, setRefreshing] = useState(false);

  const { submitSymptoms, isSubmitting } = useSymptoms();

  const fetchHistory = useCallback(async () => {
    if (!patientId) return;
    try {
      const response = await getCrashReports(patientId);
      setHistory(response.data);
      // Auto-populate today's status if it exists
      if (response.data.length > 0) {
        const latest = response.data[0];
        const latestDate = new Date(latest.reported_at).toDateString();
        const today = new Date().toDateString();
        if (latestDate === today) {
          setPemEvent(latest.pem_event);
          setNotes(latest.notes || '');
        }
      }
    } catch (error) {
      console.error("Failed to fetch history", error);
    }
  }, [patientId]);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  const onRefresh = async () => {
    setRefreshing(true);
    await fetchHistory();
    setRefreshing(false);
  };

  const handleSubmit = async () => {
    if (!patientId) return;
    await submitSymptoms({
      patient_id: patientId,
      pem_event: pemEvent,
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
    return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
  };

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
          Your daily check-in helps the AI learn your personal patterns. 
          Updating your status will overwrite any previous entry for today.
        </Text>

        {/* PEM Toggle */}
        <View style={styles.pemCard}>
          <View style={styles.pemContent}>
            <Text style={styles.pemLabel}>
              I am currently experiencing a PEM crash
            </Text>
            <Text style={styles.pemSubtext}>
              Post-Exertional Malaise — a significant worsening of symptoms
            </Text>
          </View>
          <Switch
            value={pemEvent}
            onValueChange={setPemEvent}
            trackColor={{ false: COLORS.muted + '60', true: COLORS.alertRed + '40' }}
            thumbColor={pemEvent ? COLORS.alertRed : COLORS.muted}
            ios_backgroundColor={COLORS.muted + '40'}
          />
        </View>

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
            history.map((item) => (
              <View key={item.id} style={styles.historyRow}>
                <View style={styles.historyDateCol}>
                  <Text style={styles.historyDate}>{formatDate(item.reported_at)}</Text>
                </View>
                <View style={styles.historyStatusCol}>
                  <View style={[styles.statusBadge, item.pem_event ? styles.statusCrash : styles.statusNormal]}>
                    <Text style={[styles.statusBadgeText, item.pem_event ? styles.statusCrashText : styles.statusNormalText]}>
                      {item.pem_event ? 'PEM Crash' : 'Normal'}
                    </Text>
                  </View>
                  {item.notes && <Text style={styles.historyNotes}>{item.notes}</Text>}
                </View>
              </View>
            ))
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
  pemCard: {
    backgroundColor: COLORS.white,
    borderRadius: 16,
    padding: 20,
    marginTop: 16,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 2,
    borderWidth: 1,
    borderColor: COLORS.muted + '30',
  },
  pemContent: {
    flex: 1,
    marginRight: 16,
  },
  pemLabel: {
    fontSize: 15,
    fontWeight: '600',
    color: COLORS.darkText,
    letterSpacing: 0.2,
  },
  pemSubtext: {
    fontSize: 12,
    color: COLORS.bodyText,
    marginTop: 4,
    lineHeight: 16,
  },
  notesCard: {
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
  statusNormalText: {
    color: COLORS.primary,
    fontSize: 12,
    fontWeight: '700',
  },
  statusCrashText: {
    color: COLORS.alertRed,
    fontSize: 12,
    fontWeight: '700',
  },
  historyNotes: {
    fontSize: 13,
    color: COLORS.bodyText,
    marginTop: 4,
  },
});
