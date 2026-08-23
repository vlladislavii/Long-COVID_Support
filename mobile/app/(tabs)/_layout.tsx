import { Tabs } from 'expo-router';
import { Platform } from 'react-native';

const COLORS = {
  primary: '#2D8A4E',
  background: '#F5F5F5',
  white: '#FFFFFF',
  muted: '#A8D5BA',
  darkText: '#1A3C2A',
  bodyText: '#4A6B5A',
};

export default function TabLayout() {
  return (
    <Tabs
      screenOptions={{
        headerStyle: {
          backgroundColor: COLORS.white,
          elevation: 0,
          shadowOpacity: 0,
          borderBottomWidth: 1,
          borderBottomColor: COLORS.muted + '40',
        },
        headerTitleStyle: {
          fontWeight: '600',
          fontSize: 18,
          color: COLORS.darkText,
          letterSpacing: 0.3,
        },
        tabBarStyle: {
          backgroundColor: COLORS.white,
          borderTopWidth: 1,
          borderTopColor: COLORS.muted + '40',
          height: Platform.OS === 'ios' ? 88 : 64,
          paddingBottom: Platform.OS === 'ios' ? 28 : 8,
          paddingTop: 8,
          elevation: 0,
        },
        tabBarActiveTintColor: COLORS.primary,
        tabBarInactiveTintColor: COLORS.bodyText,
        tabBarLabelStyle: {
          fontSize: 11,
          fontWeight: '600',
          letterSpacing: 0.2,
        },
      }}
    >
      <Tabs.Screen
        name="index"
        options={{
          title: 'Dashboard',
          tabBarLabel: 'Dashboard',
          tabBarIcon: ({ color }) => (
            <TabIcon label="◉" color={color} />
          ),
          headerRight: () => <LogoutButton />,
        }}
      />
      <Tabs.Screen
        name="symptoms"
        options={{
          title: 'Symptom Log',
          tabBarLabel: 'Log',
          tabBarIcon: ({ color }) => (
            <TabIcon label="✎" color={color} />
          ),
        }}
      />
      <Tabs.Screen
        name="insights"
        options={{
          title: 'Insights',
          tabBarLabel: 'Insights',
          tabBarIcon: ({ color }) => (
            <TabIcon label="◈" color={color} />
          ),
        }}
      />
      <Tabs.Screen
        name="anomalies"
        options={{
          title: 'Anomaly History',
          tabBarLabel: 'Anomalies',
          tabBarIcon: ({ color }) => (
            <TabIcon label="⚠" color={color} />
          ),
        }}
      />
    </Tabs>
  );
}

// Simple text-based tab icon (avoids icon library dependency)
function TabIcon({ label, color }: { label: string; color: string }) {
  const { Text } = require('react-native');
  return <Text style={{ fontSize: 20, color }}>{label}</Text>;
}

function LogoutButton() {
  const { TouchableOpacity, Text } = require('react-native');
  const { useAuth } = require('../../hooks/useAuth');
  const { logout } = useAuth();
  return (
    <TouchableOpacity onPress={logout} style={{ marginRight: 16 }}>
      <Text style={{ color: COLORS.primary, fontWeight: '600' }}>Logout</Text>
    </TouchableOpacity>
  );
}
