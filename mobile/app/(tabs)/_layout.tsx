import React from 'react';
import { Tabs } from 'expo-router';
import { Platform, TouchableOpacity, Text } from 'react-native';
import { useAuth } from '../../hooks/useAuth';
import { colors } from '../../theme';

export default function TabLayout() {
  return (
    <Tabs
      screenOptions={{
        headerStyle: {
          backgroundColor: colors.chrome,
          borderBottomWidth: 1,
          borderBottomColor: colors.line,
        },
        headerShadowVisible: false,
        headerTitleAlign: 'left',
        headerTitleStyle: {
          fontWeight: '600',
          fontSize: 17,
          color: colors.text,
          letterSpacing: -0.2,
        },
        tabBarStyle: {
          backgroundColor: colors.chrome,
          borderTopWidth: 1,
          borderTopColor: colors.line,
          height: Platform.OS === 'ios' ? 84 : 62,
          paddingBottom: Platform.OS === 'ios' ? 28 : 10,
          paddingTop: 12,
          elevation: 0,
        },
        tabBarActiveTintColor: colors.low,
        tabBarInactiveTintColor: colors.textFaint,
        // Labels only — the tab bar carries no icons.
        tabBarIconStyle: { display: 'none' },
        tabBarLabelStyle: {
          fontSize: 14,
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
          headerRight: () => <LogoutButton />,
        }}
      />
      <Tabs.Screen
        name="symptoms"
        options={{
          title: 'Symptom log',
          tabBarLabel: 'Log',
        }}
      />
      <Tabs.Screen
        name="insights"
        options={{
          title: 'Insights',
          tabBarLabel: 'Insights',
        }}
      />
      <Tabs.Screen
        name="anomalies"
        options={{
          title: 'Alerts',
          tabBarLabel: 'Alerts',
        }}
      />
    </Tabs>
  );
}

function LogoutButton() {
  const { logout } = useAuth();
  return (
    <TouchableOpacity onPress={logout} style={{ marginRight: 20 }} activeOpacity={0.6}>
      <Text style={{ color: colors.textMuted, fontWeight: '600', fontSize: 14 }}>
        Log out
      </Text>
    </TouchableOpacity>
  );
}
