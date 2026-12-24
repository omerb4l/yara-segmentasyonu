import type { ReactNode } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

export const color = {
  page: '#FFFFFF',
  soft: '#F1F4F3',
  line: '#D9DFDD',
  ink: '#14211D',
  muted: '#5A6963',
  accent: '#0B5D4B',
  // server/app.py içindeki TISSUE_COLORS ile aynı
  granulation: '#D92B4B',
  slough: '#F2B705',
  necrosis: '#3B5BDB',
};

export function Button({ title, onPress, quiet, disabled }: {
  title: string; onPress: () => void; quiet?: boolean; disabled?: boolean;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      disabled={disabled}
      onPress={onPress}
      style={({ pressed }) => [ui.button, quiet && ui.quiet, (pressed || disabled) && ui.dim]}>
      <Text style={[ui.buttonText, quiet && { color: color.accent }]}>{title}</Text>
    </Pressable>
  );
}

export function Header({ title, onBack }: { title: string; onBack: () => void }) {
  return (
    <View style={ui.header}>
      <Pressable accessibilityRole="button" onPress={onBack} hitSlop={12} style={ui.back}>
        <Text style={ui.link}>Geri</Text>
      </Pressable>
      <Text accessibilityRole="header" style={ui.headerTitle}>{title}</Text>
      <View style={ui.back} />
    </View>
  );
}

export function Row({ label, value, swatch }: { label: string; value: ReactNode; swatch?: string }) {
  return (
    <View style={ui.row}>
      {swatch && <View style={[ui.swatch, { backgroundColor: swatch }]} />}
      <Text style={[ui.muted, { flex: 1 }]}>{label}</Text>
      <Text style={ui.value}>{value}</Text>
    </View>
  );
}

export function ErrorNote({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <View style={ui.error}>
      <Text style={ui.body}>{message}</Text>
      {onRetry && <Button quiet title="Yeniden dene" onPress={onRetry} />}
    </View>
  );
}

export const number = (n: number, digits = 0) =>
  n.toLocaleString('tr-TR', { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const ui = StyleSheet.create({
  screen: { flex: 1, backgroundColor: color.page },
  content: { padding: 20, gap: 16, paddingBottom: 40 },
  title: { fontSize: 30, fontWeight: '700', color: color.ink },
  section: { fontSize: 18, fontWeight: '600', color: color.ink, marginTop: 8 },
  body: { fontSize: 16, lineHeight: 23, color: color.ink },
  muted: { fontSize: 15, lineHeight: 21, color: color.muted },
  link: { fontSize: 16, color: color.accent, fontWeight: '600' },
  button: { minHeight: 50, borderRadius: 10, backgroundColor: color.accent, alignItems: 'center', justifyContent: 'center', paddingHorizontal: 18 },
  quiet: { backgroundColor: color.soft },
  dim: { opacity: 0.55 },
  buttonText: { fontSize: 16, fontWeight: '600', color: '#FFFFFF' },
  header: { minHeight: 48, flexDirection: 'row', alignItems: 'center', paddingHorizontal: 20, borderBottomWidth: StyleSheet.hairlineWidth, borderColor: color.line },
  headerTitle: { flex: 1, textAlign: 'center', fontSize: 17, fontWeight: '600', color: color.ink },
  back: { width: 56 },
  swatch: { width: 14, height: 14, borderRadius: 4 },
  row: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 12, paddingVertical: 10, borderBottomWidth: StyleSheet.hairlineWidth, borderColor: color.line },
  value: { fontSize: 16, fontWeight: '600', color: color.ink, fontVariant: ['tabular-nums'] },
  error: { backgroundColor: '#FCEEF0', borderRadius: 10, padding: 14, gap: 12 },
});
