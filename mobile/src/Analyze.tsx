import { useCallback, useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Image, ScrollView, StyleSheet, Text, View } from 'react-native';
import { analyze, type Analysis, type TissueId } from './api';
import { color, ErrorNote, Header, number, Row, ui } from './ui';

const TISSUES: Record<TissueId, { name: string; about: string }> = {
  granulation: { name: 'Granülasyon', about: 'Kırmızı, nemli iyileşme dokusu.' },
  slough: { name: 'Slough', about: 'Sarı veya krem renkli ölü doku tabakası. İyileşmeyi yavaşlatabilir.' },
  necrosis: { name: 'Nekroz', about: 'Siyah veya koyu kahverengi ölü doku.' },
};

function Tissues({ tissues }: { tissues: Analysis['tissues'] }) {
  const main = TISSUES[tissues[0].id];
  const others = tissues.slice(1).filter((t) => t.percent >= 10).map((t) => TISSUES[t.id].name.toLocaleLowerCase('tr-TR'));
  return (
    <View style={{ gap: 12 }}>
      <View>
        <Text style={ui.muted}>Baskın doku</Text>
        <Text accessibilityRole="header" style={ui.title}>{main.name}</Text>
        <Text style={ui.body}>
          {main.about}{others.length > 0 && ` Yarada belirgin oranda ${others.join(' ve ')} da görülüyor.`}
        </Text>
      </View>
      <View style={s.bar}>
        {tissues.map((t) => <View key={t.id} style={{ flex: t.percent, backgroundColor: color[t.id] }} />)}
      </View>
      <View>
        {tissues.map((t) => (
          <Row key={t.id} swatch={color[t.id]} label={TISSUES[t.id].name} value={`%${number(t.percent, 1)}`} />
        ))}
      </View>
    </View>
  );
}

export function Analyze({ uri, onBack }: { uri: string; onBack: () => void }) {
  const [result, setResult] = useState<Analysis | null>(null);
  const [error, setError] = useState('');
  const open = useRef(true);

  const run = useCallback(async () => {
    setError('');
    try {
      const r = await analyze(uri);
      if (open.current) setResult(r);
    } catch (e) {
      if (open.current) setError((e as Error).message);
    }
  }, [uri]);

  useEffect(() => {
    open.current = true;
    run();
    return () => { open.current = false; };
  }, [run]);

  return (
    <View style={ui.screen}>
      <Header title="Analiz" onBack={onBack} />
      <ScrollView contentContainerStyle={ui.content}>
        <View>
          <Image source={{ uri: result?.overlay ?? uri }} resizeMode="contain"
            accessibilityLabel={result ? 'Analiz sonucu' : 'Seçilen fotoğraf'}
            style={[s.photo, { aspectRatio: result ? result.width / result.height : 4 / 3 }]} />
          {!result && !error && <View style={s.busy}><ActivityIndicator color="#FFFFFF" size="large" /></View>}
        </View>
        {!!error && <ErrorNote message={error} onRetry={run} />}
        {result && !result.found && (
          <Text style={ui.body}>Bu fotoğrafta yara bulunamadı. Yarayı ortalayıp daha yakından, net bir fotoğraf dene.</Text>
        )}
        {result?.found && <Tissues tissues={result.tissues} />}
        {result?.found && (
          <View>
            <Row label="Yara alanı" value={`${number(result.area_px)} piksel`} />
            <Row label="Fotoğrafa oranı" value={`%${number(result.area_percent, 2)}`} />
          </View>
        )}
        <Text style={ui.muted}>Sonuç modelin tahminidir, teşhis amaçlı değildir. Kesin değerlendirmeyi sağlık uzmanı yapar.</Text>
      </ScrollView>
    </View>
  );
}

const s = StyleSheet.create({
  bar: { height: 14, borderRadius: 7, overflow: 'hidden', flexDirection: 'row', gap: 2 },
  photo: { width: '100%', borderRadius: 10, backgroundColor: color.soft },
  busy: { ...StyleSheet.absoluteFill, borderRadius: 10, alignItems: 'center', justifyContent: 'center', backgroundColor: 'rgba(20,33,29,0.45)' },
});
