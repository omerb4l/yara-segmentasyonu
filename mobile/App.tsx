import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { BackHandler } from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
import { Analyze } from './src/Analyze';
import { loadServer } from './src/api';
import { Home } from './src/Home';
import { ui } from './src/ui';


export default function App() {
  const [ready, setReady] = useState(false);
  const [photo, setPhoto] = useState<string | null>(null);
  const home = () => setPhoto(null);

  useEffect(() => {
    loadServer().finally(() => setReady(true));
  }, []);

  useEffect(() => {
    if (!photo) return;
    const sub = BackHandler.addEventListener('hardwareBackPress', () => {
      home();
      return true;
    });
    return () => sub.remove();
  }, [photo]);

  return (
    <SafeAreaProvider>
      <SafeAreaView style={ui.screen}>
        <StatusBar style="dark" />
        {ready && !photo && <Home onPick={setPhoto} />}
        {photo && <Analyze key={photo} uri={photo} onBack={home} />}
      </SafeAreaView>
    </SafeAreaProvider>
  );
}
