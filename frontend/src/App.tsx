import { Navigate, Route, Routes } from 'react-router-dom';
import { AppProvider } from './context/AppContext';
import Layout from './components/Layout';
import Dashboard from './pages/Dashboard';
import NewPrediction from './pages/NewPrediction';
import History from './pages/History';
import PredictionDetails from './pages/PredictionDetails';
import ModelPerformance from './pages/ModelPerformance';
import DatasetExplorer from './pages/DatasetExplorer';
import About from './pages/About';
import Settings from './pages/Settings';

export default function App() {
  return (
    <AppProvider>
      <Layout>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/predict" element={<NewPrediction />} />
          <Route path="/history" element={<History />} />
          <Route path="/history/:id" element={<PredictionDetails />} />
          <Route path="/performance" element={<ModelPerformance />} />
          <Route path="/dataset" element={<DatasetExplorer />} />
          <Route path="/about" element={<About />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Layout>
    </AppProvider>
  );
}
