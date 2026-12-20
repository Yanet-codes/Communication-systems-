import { createRoot } from 'react-dom/client';
import App from './App.tsx';
import './index.css';
import { applyThemeToDocument, readSavedTheme, ThemeProvider } from './theme/ThemeContext';

applyThemeToDocument(readSavedTheme());

createRoot(document.getElementById('root')!).render(
  <ThemeProvider>
    <App />
  </ThemeProvider>
);
