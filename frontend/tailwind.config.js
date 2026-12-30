/** @type {import('tailwindcss').Config} */
// Design tokens. A restrained public-service palette: one brand colour, neutral greys, and
// status colours used only for status. Contrast of text colours on white is at least 4.5:1 (WCAG AA).
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: '#1b1f24',          // body text (16:1 on white)
        muted: '#57606a',        // secondary text (6.4:1)
        line: '#d0d7de',         // dividers, panel borders
        'line-strong': '#8c959f',// form-field borders
        canvas: '#f6f8fa',       // page background
        brand: { DEFAULT: '#0b5394', dark: '#083c6c', light: '#e7f0fa', deep: '#0d2238' },
        ok: { DEFAULT: '#1a7f37', bg: '#e6f4ea' },
        warn: { DEFAULT: '#7d4e00', bg: '#fff8c5', line: '#d4a72c' },
        err: { DEFAULT: '#c0272d', bg: '#ffebe9' },
        focus: '#ffbf47',
      },
      fontFamily: {
        sans: ['system-ui', '-apple-system', '"Segoe UI"', 'Roboto', '"Helvetica Neue"', 'Arial', 'sans-serif'],
        mono: ['ui-monospace', 'SFMono-Regular', 'Menlo', 'Consolas', 'monospace'],
      },
      maxWidth: { page: '80rem' },
    },
  },
  plugins: [],
};
