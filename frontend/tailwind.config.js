/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        darkbg: "#0B1220",
        cardbg: "#111827",
        accent: "#2563EB",
        bordercolor: "#1F2937",
      },
    },
  },
  plugins: [],
}
