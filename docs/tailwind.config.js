/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./**/*.{html,js,ts,jsx,tsx,py,md}"],
  theme: {
    extend: {
      colors: {
        brand: {
          primary: "#5B8CFF",
          secondary: "#14B8A6",
          accent: "#8B5CF6"
        },
        success: "#22C55E",
        warning: "#F59E0B",
        danger: "#EF4444",
        info: "#38BDF8",
        bg: "#0F172A",
        surface: "#111827",
        card: "#1E293B",
        sidebar: "#0B1220",
        navbar: "#111827",
        text: {
          primary: "#E5E7EB",
          secondary: "#CBD5E1",
          muted: "#94A3B8"
        },
        border: "rgba(51,65,85,0.16)",
        divider: "rgba(148,163,184,0.10)"
      },
      fontFamily: {
        sans: ["Inter", "sans-serif"],
        heading: ["Inter Tight", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"]
      },
      borderRadius: {
        input: "14px",
        card: "16px",
        button: "14px",
        dialog: "20px"
      },
      boxShadow: {
        sm: "0 8px 24px rgba(2,6,23,0.16)",
        md: "0 18px 48px rgba(2,6,23,0.24)",
        lg: "0 28px 80px rgba(2,6,23,0.28)",
        xl: "0 40px 120px rgba(2,6,23,0.34)",
        glass: "0 20px 50px rgba(15,23,42,0.18)"
      },
      spacing: {
        1: "4px",
        2: "8px",
        3: "12px",
        4: "16px",
        5: "20px",
        6: "24px",
        8: "32px",
        10: "40px",
        12: "48px",
        16: "64px",
        20: "80px",
        24: "96px"
      },
      transitionDuration: {
        fast: "160ms",
        DEFAULT: "180ms",
        emphasized: "220ms"
      },
      transitionTimingFunction: {
        productive: "cubic-bezier(0.2, 0.8, 0.2, 1)"
      }
    }
  },
  plugins: []
};
