/**
 * DataInsight AI — Centralized Design System Tokens
 * Standard 8-point spacing foundation, enterprise surface hierarchy,
 * WCAG-compliant status tokens, typography scales, and motion curves.
 */

export const tokens = {
  colors: {
    // Surface & Background Hierarchy
    background: {
      primary: "#0B1220",     // Main app background
      secondary: "#0F172A",   // Panels and sidebars
      card: "#111827",        // Card surfaces
      elevated: "#1E293B",    // Modals, dropdowns, popovers
      subtle: "#182234",      // Table alternate rows, code blocks
      hover: "#1F2E47",       // Interactive hover state
    },

    // Text Hierarchy
    text: {
      primary: "#F8FAFC",     // High contrast headings & active labels
      secondary: "#CBD5E1",   // Body text, standard content
      muted: "#94A3B8",       // Labels, captions, table headers
      subtle: "#64748B",      // Disabled, timestamps, footer notes
      inverse: "#0F172A",     // Text on bright accents
    },

    // Borders & Dividers
    border: {
      subtle: "#1E293B",      // Faint dividers
      default: "#334155",     // Standard card & input borders
      strong: "#475569",      // Active or highlighted borders
      focus: "#3B82F6",       // Focus ring color
    },

    // Enterprise Accent (Restrained, high-legibility blue)
    accent: {
      primary: "#2563EB",
      primaryHover: "#1D4ED8",
      primaryActive: "#1E40AF",
      light: "rgba(37, 99, 235, 0.12)",
      border: "rgba(37, 99, 235, 0.35)",
    },

    // Status / Feedback Tokens (Text + Icon paired)
    status: {
      success: {
        text: "#10B981",
        background: "rgba(16, 185, 129, 0.12)",
        border: "rgba(16, 185, 129, 0.28)",
      },
      warning: {
        text: "#F59E0B",
        background: "rgba(245, 158, 11, 0.12)",
        border: "rgba(245, 158, 11, 0.28)",
      },
      error: {
        text: "#F43F5E",
        background: "rgba(244, 63, 94, 0.12)",
        border: "rgba(244, 63, 94, 0.28)",
      },
      info: {
        text: "#0EA5E9",
        background: "rgba(14, 165, 233, 0.12)",
        border: "rgba(14, 165, 233, 0.28)",
      },
      neutral: {
        text: "#94A3B8",
        background: "rgba(148, 163, 184, 0.10)",
        border: "rgba(148, 163, 184, 0.20)",
      },
    },
  },

  // 8-Point Spacing Scale
  spacing: {
    xs: "4px",
    sm: "8px",
    md: "16px",
    lg: "24px",
    xl: "32px",
    xxl: "48px",
  },

  // Border Radii
  radii: {
    sm: "4px",
    md: "6px",
    lg: "8px",
    xl: "12px",
    full: "9999px",
  },

  // Shadows (Minimal, restrained enterprise elevation)
  shadows: {
    sm: "0 1px 2px 0 rgba(0, 0, 0, 0.35)",
    md: "0 4px 6px -1px rgba(0, 0, 0, 0.45), 0 2px 4px -2px rgba(0, 0, 0, 0.35)",
    lg: "0 10px 15px -3px rgba(0, 0, 0, 0.55), 0 4px 6px -4px rgba(0, 0, 0, 0.45)",
  },

  // Transitions
  transitions: {
    fast: "150ms cubic-bezier(0.4, 0, 0.2, 1)",
    standard: "200ms cubic-bezier(0.4, 0, 0.2, 1)",
    smooth: "300ms cubic-bezier(0.4, 0, 0.2, 1)",
  },
};

export default tokens;
