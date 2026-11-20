// Colour tokens. Categorical slots are the validated dark-mode reference palette
// (dataviz skill, palette.md), assigned to vehicle classes in a FIXED order so a
// class keeps its colour on every chart and filter. Status colours are reserved.

export const T = {
  bg: "#111110",
  surface: "#1a1a19",
  surface2: "#232321",
  border: "#383835",
  grid: "#2c2c2a",
  text: "#f0efec",
  text2: "#c3c2b7",
  muted: "#8f8e86",
  accent: "#3987e5",
};

export const CLASS_ORDER = ["car", "motorcycle", "auto_rickshaw", "bus", "truck", "lcv", "bicycle", "person"];
const SLOTS = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"];

export const classColor = (cls: string) => {
  const i = CLASS_ORDER.indexOf(cls);
  return i >= 0 ? SLOTS[i] : T.muted;      // unknown classes are neutral, never a generated hue
};
export const sortClasses = (xs: string[]) =>
  [...xs].sort((a, b) => (CLASS_ORDER.indexOf(a) + 99 * +(CLASS_ORDER.indexOf(a) < 0)) -
                          (CLASS_ORDER.indexOf(b) + 99 * +(CLASS_ORDER.indexOf(b) < 0)));

// a series identity that is not a class (lines, zones): same fixed slot order
export const seriesColor = (i: number) => (i < SLOTS.length ? SLOTS[i] : T.muted);

export const STATUS = { good: "#0ca30c", warning: "#fab219", serious: "#ec835a", critical: "#d03b3b" };

// sequential blue ramp (light -> dark on a dark surface: low = recessive)
export const SEQ_BLUE = ["#104281", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef", "#b7d3f6"];

export const ZONE_COLORS: Record<string, string> = {
  arm: "#3987e5", carriageway: "#c98500", crossing: "#f0efec", stop_allowed: "#8f8e86", generic: "#199e70",
};
