// The one colour scale of the Heatmap, the trails and the legend: exactly three colours.
// green = free / light, yellow = medium, red = congested / heavy (red always means bad).
//   Speed (km/h):          red < s0 <= yellow < s1 <= green
//   Density (time share):  green < d0 <= yellow < d1 <= red
// Band edges come from heat.json (written by services/heatmap.py). Mirror: core/heatscale.py.
export type ColorBy = "speed" | "density";
export interface HeatScale { colors?: Record<string, string>; speed_kmh: [number, number]; density: [number, number] }
export const DEFAULT_SCALE: HeatScale = { speed_kmh: [10, 30], density: [0.15, 0.4] };

export const HEAT_RGB: [number, number, number][] = [[12, 163, 12], [250, 178, 25], [208, 59, 59]];
export const HEAT_HEX = ["#0ca30c", "#fab219", "#d03b3b"];

/** 0 green / 1 yellow / 2 red; -1 when there is no value. */
export function bandColor(mode: ColorBy, v: number, sc: HeatScale): number {
  if (!Number.isFinite(v)) return -1;
  if (mode === "speed") {
    const [s0, s1] = sc.speed_kmh;
    return v < s0 ? 2 : v < s1 ? 1 : 0;
  }
  const [d0, d1] = sc.density;
  return v < d0 ? 0 : v < d1 ? 1 : 2;
}

/** Legend rows, green first, with the real band edges. */
export function legendItems(mode: ColorBy, sc: HeatScale): { title: string; items: string[] } {
  if (mode === "speed") {
    const [s0, s1] = sc.speed_kmh;
    return { title: "Average speed", items: [`${s1}+ km/h  free`, `${s0}–${s1} km/h  slow`, `< ${s0} km/h  congested`] };
  }
  const [d0, d1] = sc.density.map((x) => Math.round(x * 1000) / 10);
  return { title: "Road occupancy", items: [`< ${d0} %  light`, `${d0}–${d1} %  moderate`, `${d1} %+  heavy`] };
}
