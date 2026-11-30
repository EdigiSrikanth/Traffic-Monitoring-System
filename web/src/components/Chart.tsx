import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import type { EChartsOption } from "echarts";
import { BarChart, LineChart, SankeyChart } from "echarts/charts";
import { GridComponent, LegendComponent, MarkLineComponent, TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import { T } from "../colors";

echarts.use([BarChart, LineChart, SankeyChart, GridComponent, LegendComponent, TooltipComponent, MarkLineComponent, CanvasRenderer]);

// ECharts wrapper with the dashboard's dark tokens: recessive grid/axes, text in
// text tokens (never series colours), axis-crosshair tooltips by default.
export function Chart({ option, height = 300 }: { option: EChartsOption; height?: number }) {
  const el = useRef<HTMLDivElement>(null);
  const inst = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!el.current) return;
    inst.current = echarts.init(el.current, undefined, { renderer: "canvas" });
    const ro = new ResizeObserver(() => inst.current?.resize());
    ro.observe(el.current);
    return () => {
      ro.disconnect();
      inst.current?.dispose();
    };
  }, []);

  useEffect(() => {
    inst.current?.setOption(merge(option), true);
  }, [option]);

  return <div ref={el} style={{ width: "100%", height }} />;
}

const axisCommon = {
  axisLine: { lineStyle: { color: T.border } },
  axisTick: { show: false },
  axisLabel: { color: T.muted, fontSize: 11 },
  splitLine: { lineStyle: { color: T.grid } },
  nameTextStyle: { color: T.muted, fontSize: 11 },
};

const base: EChartsOption = {
  backgroundColor: "transparent",
  textStyle: { color: T.text2, fontFamily: "Inter, system-ui, sans-serif" },
  grid: { left: 52, right: 18, top: 52, bottom: 34, containLabel: false },
  legend: { top: 0, left: "center", textStyle: { color: T.text2, fontSize: 12 }, itemWidth: 12, itemHeight: 10, icon: "roundRect" },
  tooltip: {
    trigger: "axis",
    backgroundColor: T.surface2,
    borderColor: T.border,
    textStyle: { color: T.text, fontSize: 12 },
    axisPointer: { type: "line", lineStyle: { color: T.muted } },
  },
};

// shallow-merge each top-level block so a chart's own legend/tooltip/grid keeps the shared styling
function merge(option: EChartsOption): EChartsOption {
  const o: any = { ...base, ...option };
  for (const k of ["legend", "tooltip", "grid", "textStyle"] as const) {
    const b = (base as any)[k], v = (option as any)[k];
    if (b && v && typeof v === "object" && !Array.isArray(v)) o[k] = { ...b, ...v };
  }
  // many legend entries: scroll on one row instead of wrapping over the plot
  const n = Array.isArray(o.legend?.data) ? o.legend.data.length : 0;
  if (n > 4) o.legend = { ...o.legend, type: "scroll", pageTextStyle: { color: T.muted }, pageIconColor: T.text2 };
  return o;
}

export const xAxisCat = (data: string[], name?: string) => ({ type: "category" as const, data, name, ...axisCommon, splitLine: { show: false } });
export const yAxisVal = (name?: string) => ({ type: "value" as const, name, ...axisCommon, nameGap: 12 });
export const xAxisVal = (name?: string) => ({ type: "value" as const, name, ...axisCommon, nameLocation: "middle" as const, nameGap: 26 });
export const yAxisCat = (data: string[]) => ({ type: "category" as const, data, ...axisCommon, splitLine: { show: false } });
