import React, { useEffect, useRef } from "react";
import {
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
  HistogramSeries,
  IChartApi,
  IPriceLine,
  ISeriesApi,
  ISeriesMarkersPluginApi,
  LineSeries,
  LineStyle,
  SeriesMarker,
  Time,
} from "lightweight-charts";
import { BarPoint, ReplayStep } from "../api";

interface Props {
  bars: BarPoint[];
  steps: ReplayStep[];
  startIndex: number;
  cursor: number;
}

export default function ReplayChart({ bars, steps, startIndex, cursor }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const sma20Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const sma50Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const sma200Ref = useRef<ISeriesApi<"Line"> | null>(null);
  const markerApiRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const stopLineRef = useRef<IPriceLine | null>(null);
  const prevCursorRef = useRef<number>(-1);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || bars.length === 0) return;

    const chart = createChart(el, {
      width: el.clientWidth,
      height: 460,
      layout: {
        background: { type: ColorType.Solid, color: "#fcfcfb" },
        textColor: "#1c1b18",
      },
      grid: {
        vertLines: { color: "#efefea" },
        horzLines: { color: "#efefea" },
      },
      rightPriceScale: { borderColor: "#e5e4df" },
      timeScale: { borderColor: "#e5e4df" },
    });

    const candles = chart.addSeries(
      CandlestickSeries,
      {
        upColor: "#0ca30c",
        downColor: "#d03b3b",
        borderUpColor: "#0ca30c",
        borderDownColor: "#d03b3b",
        wickUpColor: "#0ca30c",
        wickDownColor: "#d03b3b",
      },
      0
    );
    const sma20 = chart.addSeries(
      LineSeries,
      { color: "#2a78d6", lineWidth: 1, priceLineVisible: false, lastValueVisible: false },
      0
    );
    const sma50 = chart.addSeries(
      LineSeries,
      { color: "#eb6834", lineWidth: 1, priceLineVisible: false, lastValueVisible: false },
      0
    );
    const sma200 = chart.addSeries(
      LineSeries,
      { color: "#4a3aa7", lineWidth: 1, priceLineVisible: false, lastValueVisible: false },
      0
    );
    const vol = chart.addSeries(
      HistogramSeries,
      { priceFormat: { type: "volume" }, priceLineVisible: false },
      1
    );

    const markerApi = createSeriesMarkers<Time>(candles, []);

    requestAnimationFrame(() => {
      try {
        const panes = chart.panes();
        if (panes[0]) panes[0].setHeight(350);
        if (panes[1]) panes[1].setHeight(100);
      } catch {
        // ignore
      }
    });

    chartRef.current = chart;
    candleRef.current = candles;
    volRef.current = vol;
    sma20Ref.current = sma20;
    sma50Ref.current = sma50;
    sma200Ref.current = sma200;
    markerApiRef.current = markerApi;
    stopLineRef.current = null;
    prevCursorRef.current = -1;

    const handleResize = () => {
      if (el) chart.applyOptions({ width: el.clientWidth });
    };
    window.addEventListener("resize", handleResize);

    return () => {
      window.removeEventListener("resize", handleResize);
      chart.remove();
      chartRef.current = null;
    };
  }, [bars]);

  useEffect(() => {
    const candles = candleRef.current;
    const vol = volRef.current;
    const sma20 = sma20Ref.current;
    const sma50 = sma50Ref.current;
    const sma200 = sma200Ref.current;
    const markerApi = markerApiRef.current;
    if (!candles || !vol || !sma20 || !sma50 || !sma200 || !markerApi || bars.length === 0) return;

    const endBarIdx = Math.min(bars.length - 1, startIndex + cursor);
    const prev = prevCursorRef.current;

    if (prev >= 0 && cursor === prev + 1 && endBarIdx < bars.length) {
      const b = bars[endBarIdx];
      candles.update({
        time: b.time as Time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      });
      vol.update({
        time: b.time as Time,
        value: b.volume,
        color: b.close >= b.open ? "rgba(12,163,12,0.45)" : "rgba(208,59,59,0.45)",
      });
      if (b.sma_short != null) sma20.update({ time: b.time as Time, value: b.sma_short });
      if (b.sma_mid != null) sma50.update({ time: b.time as Time, value: b.sma_mid });
      if (b.sma_long != null) sma200.update({ time: b.time as Time, value: b.sma_long });
    } else {
      const slice = bars.slice(0, endBarIdx + 1);
      candles.setData(
        slice.map((b) => ({
          time: b.time as Time,
          open: b.open,
          high: b.high,
          low: b.low,
          close: b.close,
        }))
      );
      vol.setData(
        slice.map((b) => ({
          time: b.time as Time,
          value: b.volume,
          color: b.close >= b.open ? "rgba(12,163,12,0.45)" : "rgba(208,59,59,0.45)",
        }))
      );
      sma20.setData(
        slice.filter((b) => b.sma_short != null).map((b) => ({ time: b.time as Time, value: Number(b.sma_short) }))
      );
      sma50.setData(
        slice.filter((b) => b.sma_mid != null).map((b) => ({ time: b.time as Time, value: Number(b.sma_mid) }))
      );
      sma200.setData(
        slice.filter((b) => b.sma_long != null).map((b) => ({ time: b.time as Time, value: Number(b.sma_long) }))
      );
    }

    prevCursorRef.current = cursor;

    const markers: SeriesMarker<Time>[] = [];
    for (let i = 0; i <= cursor && i < steps.length; i++) {
      const st = steps[i];
      for (const act of st.actions) {
        const typ = String(act.type);
        if (typ === "SIGNAL") {
          markers.push({
            time: st.time as Time,
            position: "belowBar",
            color: "#1baf7a",
            shape: "circle",
            text: "signal",
          });
        } else if (typ === "BUY") {
          const lot = Number(act.lot || 1);
          markers.push({
            time: st.time as Time,
            position: "belowBar",
            color: "#0ca30c",
            shape: "arrowUp",
            text: lot > 1 ? `BUY #${lot}` : "BUY",
          });
        } else if (typ === "TRIM") {
          const proceeds = Number(act.proceeds || 0);
          markers.push({
            time: st.time as Time,
            position: "aboveBar",
            color: "#fab219",
            shape: "arrowDown",
            text: `TRIM ₹${Math.round(proceeds / 1000)}k`,
          });
        } else if (typ === "SELL") {
          const pnl = Number(act.pnl || 0);
          markers.push({
            time: st.time as Time,
            position: "aboveBar",
            color: "#d03b3b",
            shape: "arrowDown",
            text: `SELL ALL ${pnl >= 0 ? "+" : ""}${Math.round(pnl)}`,
          });
        }
      }
    }
    markerApi.setMarkers(markers);

    if (stopLineRef.current) {
      candles.removePriceLine(stopLineRef.current);
      stopLineRef.current = null;
    }
    const curStep = steps[cursor];
    if (curStep?.position && curStep.position.stop > 0) {
      stopLineRef.current = candles.createPriceLine({
        price: curStep.position.stop,
        color: "#d03b3b",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        title: `Stop ${curStep.position.stop.toFixed(2)}`,
      });
    }
  }, [bars, steps, startIndex, cursor]);

  return <div ref={containerRef} style={{ width: "100%" }} />;
}