import React, { useEffect, useRef, useState } from "react";
import {
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
  HistogramSeries,
  LineSeries,
  LineStyle,
  LogicalRange,
  SeriesMarker,
  Time,
} from "lightweight-charts";
import { BarPoint, SeriesResponse, SignalData } from "../api";

interface Props {
  bars: BarPoint[];
  signal: SignalData;
  config: SeriesResponse["config"];
}

type RangeKey = "3M" | "6M" | "1Y" | "2Y" | "ALL";

export default function PriceChart({ bars, signal, config }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const savedRangeRef = useRef<LogicalRange | null>(null);

  const [showSma20, setShowSma20] = useState(true);
  const [showSma50, setShowSma50] = useState(true);
  const [showSma200, setShowSma200] = useState(true);
  const [showBb, setShowBb] = useState(false);
  const [showPriorHigh, setShowPriorHigh] = useState(true);
  const [showChandelier, setShowChandelier] = useState(true);
  const [showPivots, setShowPivots] = useState(false);

  const [showVolume, setShowVolume] = useState(true);
  const [showRsi, setShowRsi] = useState(false);
  const [showMacd, setShowMacd] = useState(false);
  const [showObv, setShowObv] = useState(false);
  const [range, setRange] = useState<RangeKey>("1Y");
  const [readout, setReadout] = useState<string>("");

  const applyRangePreset = (key: RangeKey) => {
    setRange(key);
    savedRangeRef.current = null;
  };

  useEffect(() => {
    const el = containerRef.current;
    if (!el || bars.length === 0) return;

    const extraPanes = [showVolume, showRsi, showMacd, showObv].filter(Boolean).length;
    const totalHeight = 400 + extraPanes * 115;

    const chart = createChart(el, {
      width: el.clientWidth,
      height: totalHeight,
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
    candles.setData(
      bars.map((b) => ({
        time: b.time as Time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }))
    );

    const addLine = (
      selector: (b: BarPoint) => number | null | undefined,
      color: string,
      lineStyle: LineStyle = LineStyle.Solid,
      lineWidth: 1 | 2 = 1
    ) => {
      const s = chart.addSeries(
        LineSeries,
        { color, lineWidth, lineStyle, priceLineVisible: false, lastValueVisible: false },
        0
      );
      s.setData(
        bars
          .filter((b) => selector(b) != null)
          .map((b) => ({ time: b.time as Time, value: Number(selector(b)) }))
      );
    };

    if (showSma20) addLine((b) => b.sma_short, "#2a78d6", LineStyle.Solid, 2);
    if (showSma50) addLine((b) => b.sma_mid, "#eb6834", LineStyle.Solid, 2);
    if (showSma200) addLine((b) => b.sma_long, "#4a3aa7", LineStyle.Solid, 2);
    if (showBb) {
      addLine((b) => b.bb_upper, "#8a8984", LineStyle.Dotted, 1);
      addLine((b) => b.bb_lower, "#8a8984", LineStyle.Dotted, 1);
    }
    if (showPriorHigh) addLine((b) => b.prior_high, "#1baf7a", LineStyle.Dotted, 1);
    if (showChandelier) addLine((b) => b.chandelier, "#8a8984", LineStyle.Dashed, 1);

    // Trade plan price lines
    const tp = signal.trade_plan;
    if (tp) {
      candles.createPriceLine({
        price: tp.entry,
        color: "#2a78d6",
        lineWidth: 1,
        lineStyle: LineStyle.Solid,
        title: "Entry",
      });
      candles.createPriceLine({
        price: tp.stop,
        color: "#d03b3b",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        title: "Stop",
      });
      candles.createPriceLine({
        price: tp.target,
        color: "#0ca30c",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        title: "Target",
      });
    }

    // Position trailing stop lines & entry markers
    const markers: SeriesMarker<Time>[] = [];
    if (showPivots) {
      for (const b of bars) {
        if (b.pivot_high) {
          markers.push({
            time: b.time as Time,
            position: "aboveBar",
            color: "#d03b3b",
            shape: "circle",
            text: "PH",
          });
        }
        if (b.pivot_low) {
          markers.push({
            time: b.time as Time,
            position: "belowBar",
            color: "#0ca30c",
            shape: "circle",
            text: "PL",
          });
        }
      }
    }
    markers.sort((a, b) => String(a.time).localeCompare(String(b.time)));
    createSeriesMarkers<Time>(candles, markers);

    let paneIdx = 1;
    const paneHeights: Array<[number, number]> = [[0, 380]];

    if (showVolume) {
      const p = paneIdx++;
      paneHeights.push([p, 100]);
      const volSeries = chart.addSeries(
        HistogramSeries,
        { priceFormat: { type: "volume" }, priceLineVisible: false },
        p
      );
      volSeries.setData(
        bars.map((b) => ({
          time: b.time as Time,
          value: b.volume,
          color: b.close >= b.open ? "rgba(12,163,12,0.45)" : "rgba(208,59,59,0.45)",
        }))
      );
      const volSma = chart.addSeries(
        LineSeries,
        { color: "#4a3aa7", lineWidth: 1, priceLineVisible: false, lastValueVisible: false },
        p
      );
      volSma.setData(
        bars
          .filter((b) => b.vol_sma != null)
          .map((b) => ({ time: b.time as Time, value: Number(b.vol_sma) }))
      );
    }

    if (showRsi) {
      const p = paneIdx++;
      paneHeights.push([p, 105]);
      const rsiSeries = chart.addSeries(
        LineSeries,
        { color: "#4a3aa7", lineWidth: 2, priceLineVisible: false },
        p
      );
      rsiSeries.setData(
        bars
          .filter((b) => b.rsi != null)
          .map((b) => ({ time: b.time as Time, value: Number(b.rsi) }))
      );
      rsiSeries.createPriceLine({
        price: config.rsi_high,
        color: "#d03b3b",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        title: String(config.rsi_high),
      });
      rsiSeries.createPriceLine({
        price: config.rsi_low,
        color: "#0ca30c",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        title: String(config.rsi_low),
      });
    }

    if (showMacd) {
      const p = paneIdx++;
      paneHeights.push([p, 110]);
      const hist = chart.addSeries(HistogramSeries, { priceLineVisible: false }, p);
      hist.setData(
        bars
          .filter((b) => b.macd_hist != null)
          .map((b) => ({
            time: b.time as Time,
            value: Number(b.macd_hist),
            color: Number(b.macd_hist) >= 0 ? "rgba(12,163,12,0.6)" : "rgba(208,59,59,0.6)",
          }))
      );
      const mLine = chart.addSeries(LineSeries, { color: "#2a78d6", lineWidth: 1, priceLineVisible: false }, p);
      mLine.setData(
        bars.filter((b) => b.macd != null).map((b) => ({ time: b.time as Time, value: Number(b.macd) }))
      );
      const sLine = chart.addSeries(LineSeries, { color: "#eb6834", lineWidth: 1, priceLineVisible: false }, p);
      sLine.setData(
        bars
          .filter((b) => b.macd_signal != null)
          .map((b) => ({ time: b.time as Time, value: Number(b.macd_signal) }))
      );
    }

    if (showObv) {
      const p = paneIdx++;
      paneHeights.push([p, 95]);
      const obvS = chart.addSeries(LineSeries, { color: "#1baf7a", lineWidth: 1, priceLineVisible: false }, p);
      obvS.setData(
        bars.filter((b) => b.obv != null).map((b) => ({ time: b.time as Time, value: Number(b.obv) }))
      );
    }

    // Set pane heights after requestAnimationFrame per §20
    requestAnimationFrame(() => {
      try {
        const panes = chart.panes();
        for (const [idx, h] of paneHeights) {
          if (panes[idx]) {
            panes[idx].setHeight(h);
          }
        }
      } catch {
        // Ignore if chart disposed before frame
      }
    });

    // Preserve visible range or apply range preset
    if (savedRangeRef.current) {
      chart.timeScale().setVisibleLogicalRange(savedRangeRef.current);
    } else if (range !== "ALL") {
      const counts: Record<Exclude<RangeKey, "ALL">, number> = {
        "3M": 63,
        "6M": 126,
        "1Y": 252,
        "2Y": 504,
      };
      const n = counts[range];
      const from = Math.max(0, bars.length - n);
      chart.timeScale().setVisibleLogicalRange({ from, to: bars.length - 1 });
    } else {
      chart.timeScale().fitContent();
    }

    chart.timeScale().subscribeVisibleLogicalRangeChange((r) => {
      if (r) savedRangeRef.current = r;
    });

    const barByTime = new Map(bars.map((b) => [b.time, b]));
    chart.subscribeCrosshairMove((param) => {
      if (!param.time) return;
      const b = barByTime.get(String(param.time));
      if (!b) return;
      const parts = [
        `${b.time}`,
        `O:${b.open.toFixed(2)} H:${b.high.toFixed(2)} L:${b.low.toFixed(2)} C:${b.close.toFixed(2)}`,
        `V:${Math.round(b.volume).toLocaleString()}`,
      ];
      if (b.rsi != null) parts.push(`RSI:${b.rsi.toFixed(1)}`);
      if (b.chandelier != null) parts.push(`Ch:${b.chandelier.toFixed(2)}`);
      setReadout(parts.join("  |  "));
    });

    const handleResize = () => {
      if (el) chart.applyOptions({ width: el.clientWidth });
    };
    window.addEventListener("resize", handleResize);

    return () => {
      window.removeEventListener("resize", handleResize);
      chart.remove();
    };
  }, [
    bars,
    signal,
    config,
    showSma20,
    showSma50,
    showSma200,
    showBb,
    showPriorHigh,
    showChandelier,
    showPivots,
    showVolume,
    showRsi,
    showMacd,
    showObv,
    range,
  ]);

  return (
    <div className="card">
      <div className="toolbar">
        <strong>Chart</strong>
        <span className="muted">Overlays:</span>
        <button type="button" className={`chip ${showSma20 ? "active" : ""}`} onClick={() => setShowSma20((v) => !v)}>
          SMA{config.short_ma}
        </button>
        <button type="button" className={`chip ${showSma50 ? "active" : ""}`} onClick={() => setShowSma50((v) => !v)}>
          SMA{config.mid_ma}
        </button>
        <button type="button" className={`chip ${showSma200 ? "active" : ""}`} onClick={() => setShowSma200((v) => !v)}>
          SMA{config.long_ma}
        </button>
        <button type="button" className={`chip ${showBb ? "active" : ""}`} onClick={() => setShowBb((v) => !v)}>
          Bollinger
        </button>
        <button type="button" className={`chip ${showPriorHigh ? "active" : ""}`} onClick={() => setShowPriorHigh((v) => !v)}>
          20-bar High
        </button>
        <button type="button" className={`chip ${showChandelier ? "active" : ""}`} onClick={() => setShowChandelier((v) => !v)}>
          Chandelier
        </button>
        <button type="button" className={`chip ${showPivots ? "active" : ""}`} onClick={() => setShowPivots((v) => !v)}>
          Pivots
        </button>
      </div>
      <div className="toolbar">
        <span className="muted">Panes:</span>
        <button type="button" className={`chip ${showVolume ? "active" : ""}`} onClick={() => setShowVolume((v) => !v)}>
          Volume
        </button>
        <button type="button" className={`chip ${showRsi ? "active" : ""}`} onClick={() => setShowRsi((v) => !v)}>
          RSI
        </button>
        <button type="button" className={`chip ${showMacd ? "active" : ""}`} onClick={() => setShowMacd((v) => !v)}>
          MACD
        </button>
        <button type="button" className={`chip ${showObv ? "active" : ""}`} onClick={() => setShowObv((v) => !v)}>
          OBV
        </button>
        <span className="muted" style={{ marginLeft: 12 }}>Range:</span>
        {(["3M", "6M", "1Y", "2Y", "ALL"] as RangeKey[]).map((r) => (
          <button
            key={r}
            type="button"
            className={`chip ${range === r ? "active" : ""}`}
            onClick={() => applyRangePreset(r)}
          >
            {r}
          </button>
        ))}
      </div>
      <div className="readout">{readout || "Hover over chart bars for OHLCV & indicator readout"}</div>
      <div ref={containerRef} style={{ width: "100%" }} />
    </div>
  );
}
