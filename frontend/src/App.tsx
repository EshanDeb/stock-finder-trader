import React, { lazy, Suspense, useEffect, useState } from "react";
import { api, SeriesResponse, StrategyInfo } from "./api";
import SignalCard from "./components/SignalCard";
import TradePlan from "./components/TradePlan";
import PriceChart from "./components/PriceChart";
import Checklist from "./components/Checklist";

// Tabs other than Analyze are only mounted once visited, so load their code on demand.
const Replay = lazy(() => import("./components/Replay"));
const StrategyBuilder = lazy(() => import("./components/StrategyBuilder"));
const Backtest = lazy(() => import("./components/Backtest"));
const Finder = lazy(() => import("./components/Finder"));
const PaperBot = lazy(() => import("./components/PaperBot"));

type Tab = "paper" | "finder" | "analyze" | "replay" | "backtest" | "builder";

export default function App() {
  const [symbol, setSymbol] = useState<string>(
    () => localStorage.getItem("sa_symbol") || "RELIANCE"
  );
  const [years, setYears] = useState<number>(2);
  const [longMa, setLongMa] = useState<number>(200);
  const [strategies, setStrategies] = useState<StrategyInfo[]>([]);
  const [strategy, setStrategy] = useState<string>(
    () => localStorage.getItem("sa_strategy") || "momentum_12m"
  );
  const [tab, setTab] = useState<Tab>("analyze");
  const [visited, setVisited] = useState<Record<Tab, boolean>>({
    paper: false,
    finder: false,
    analyze: true,
    replay: false,
    backtest: false,
    builder: false,
  });

  const switchTab = (next: Tab) => {
    setTab(next);
    setVisited((prev) => (prev[next] ? prev : { ...prev, [next]: true }));
  };

  const [seriesData, setSeriesData] = useState<SeriesResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .strategies()
      .then((res) => setStrategies(res.strategies))
      .catch(() => {});
  }, []);

  const runAnalyze = async (symOverride?: string) => {
    const cleanSym = (symOverride ?? symbol).trim().toUpperCase();
    if (!cleanSym) return;
    setSymbol(cleanSym);
    localStorage.setItem("sa_symbol", cleanSym);
    localStorage.setItem("sa_strategy", strategy);
    setLoading(true);
    setError(null);
    try {
      const data = await api.series(cleanSym, years, longMa, strategy);
      setSeriesData(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runAnalyze();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const useStrategyInTab = (key: string, targetTab: "analyze" | "replay") => {
    setStrategy(key);
    localStorage.setItem("sa_strategy", key);
    switchTab(targetTab);
    if (targetTab === "analyze") {
      setTimeout(() => {
        api
          .series(symbol.trim().toUpperCase(), years, longMa, key)
          .then((data) => setSeriesData(data))
          .catch(() => {});
      }, 0);
    }
  };

  return (
    <div className="app-shell">
      <div
        className="top-bar"
        style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}
      >
        <span className="brand">stock-finder-trader</span>
        <div className="tabs" style={{ marginBottom: 0 }}>
          {(["paper", "finder", "analyze", "replay", "backtest", "builder"] as Tab[]).map((t) => (
            <button
              key={t}
              type="button"
              className={`tab-btn ${tab === t ? "active" : ""}`}
              onClick={() => switchTab(t)}
            >
              {t === "paper"
                ? "Paper Bot"
                : t === "builder"
                ? "Strategy Builder"
                : t.charAt(0).toUpperCase() + t.slice(1)}
            </button>
          ))}
        </div>
      </div>

      {error && <div className="error-box">{error}</div>}

      {visited.paper && (
        <div style={{ display: tab === "paper" ? "block" : "none" }}>
          <Suspense fallback={<p className="muted">Loading...</p>}>
            <PaperBot
              onOpenSymbol={(sym) => {
                switchTab("analyze");
                runAnalyze(sym);
              }}
            />
          </Suspense>
        </div>
      )}

      {visited.finder && (
        <div style={{ display: tab === "finder" ? "block" : "none" }}>
          <Suspense fallback={<p className="muted">Loading...</p>}>
            <Finder
              strategies={strategies}
              onOpenSymbol={(sym) => {
                switchTab("analyze");
                runAnalyze(sym);
              }}
            />
          </Suspense>
        </div>
      )}

      {visited.analyze && (
        <div style={{ display: tab === "analyze" ? "block" : "none" }}>
          <div className="card" style={{ marginBottom: 12 }}>
            <form
              className="toolbar"
              style={{ marginBottom: 0 }}
              onSubmit={(e) => {
                e.preventDefault();
                runAnalyze();
              }}
            >
              <label className="muted">
                Symbol{" "}
                <input
                  value={symbol}
                  onChange={(e) => setSymbol(e.target.value.toUpperCase())}
                  placeholder="e.g. RELIANCE"
                  aria-label="Symbol"
                  style={{ width: 145 }}
                />
              </label>
              <label className="muted">
                Range{" "}
                <select
                  value={years}
                  onChange={(e) => setYears(Number(e.target.value))}
                  aria-label="Years"
                >
                  {[1, 2, 3, 5, 10].map((y) => (
                    <option key={y} value={y}>
                      {y}Y
                    </option>
                  ))}
                </select>
              </label>
              <label className="muted">
                Long MA{" "}
                <select
                  value={longMa}
                  onChange={(e) => setLongMa(Number(e.target.value))}
                  aria-label="Long MA"
                >
                  {[200, 150, 100].map((m) => (
                    <option key={m} value={m}>
                      SMA{m}
                    </option>
                  ))}
                </select>
              </label>
              <label className="muted">
                Strategy{" "}
                <select
                  value={strategy}
                  onChange={(e) => {
                    setStrategy(e.target.value);
                    localStorage.setItem("sa_strategy", e.target.value);
                  }}
                  aria-label="Strategy"
                >
                  {strategies.length === 0 ? (
                    <option value="momentum_12m">12M Relative Momentum</option>
                  ) : (
                    <>
                      {strategies.filter((s) => s.custom).length > 0 && (
                        <optgroup label="Your Strategies">
                          {strategies
                            .filter((s) => s.custom)
                            .map((s) => (
                              <option key={s.key} value={s.key}>
                                {s.name}
                              </option>
                            ))}
                        </optgroup>
                      )}
                      {strategies.filter((s) => !s.custom).length > 0 && (
                        <optgroup label="Legacy Built-ins">
                          {strategies
                            .filter((s) => !s.custom)
                            .map((s) => (
                              <option key={s.key} value={s.key}>
                                {s.name}
                              </option>
                            ))}
                        </optgroup>
                      )}
                    </>
                  )}
                </select>
              </label>
              <button type="submit" className="primary" disabled={loading}>
                {loading ? "Loading..." : "Analyze"}
              </button>
            </form>
          </div>

          {seriesData && (
            <>
              <div className="grid-2">
                <SignalCard signal={seriesData.signal} />
                <TradePlan signal={seriesData.signal} />
              </div>
              <PriceChart
                bars={seriesData.bars}
                signal={seriesData.signal}
                config={seriesData.config}
              />
              <Checklist checks={seriesData.signal.checks} />
            </>
          )}
        </div>
      )}

      {visited.replay && (
        <div style={{ display: tab === "replay" ? "block" : "none" }}>
          <Suspense fallback={<p className="muted">Loading...</p>}>
            <Replay
              symbol={symbol}
              strategy={strategy}
              strategies={strategies}
              onSymbolChange={(s) => {
                setSymbol(s);
                localStorage.setItem("sa_symbol", s);
              }}
              onStrategyChange={(k) => {
                setStrategy(k);
                localStorage.setItem("sa_strategy", k);
              }}
            />
          </Suspense>
        </div>
      )}

      {visited.backtest && (
        <div style={{ display: tab === "backtest" ? "block" : "none" }}>
          <Suspense fallback={<p className="muted">Loading...</p>}>
            <Backtest
              strategies={strategies}
              defaultStrategy={strategy}
            />
          </Suspense>
        </div>
      )}

      {visited.builder && (
        <div style={{ display: tab === "builder" ? "block" : "none" }}>
          <Suspense fallback={<p className="muted">Loading...</p>}>
            <StrategyBuilder
              symbol={symbol}
              strategies={strategies}
              onStrategiesChange={setStrategies}
              onUseStrategy={useStrategyInTab}
            />
          </Suspense>
        </div>
      )}
    </div>
  );
}
