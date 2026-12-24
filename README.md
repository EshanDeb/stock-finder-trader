# stock-analyzer

Personal technical analysis, causal backtesting, bar-by-bar replay, paper position tracker, and out-of-sample research toolkit for NSE (Indian) equities.

## Quickstart

### 1. Python Backend
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional LLM narration (disabled unless ANTHROPIC_API_KEY is set in .env):
# pip install -r requirements-agent.txt
```

Run the offline synthetic test suite:
```bash
pytest
```

Start the FastAPI server:
```bash
uvicorn stock_analyzer.api:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend (React 19 + Vite 6 + TypeScript 5 + lightweight-charts v5)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. To serve the production bundle directly from FastAPI at `/`, run `npm run build` in `frontend/`.

### 3. CLI Usage
```bash
# Single-stock analysis
python -m stock_analyzer.cli RELIANCE --years 2

# Backtest across universe.txt
python -m stock_analyzer.backtest --universe universe.txt --years 5 --strategy trend_breakout

# Research toolkit
python -m stock_analyzer.research build --universe universe.txt --years 5
python -m stock_analyzer.research features --split stock
python -m stock_analyzer.research rule "rs_6m > 0.3 and atr_pct < 3" --why "leaders" --log
python -m stock_analyzer.research log
```
