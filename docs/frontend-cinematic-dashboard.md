# Frontend — Cinematic landing and QuantAI operations dashboard

Status: **implemented; awaiting acceptance**. The UI uses simulated typed fixtures and
does not train models or connect to a broker.

## Visual system

The interface uses a navy-black background (`#050608` to `#0A0C14`), off-white text
(`#F3F1EC`), blue/violet data accents (`#4E9EF0`, `#8B7FE8`, `#B39DFF`) and warm gold
risk accents (`#F2A93C`, `#D4A24E`, `#FFD98E`). Green/red are restricted to positive and
negative price/PnL values.

Typography separates display/labels from data: Space Grotesk for identity and headings,
Inter for descriptive text, and IBM Plex Mono for every market value, score, timestamp,
constraint and log.

## Landing

The landing is a code-native interpretation of the supplied cinematic reference:

- metallic `QUANTAI` wordmark centered in a large dark field;
- capability glass card at upper-left and simulated volatility card at upper-right;
- Canvas 2D particle network following several price-like waves;
- ticker/expert nodes, curved connections, blue/violet and gold pulses;
- independent vertical float, subtle horizontal sway and breathing radius per node;
- traveling data-pulse rings that move through the network over time;
- bottom dashboard entry card and explicit research disclaimer.

The Canvas caps device pixel ratio and rendering rate, pauses when the document is hidden,
paints a complete initial frame, and becomes static under `prefers-reduced-motion`.

## Dashboard

The fixed desktop sidebar becomes a five-item bottom navigation on mobile. The top pipeline
draws a curved Feature → Router → Expert → Risk → Policy → Shield route. Orders remain a
disabled placeholder.

Implemented screens:

1. Portfolio Overview — NAV, PnL, risk budget, allocation, current/target positions.
2. Router Inspector — posterior context, eligibility, conditional loss and top-1 route.
3. Expert Performance — offline OOF regime matrix, calibration and model economics.
4. Risk Monitor — covariance, factor-prior cold start and Risk Shield intervention log.
5. RL Diagnostics — raw/executed actions, reward components and smooth cold-start takeover.

Every current UI value is imported from typed simulated fixtures. Labels explicitly say
`SIMULATED`, `OOF`, `DEFERRED`, or `RL UNTRAINED` as appropriate.

## Commands

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
npm.cmd run test
npm.cmd run build
```

## Verification snapshot

- TypeScript/Vite production build: PASS.
- Frontend component tests: 4 passed.
- Existing Python contract tests: 44 passed.
- Production assets at acceptance: 229.31 kB JS and 28.06 kB CSS before gzip.
- Visual QA: 1920×1080 landing, 1440×1000 Router Inspector, 500×844 mobile portfolio.
- Particle layer, desktop density and mobile navigation were inspected from local Chrome
  headless screenshots.
