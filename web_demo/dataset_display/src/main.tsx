import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Check,
  CircleDot,
  Database,
  Filter,
  Image as ImageIcon,
  Layers,
  Search,
  Target,
  X,
} from "lucide-react";
import "./styles.css";

type ImageRecord = {
  id: string;
  imageId: string;
  artistId: string;
  artistName: string;
  isMiku: boolean;
  bookmarks: number;
  title: string;
  tags: string[];
  relpath: string;
  width: number;
  height: number;
  thumb32: string;
  thumb96: string;
  thumb256: string;
  x: number;
  y: number;
  isQuery: boolean;
  currentResult: CurrentResult | null;
};

type CurrentResult = "correct_top1" | "wrong_top1" | "low_ap_miss";

type RetrievalMatch = {
  rank: number;
  imageId: string;
  artistId: string;
  artistName: string;
  isMiku: boolean;
  hit: boolean;
  score?: number;
};

type QueryRecord = {
  queryIndex: number;
  imageId: string;
  artistId: string;
  artistName: string;
  isMiku: boolean;
  ap: number;
  top1Hit: boolean;
  firstHitRank: number | null;
  currentResult: CurrentResult;
  matches: RetrievalMatch[];
  correctMatches: RetrievalMatch[];
};

type ResultMode = "top" | "correct";

type Stats = {
  images: number;
  artists: number;
  mikuImages: number;
  otherImages: number;
  queries: number;
  top1Hits: number;
  meanAP: number;
};

type DataBundle = {
  images: ImageRecord[];
  queries: QueryRecord[];
  stats: Stats;
};

type Tab = "retrieval" | "map" | "failures";
type CidFilter = "all" | "miku" | "other";
type ResultFilter = "all" | "correct" | "wrong" | "low_ap";

const THUMBNAIL_LIMITS = [0, 120, 240, 480, 960];

function resultLabel(q: QueryRecord): string {
  if (q.currentResult === "low_ap_miss") return "Low AP miss";
  return q.currentResult === "correct_top1" ? "Correct top-1" : "Wrong top-1";
}

function resultClass(q: QueryRecord): string {
  if (q.currentResult === "low_ap_miss") return "status-low";
  return q.currentResult === "correct_top1" ? "status-hit" : "status-fail";
}

function resultRank(q: QueryRecord): number {
  if (q.currentResult === "low_ap_miss") return 0;
  return q.currentResult === "correct_top1" ? 2 : 1;
}

async function loadData(): Promise<DataBundle> {
  const [images, queries, stats] = await Promise.all([
    fetch("/data/images.json").then((r) => r.json()),
    fetch("/data/queries.json").then((r) => r.json()),
    fetch("/data/stats.json").then((r) => r.json()),
  ]);
  return { images, queries, stats };
}

function fmtPct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function typeLabel(isMiku: boolean): string {
  return isMiku ? "Miku" : "Other";
}

function App() {
  const [bundle, setBundle] = useState<DataBundle | null>(null);
  const [tab, setTab] = useState<Tab>("retrieval");
  const [queryText, setQueryText] = useState("");
  const [cidFilter, setCidFilter] = useState<CidFilter>("all");
  const [resultFilter, setResultFilter] = useState<ResultFilter>("all");
  const [selectedQueryId, setSelectedQueryId] = useState<string | null>(null);

  useEffect(() => {
    loadData().then((data) => {
      setBundle(data);
      const firstHit = data.queries.find((q) => q.top1Hit) ?? data.queries[0];
      setSelectedQueryId(firstHit?.imageId ?? null);
    });
  }, []);

  const maps = useMemo(() => {
    if (!bundle) return null;
    const imagesById = new Map(bundle.images.map((img) => [img.id, img]));
    const queriesByImageId = new Map(bundle.queries.map((q) => [q.imageId, q]));
    return { imagesById, queriesByImageId };
  }, [bundle]);

  const selectedQuery = useMemo(() => {
    if (!bundle || !selectedQueryId) return null;
    return bundle.queries.find((q) => q.imageId === selectedQueryId) ?? null;
  }, [bundle, selectedQueryId]);

  const selectedImage = maps && selectedQuery ? maps.imagesById.get(selectedQuery.imageId) ?? null : null;

  const filteredQueries = useMemo(() => {
    if (!bundle) return [];
    const needle = queryText.trim().toLowerCase();
    return bundle.queries
      .filter((q) => {
        if (cidFilter === "miku" && !q.isMiku) return false;
        if (cidFilter === "other" && q.isMiku) return false;
        if (resultFilter === "correct" && !q.top1Hit) return false;
        if (resultFilter === "wrong" && q.top1Hit) return false;
        if (resultFilter === "low_ap" && (q.top1Hit || q.ap >= 0.12)) return false;
        if (!needle) return true;
        const img = maps?.imagesById.get(q.imageId);
        return (
          q.artistName.toLowerCase().includes(needle) ||
          q.artistId.toLowerCase().includes(needle) ||
          q.imageId.toLowerCase().includes(needle) ||
          (img?.imageId ?? "").toLowerCase().includes(needle) ||
          (img?.title ?? "").toLowerCase().includes(needle)
        );
      })
      .sort((a, b) => resultRank(a) - resultRank(b) || a.ap - b.ap);
  }, [bundle, cidFilter, maps, queryText, resultFilter]);

  if (!bundle || !maps) {
    return (
      <main className="loading">
        <Database size={28} />
        <span>Loading Miku dataset retrieval workspace...</span>
      </main>
    );
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <Database size={22} />
          <div>
            <h1>Miku Dataset Retrieval</h1>
            <p>ASRSE M3 | {bundle.stats.images} images | {bundle.stats.artists} artists</p>
          </div>
        </div>
        <div className="stats-strip">
          <Stat label="Queries" value={String(bundle.stats.queries)} />
          <Stat label="Miku" value={String(bundle.stats.mikuImages)} />
          <Stat label="Other" value={String(bundle.stats.otherImages)} />
          <Stat label="Hit@1" value={fmtPct(bundle.stats.top1Hits / bundle.stats.queries)} />
          <Stat label="Mean AP" value={fmtPct(bundle.stats.meanAP)} />
        </div>
      </header>

      <nav className="tabs">
        <TabButton active={tab === "retrieval"} onClick={() => setTab("retrieval")} icon={<ImageIcon size={17} />}>
          Retrieval
        </TabButton>
        <TabButton active={tab === "map"} onClick={() => setTab("map")} icon={<Layers size={17} />}>
          Dataset Map
        </TabButton>
        <TabButton active={tab === "failures"} onClick={() => setTab("failures")} icon={<Target size={17} />}>
          Failures
        </TabButton>
      </nav>

      <section className="workspace">
        <aside className="sidebar">
          <div className="search-box">
            <Search size={16} />
            <input
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Search artist, title, image id"
            />
          </div>

          <div className="filter-row">
            <Filter size={15} />
            <select value={cidFilter} onChange={(e) => setCidFilter(e.target.value as CidFilter)}>
              <option value="all">All images</option>
              <option value="miku">Miku only</option>
              <option value="other">Other only</option>
            </select>
          </div>

          <div className="filter-row">
            <CircleDot size={15} />
            <select value={resultFilter} onChange={(e) => setResultFilter(e.target.value as ResultFilter)}>
              <option value="all">All current results</option>
              <option value="correct">Correct top-1</option>
              <option value="wrong">Wrong top-1</option>
              <option value="low_ap">Low AP misses</option>
            </select>
          </div>

          <div className="query-count">{filteredQueries.length} query images</div>

          <div className="query-list">
            {filteredQueries.map((q) => {
              const img = maps.imagesById.get(q.imageId)!;
              return (
                <button
                  className={`query-row ${q.imageId === selectedQueryId ? "selected" : ""}`}
                  key={q.imageId}
                  onClick={() => {
                    setSelectedQueryId(q.imageId);
                    if (tab === "failures" && q.top1Hit) setTab("retrieval");
                  }}
                >
                  <img src={img.thumb96} alt="" />
                  <span className="query-meta">
                    <strong>{q.artistName}</strong>
                    <span>
                      {typeLabel(q.isMiku)} · AP {fmtPct(q.ap)}
                    </span>
                    <em className={resultClass(q)}>{resultLabel(q)}</em>
                  </span>
                  {q.top1Hit ? <Check size={16} /> : <X size={16} />}
                </button>
              );
            })}
          </div>
        </aside>

        <main className="content">
          {tab === "retrieval" && selectedQuery && selectedImage && (
            <RetrievalView query={selectedQuery} queryImage={selectedImage} maps={maps} />
          )}
          {tab === "map" && (
            <DatasetMap
              images={bundle.images}
              queriesByImageId={maps.queriesByImageId}
              imagesById={maps.imagesById}
              selectedQuery={selectedQuery}
              onSelectQuery={(id) => setSelectedQueryId(id)}
            />
          )}
          {tab === "failures" && (
            <FailureView
              queries={bundle.queries}
              imagesById={maps.imagesById}
              onSelect={(id) => {
                setSelectedQueryId(id);
                setTab("retrieval");
              }}
            />
          )}
        </main>
      </section>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function TabButton({
  active,
  onClick,
  icon,
  children,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <button className={`tab-button ${active ? "active" : ""}`} onClick={onClick}>
      {icon}
      {children}
    </button>
  );
}

function RetrievalView({
  query,
  queryImage,
  maps,
}: {
  query: QueryRecord;
  queryImage: ImageRecord;
  maps: {
    imagesById: Map<string, ImageRecord>;
  };
}) {
  const [resultMode, setResultMode] = useState<ResultMode>("top");
  const activeMatches = resultMode === "top" ? query.matches : query.correctMatches;

  return (
    <div className="retrieval-view">
      <section className="query-hero">
        <img src={queryImage.thumb256} alt="" />
        <div className="query-info">
          <span className={`status-pill ${resultClass(query)}`}>{resultLabel(query)}</span>
          <h2>{query.artistName}</h2>
          <p>{queryImage.title || queryImage.imageId}</p>
          <div className="metric-grid">
            <Metric label="Type" value={typeLabel(query.isMiku)} />
            <Metric label="AP" value={fmtPct(query.ap)} />
            <Metric label="Hit@1" value={query.top1Hit ? "yes" : "no"} />
            <Metric label="First hit" value={query.firstHitRank ? `#${query.firstHitRank}` : "none"} />
          </div>
        </div>
      </section>

      <section className="result-section">
        <div className="section-title">
          <div>
            <h3>{resultMode === "top" ? "Top matches" : "Correct artist ranks"}</h3>
            <p>
              {resultMode === "top"
                ? "Highest-ranked retrieved images"
                : "Same-artist gallery images and their retrieval ranks"}
            </p>
          </div>
          <div className="segmented compact">
            <button className={resultMode === "top" ? "active" : ""} onClick={() => setResultMode("top")}>
              Top matches
            </button>
            <button className={resultMode === "correct" ? "active" : ""} onClick={() => setResultMode("correct")}>
              Correct artist ranks
            </button>
          </div>
        </div>
        <div className="result-grid">
          {activeMatches.map((match) => {
            const img = maps.imagesById.get(match.imageId);
            if (!img) return null;
            return (
              <ResultCard
                key={`${query.imageId}-${resultMode}-${match.rank}-${match.imageId}`}
                match={match}
                image={img}
                forceHit={resultMode === "correct"}
                showScore={resultMode === "correct"}
              />
            );
          })}
        </div>
        {resultMode === "correct" && activeMatches.length === 0 && (
          <div className="empty-state">No same-artist gallery image is available for this query.</div>
        )}
      </section>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ResultCard({
  match,
  image,
  forceHit = false,
  showScore = false,
}: {
  match: RetrievalMatch;
  image: ImageRecord;
  forceHit?: boolean;
  showScore?: boolean;
}) {
  return (
    <article className={`result-card ${match.hit || forceHit ? "hit" : ""}`}>
      <div className="rank-badge">#{match.rank}</div>
      <img src={image.thumb256} alt="" />
      <div className="card-caption">
        <strong>{match.artistName}</strong>
        <span>{typeLabel(match.isMiku)}</span>
        <em>
          {match.hit || forceHit ? "same artist" : "different artist"}
          {showScore && typeof match.score === "number" ? ` · score ${match.score.toFixed(3)}` : ""}
        </em>
      </div>
    </article>
  );
}

function DatasetMap({
  images,
  queriesByImageId,
  imagesById,
  selectedQuery,
  onSelectQuery,
}: {
  images: ImageRecord[];
  queriesByImageId: Map<string, QueryRecord>;
  imagesById: Map<string, ImageRecord>;
  selectedQuery: QueryRecord | null;
  onSelectQuery: (imageId: string) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const imageCache = useRef(new Map<string, HTMLImageElement>());
  const [zoom, setZoom] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [hovered, setHovered] = useState<ImageRecord | null>(null);
  const [showOnlyQueries, setShowOnlyQueries] = useState(false);
  const [cid, setCid] = useState<CidFilter>("all");
  const [resultMode, setResultMode] = useState<ResultMode>("top");
  const [thumbnailLimit, setThumbnailLimit] = useState(240);
  const drag = useRef<{ x: number; y: number; ox: number; oy: number } | null>(null);

  const activeMatches = useMemo(() => {
    if (!selectedQuery) return [];
    return resultMode === "top" ? selectedQuery.matches : selectedQuery.correctMatches;
  }, [resultMode, selectedQuery]);

  const selectedIds = useMemo(() => {
    const ids = new Set<string>();
    if (selectedQuery) {
      ids.add(selectedQuery.imageId);
      activeMatches.forEach((m) => ids.add(m.imageId));
    }
    return ids;
  }, [activeMatches, selectedQuery]);

  const visibleImages = useMemo(() => {
    return images.filter((img) => {
      if (showOnlyQueries && !img.isQuery) return false;
      if (cid === "miku" && !img.isMiku) return false;
      if (cid === "other" && img.isMiku) return false;
      return true;
    });
  }, [cid, images, showOnlyQueries]);

  const draw = () => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = wrap.getBoundingClientRect();
    canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    canvas.style.width = `${rect.width}px`;
    canvas.style.height = `${rect.height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);
    ctx.fillStyle = "#050608";
    ctx.fillRect(0, 0, rect.width, rect.height);

    const base = Math.min(rect.width, rect.height) * 0.92;
    const thumbnailMode = zoom >= 2.0;
    const size = !thumbnailMode ? 5 : zoom < 3.6 ? 28 : 48;
    const level = zoom < 3.6 ? "thumb96" : "thumb256";
    const centerX = rect.width / 2 + offset.x;
    const centerY = rect.height / 2 + offset.y;

    const projected: Array<{ img: ImageRecord; x: number; y: number; selected: boolean; dist: number }> = [];

    for (const img of visibleImages) {
      const x = centerX + (img.x - 0.5) * base * zoom;
      const y = centerY + (img.y - 0.5) * base * zoom;
      if (x < -size || y < -size || x > rect.width + size || y > rect.height + size) continue;
      const selected = selectedIds.has(img.id);
      const dx = x - rect.width / 2;
      const dy = y - rect.height / 2;
      projected.push({ img, x, y, selected, dist: dx * dx + dy * dy });
    }

    const thumbnailIds = new Set<string>();
    if (thumbnailMode) {
      projected
        .filter((item) => !item.selected)
        .sort((a, b) => a.dist - b.dist)
        .slice(0, thumbnailLimit)
        .forEach((item) => thumbnailIds.add(item.img.id));
    }
    projected.filter((item) => item.selected).forEach((item) => thumbnailIds.add(item.img.id));

    for (const item of projected) {
      if (item.selected || thumbnailIds.has(item.img.id)) continue;
      ctx.fillStyle = item.img.isMiku ? "rgba(103, 232, 249, 0.75)" : "rgba(251, 191, 36, 0.7)";
      ctx.fillRect(item.x - size / 2, item.y - size / 2, size, size);
    }

    for (const item of projected) {
      const img = item.img;
      const selected = item.selected;
      const shouldDrawThumbnail = selected || thumbnailIds.has(img.id);
      if (shouldDrawThumbnail) {
        const src = (thumbnailMode ? img[level] : img.thumb96) as string;
        let node = imageCache.current.get(src);
        if (!node) {
          node = new Image();
          node.src = src;
          node.onload = draw;
          imageCache.current.set(src, node);
        }
        const drawSize = selected && !thumbnailMode ? 34 : size;
        if (node.complete) {
          ctx.drawImage(node, item.x - drawSize / 2, item.y - drawSize / 2, drawSize, drawSize);
        } else {
          ctx.fillStyle = img.isMiku ? "rgba(103, 232, 249, 0.75)" : "rgba(251, 191, 36, 0.7)";
          ctx.fillRect(item.x - drawSize / 2, item.y - drawSize / 2, drawSize, drawSize);
        }
      } else if (img.id === hovered?.id) {
        ctx.fillStyle = img.isMiku ? "rgba(103, 232, 249, 0.75)" : "rgba(251, 191, 36, 0.7)";
        ctx.fillRect(item.x - size / 2, item.y - size / 2, size, size);
      }
      if (selected || img.id === hovered?.id) {
        ctx.strokeStyle = img.id === selectedQuery?.imageId ? "#67e8f9" : selected ? "#bef264" : "#f8fafc";
        ctx.lineWidth = img.id === selectedQuery?.imageId ? 3 : 2;
        const strokeSize = selected && !thumbnailMode ? 34 : size;
        ctx.strokeRect(item.x - strokeSize / 2 - 2, item.y - strokeSize / 2 - 2, strokeSize + 4, strokeSize + 4);
      }
    }
  };

  useEffect(() => {
    draw();
    const resize = () => draw();
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  });

  const hitTest = (clientX: number, clientY: number): ImageRecord | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x0 = clientX - rect.left;
    const y0 = clientY - rect.top;
    const base = Math.min(rect.width, rect.height) * 0.92;
    const size = zoom < 2.0 ? 12 : zoom < 3.6 ? 28 : 48;
    const centerX = rect.width / 2 + offset.x;
    const centerY = rect.height / 2 + offset.y;
    let best: ImageRecord | null = null;
    let bestDist = Infinity;
    for (const img of visibleImages) {
      const x = centerX + (img.x - 0.5) * base * zoom;
      const y = centerY + (img.y - 0.5) * base * zoom;
      const dx = x - x0;
      const dy = y - y0;
      const dist = dx * dx + dy * dy;
      if (dist < bestDist && dist < (size * size) / 1.2) {
        best = img;
        bestDist = dist;
      }
    }
    return best;
  };

  return (
    <div className="map-view">
      <div className="map-toolbar">
        <div className="segmented">
          <button className={cid === "all" ? "active" : ""} onClick={() => setCid("all")}>All</button>
          <button className={cid === "miku" ? "active" : ""} onClick={() => setCid("miku")}>Miku</button>
          <button className={cid === "other" ? "active" : ""} onClick={() => setCid("other")}>Other</button>
        </div>
        <div className="segmented">
          <button className={resultMode === "top" ? "active" : ""} onClick={() => setResultMode("top")}>
            Top matches
          </button>
          <button className={resultMode === "correct" ? "active" : ""} onClick={() => setResultMode("correct")}>
            Correct ranks
          </button>
        </div>
        <label className="map-limit">
          <span>Thumbs</span>
          <select value={thumbnailLimit} onChange={(e) => setThumbnailLimit(Number(e.target.value))}>
            {THUMBNAIL_LIMITS.map((limit) => (
              <option key={limit} value={limit}>{limit === 0 ? "Selected" : limit}</option>
            ))}
          </select>
        </label>
        <label className="toggle">
          <input type="checkbox" checked={showOnlyQueries} onChange={(e) => setShowOnlyQueries(e.target.checked)} />
          Query images only
        </label>
        <button className="ghost-button" onClick={() => { setZoom(1); setOffset({ x: 0, y: 0 }); }}>
          Reset view
        </button>
        <span className="map-count">
          {visibleImages.length} images | {activeMatches.length} active
        </span>
      </div>
      <div
        className="map-canvas-wrap"
        ref={wrapRef}
        onWheel={(e) => {
          e.preventDefault();
          const next = Math.max(0.75, Math.min(8, zoom * (e.deltaY > 0 ? 0.9 : 1.1)));
          setZoom(next);
        }}
        onMouseDown={(e) => {
          drag.current = { x: e.clientX, y: e.clientY, ox: offset.x, oy: offset.y };
        }}
        onMouseMove={(e) => {
          if (drag.current) {
            setOffset({
              x: drag.current.ox + e.clientX - drag.current.x,
              y: drag.current.oy + e.clientY - drag.current.y,
            });
          } else {
            setHovered(hitTest(e.clientX, e.clientY));
          }
        }}
        onMouseUp={() => {
          drag.current = null;
        }}
        onMouseLeave={() => {
          drag.current = null;
          setHovered(null);
        }}
        onClick={(e) => {
          const hit = hitTest(e.clientX, e.clientY);
          if (hit && queriesByImageId.has(hit.id)) onSelectQuery(hit.id);
        }}
      >
        <canvas ref={canvasRef} />
        {hovered && (
          <div className="map-tooltip">
            <img src={hovered.thumb256} alt="" />
            <strong>{hovered.artistName}</strong>
            <span>{typeLabel(hovered.isMiku)} · {hovered.title || hovered.imageId}</span>
            <em>{queriesByImageId.has(hovered.id) ? "query image" : "dataset image"}</em>
          </div>
        )}
      </div>
      {selectedQuery && (
        <div className="map-selection">
          <strong>Selected query:</strong> {imagesById.get(selectedQuery.imageId)?.artistName} | AP {fmtPct(selectedQuery.ap)}
          <span>Cyan query | green {resultMode === "top" ? "top matches" : "correct ranks"}</span>
        </div>
      )}
    </div>
  );
}

function FailureView({
  queries,
  imagesById,
  onSelect,
}: {
  queries: QueryRecord[];
  imagesById: Map<string, ImageRecord>;
  onSelect: (id: string) => void;
}) {
  const grouped = useMemo(() => {
    const groups = {
      low_ap: queries.filter((q) => !q.top1Hit && q.ap < 0.12).sort((a, b) => a.ap - b.ap),
      wrong_top1: queries.filter((q) => !q.top1Hit && q.ap >= 0.12).sort((a, b) => a.ap - b.ap),
      correct_top1: queries.filter((q) => q.top1Hit).sort((a, b) => b.ap - a.ap),
    };
    return groups;
  }, [queries]);

  return (
    <div className="failure-view">
      {[
        ["low_ap", "Low AP misses"],
        ["wrong_top1", "Wrong top-1"],
        ["correct_top1", "Correct top-1 examples"],
      ].map(([key, label]) => (
        <section className="failure-section" key={key}>
          <div className="section-title">
            <h3>{label}</h3>
            <p>{grouped[key as keyof typeof grouped].length} query images</p>
          </div>
          <div className="failure-grid">
            {grouped[key as keyof typeof grouped].slice(0, 24).map((q) => {
              const img = imagesById.get(q.imageId);
              const top = q.matches[0] ? imagesById.get(q.matches[0].imageId) : null;
              if (!img) return null;
              return (
                <button className="failure-card" key={q.imageId} onClick={() => onSelect(q.imageId)}>
                  <img src={img.thumb96} alt="" />
                  {top && <img src={top.thumb96} alt="" />}
                  <span>
                    <strong>{q.artistName}</strong>
                    <em>AP {fmtPct(q.ap)} · first hit {q.firstHitRank ? `#${q.firstHitRank}` : "none"}</em>
                  </span>
                </button>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
