"use client";

import { useEffect, useState, useCallback, useRef, DragEvent } from "react";
import {
  Activity,
  UploadCloud,
  FileText,
  Cpu,
  ChevronRight,
  Users,
  MessageSquareQuote,
  RefreshCw,
  AlertCircle,
  CheckCircle2,
  X,
  Database,
  Layers,
  Sparkles,
  BarChart3,
} from "lucide-react";

// ---------------------------------------------------------------------------
// Types mirroring the FastAPI response models
// ---------------------------------------------------------------------------
interface CapabilityCluster {
  cluster_id: string;
  capability_name: string;
  summary: string;
  customer_quotes: string[];
  customers_requesting: string[];
  item_count: number;
  customer_count: number;
}

interface AnalysisResult {
  ranked_capabilities: CapabilityCluster[];
  files_processed: number;
  total_items_extracted: number;
  total_clusters: number;
  processing_time_seconds: number;
}

interface JobStatus {
  job_id: string;
  status: "queued" | "processing" | "complete" | "failed";
  result?: AnalysisResult;
  error?: string;
}

interface StagedFiles {
  files: string[];
  count: number;
}

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

// ---------------------------------------------------------------------------
// Pipeline stages for the progress tracker
// ---------------------------------------------------------------------------
const STAGES = [
  { label: "Ingestion",        icon: Database   },
  { label: "Extraction",       icon: FileText   },
  { label: "Vector Embeddings",icon: Layers     },
  { label: "Synthesis",        icon: Sparkles   },
  { label: "Ranking",          icon: BarChart3  },
];

// ---------------------------------------------------------------------------
// Small reusable components
// ---------------------------------------------------------------------------
function Badge({ online }: { online: boolean | null }) {
  if (online === null)
    return (
      <span className="flex items-center gap-1.5 rounded-full bg-gray-100 px-3 py-1 text-xs font-medium text-gray-500 dark:bg-gray-700 dark:text-gray-400">
        <span className="h-2 w-2 animate-pulse rounded-full bg-gray-400" />
        Checking…
      </span>
    );
  return online ? (
    <span className="flex items-center gap-1.5 rounded-full bg-green-100 px-3 py-1 text-xs font-medium text-green-700 dark:bg-green-900/40 dark:text-green-400">
      <CheckCircle2 className="h-3.5 w-3.5" />
      Online
    </span>
  ) : (
    <span className="flex items-center gap-1.5 rounded-full bg-red-100 px-3 py-1 text-xs font-medium text-red-700 dark:bg-red-900/40 dark:text-red-400">
      <AlertCircle className="h-3.5 w-3.5" />
      Offline
    </span>
  );
}

function StatCard({
  label,
  value,
  sub,
  accent = false,
}: {
  label: string;
  value: string | number;
  sub?: string;
  accent?: boolean;
}) {
  return (
    <div
      className={`rounded-xl border p-4 ${
        accent
          ? "border-indigo-200 bg-indigo-50 dark:border-indigo-800 dark:bg-indigo-950/40"
          : "border-gray-200 bg-white dark:border-gray-700 dark:bg-gray-800"
      }`}
    >
      <p className="text-xs text-gray-500 dark:text-gray-400">{label}</p>
      <p
        className={`mt-1 truncate text-2xl font-bold ${
          accent ? "text-indigo-700 dark:text-indigo-300" : "text-gray-900 dark:text-white"
        }`}
      >
        {value}
      </p>
      {sub && <p className="mt-0.5 truncate text-[11px] text-gray-400 dark:text-gray-500">{sub}</p>}
    </div>
  );
}

// Priority derived from customer_count relative to the top cluster
function priorityBadge(rank: number, total: number) {
  const pct = total <= 1 ? 1 : 1 - (rank - 1) / (total - 1);
  if (pct >= 0.66)
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-red-100 px-2 py-0.5 text-[11px] font-semibold text-red-700 dark:bg-red-900/40 dark:text-red-400">
        <span className="h-1.5 w-1.5 rounded-full bg-red-500" />
        High
      </span>
    );
  if (pct >= 0.33)
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-700 dark:bg-amber-900/40 dark:text-amber-400">
        <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
        Medium
      </span>
    );
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-gray-100 px-2 py-0.5 text-[11px] font-semibold text-gray-600 dark:bg-gray-700 dark:text-gray-400">
      <span className="h-1.5 w-1.5 rounded-full bg-gray-400" />
      Low
    </span>
  );
}

// Customer reach: % of total customers who mentioned this capability
function customerReach(cap: CapabilityCluster, totalCustomers: number): number {
  return totalCustomers > 0 ? Math.round((cap.customer_count / totalCustomers) * 100) : 0;
}

function CapabilityCard({
  cap,
  rank,
  total,
  maxCustomers,
}: {
  cap: CapabilityCluster;
  rank: number;
  total: number;
  maxCustomers: number;
}) {
  const [open, setOpen] = useState(false);
  const reach = customerReach(cap, maxCustomers);
  const reachColor =
    reach >= 66 ? "text-red-600 dark:text-red-400"
    : reach >= 33 ? "text-amber-600 dark:text-amber-400"
    : "text-gray-500 dark:text-gray-400";

  return (
    <div className="overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm transition hover:shadow-md dark:border-gray-700 dark:bg-gray-800">
      {/* Card header */}
      <div className="flex items-start gap-3 p-5">
        {/* Rank bubble */}
        <span className="flex h-8 w-8 flex-shrink-0 items-center justify-center rounded-full bg-indigo-100 text-xs font-bold text-indigo-700 dark:bg-indigo-900/50 dark:text-indigo-300">
          #{rank}
        </span>

        <div className="min-w-0 flex-1">
          {/* Title row */}
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-gray-900 dark:text-white">
              {cap.capability_name}
            </h3>
            {priorityBadge(rank, total)}
          </div>

          {/* Meta row */}
          <div className="mt-1.5 flex flex-wrap items-center gap-3 text-xs text-gray-500 dark:text-gray-400">
            {/* Customer reach */}
            <span className={`flex items-center gap-1 font-semibold ${reachColor}`}>
              <BarChart3 className="h-3 w-3" />
              {reach}% of customers
            </span>
            <span className="flex items-center gap-1">
              <Users className="h-3 w-3" />
              {cap.customer_count} customer{cap.customer_count !== 1 ? "s" : ""}
            </span>
            <span className="flex items-center gap-1">
              <MessageSquareQuote className="h-3 w-3" />
              {cap.item_count} mention{cap.item_count !== 1 ? "s" : ""}
            </span>
          </div>

          {/* Customer reach bar */}
          <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-gray-100 dark:bg-gray-700">
            <div
              className={`h-full rounded-full transition-all ${
                reach >= 66 ? "bg-red-400"
                : reach >= 33 ? "bg-amber-400"
                : "bg-gray-300 dark:bg-gray-500"
              }`}
              style={{ width: `${reach}%` }}
            />
          </div>
        </div>
      </div>

      {/* Summary */}
      {cap.summary && (
        <p className="border-t border-gray-100 px-5 py-3 text-xs leading-relaxed text-gray-600 dark:border-gray-700 dark:text-gray-400">
          {cap.summary}
        </p>
      )}

      {/* Requesting customers */}
      {cap.customers_requesting.length > 0 && (
        <div className="flex flex-wrap gap-1.5 border-t border-gray-100 px-5 py-3 dark:border-gray-700">
          {cap.customers_requesting.map((c) => (
            <span
              key={c}
              className="rounded-full border border-gray-200 bg-gray-50 px-2 py-0.5 text-[11px] text-gray-600 dark:border-gray-600 dark:bg-gray-700 dark:text-gray-300"
            >
              {c}
            </span>
          ))}
        </div>
      )}

      {/* Expandable quotes accordion */}
      {cap.customer_quotes.length > 0 && (
        <div className="border-t border-gray-100 dark:border-gray-700">
          <button
            onClick={() => setOpen((o) => !o)}
            className="flex w-full items-center justify-between px-5 py-3 text-xs font-medium text-indigo-600 hover:bg-indigo-50 dark:text-indigo-400 dark:hover:bg-indigo-950/30"
          >
            <span className="flex items-center gap-1.5">
              <MessageSquareQuote className="h-3.5 w-3.5" />
              {open ? "Hide" : "Show"} customer feedback snippets ({cap.customer_quotes.length})
            </span>
            <ChevronRight
              className={`h-3.5 w-3.5 transition-transform ${open ? "rotate-90" : ""}`}
            />
          </button>

          {open && (
            <div className="space-y-2 px-5 pb-4">
              {cap.customer_quotes.map((q, i) => (
                <blockquote
                  key={i}
                  className="rounded-lg border-l-2 border-indigo-300 bg-indigo-50/50 py-2 pl-3 pr-2 text-xs italic leading-relaxed text-gray-600 dark:border-indigo-600 dark:bg-indigo-950/20 dark:text-gray-400"
                >
                  &ldquo;{q}&rdquo;
                </blockquote>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main page
// ---------------------------------------------------------------------------
export default function Home() {
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [stagedFiles, setStagedFiles] = useState<StagedFiles | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobStatus, setJobStatus] = useState<JobStatus | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [polling, setPolling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeStage, setActiveStage] = useState<number>(-1);
  const [dragOver, setDragOver] = useState(false);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // ── Health check on mount ────────────────────────────────────────────────
  useEffect(() => {
    fetch(`${API}/api/health`)
      .then((r) => setApiOnline(r.ok))
      .catch(() => setApiOnline(false));
  }, []);

  // ── Fetch staged files ───────────────────────────────────────────────────
  const refreshFiles = useCallback(() => {
    fetch(`${API}/api/files`)
      .then((r) => r.json())
      .then(setStagedFiles)
      .catch(() => setStagedFiles({ files: [], count: 0 }));
  }, []);

  useEffect(() => { refreshFiles(); }, [refreshFiles]);

  // ── Poll job status every 2.5 s + advance stage indicator ───────────────
  useEffect(() => {
    if (!jobId || !polling) return;
    let tick = 0;
    const interval = setInterval(async () => {
      // Advance the visual stage indicator (one step every ~5 s)
      tick += 1;
      setActiveStage(Math.min(Math.floor(tick / 2), STAGES.length - 1));

      const r = await fetch(`${API}/api/jobs/${jobId}`);
      const data: JobStatus = await r.json();
      setJobStatus(data);
      if (data.status === "complete") {
        setActiveStage(STAGES.length); // all done
        setResult(data.result ?? null);
        setPolling(false);
      } else if (data.status === "failed") {
        setError(data.error ?? "Pipeline failed.");
        setPolling(false);
        setActiveStage(-1);
      }
    }, 2500);
    return () => clearInterval(interval);
  }, [jobId, polling]);

  // ── File drop / browse upload ────────────────────────────────────────────
  async function uploadFiles(files: FileList | null) {
    if (!files || files.length === 0) return;
    const allowed = Array.from(files).filter(
      (f) => f.name.endsWith(".txt") || f.name.endsWith(".json") || f.name.endsWith(".docx")
    );
    if (allowed.length === 0) {
      setUploadMsg("Only .txt, .json, and .docx files are accepted.");
      return;
    }
    const form = new FormData();
    allowed.forEach((f) => form.append("files", f));
    try {
      const r = await fetch(`${API}/api/upload`, { method: "POST", body: form });
      const body = await r.json();
      if (r.ok) {
        const n = body.saved?.length ?? allowed.length;
        setUploadMsg(`${n} file${n !== 1 ? "s" : ""} staged successfully.`);
        refreshFiles();
      } else {
        setUploadMsg(`Upload failed: ${body.detail ?? "unknown error"}`);
      }
    } catch {
      setUploadMsg("Could not reach the API. Is the backend running?");
    }
    setTimeout(() => setUploadMsg(null), 5000);
  }

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setDragOver(false);
    uploadFiles(e.dataTransfer.files);
  }

  // ── Trigger analysis ─────────────────────────────────────────────────────
  async function handleAnalyze() {
    setError(null);
    setResult(null);
    setJobStatus(null);
    setActiveStage(0);
    try {
      const r = await fetch(`${API}/api/analyze`, { method: "POST" });
      if (!r.ok) {
        const body = await r.json();
        setError(body.detail ?? "Failed to start pipeline.");
        setActiveStage(-1);
        return;
      }
      const body = await r.json();
      setJobId(body.job_id);
      setPolling(true);
    } catch {
      setError("Could not reach the API. Is the backend running?");
      setActiveStage(-1);
    }
  }

  const isRunning =
    polling ||
    jobStatus?.status === "processing" ||
    jobStatus?.status === "queued";

  // ---------------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------------
  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900">

      {/* ── Header ── */}
      <header className="sticky top-0 z-10 border-b border-gray-200 bg-white/80 backdrop-blur dark:border-gray-700 dark:bg-gray-900/80">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600">
              <Cpu className="h-5 w-5 text-white" />
            </div>
            <div>
              <h1 className="text-base font-bold text-gray-900 dark:text-white">
                MeshDefend Customer Feedback Filter
              </h1>
              <p className="text-xs text-gray-500 dark:text-gray-400">
                5-stage async pipeline · semantic clustering · ranked output
              </p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-xs text-gray-400 dark:text-gray-500">API</span>
            <Badge online={apiOnline} />
          </div>
        </div>
      </header>

      {/* ── Body grid ── */}
      <main className="mx-auto grid max-w-7xl gap-6 px-6 py-8 lg:grid-cols-[320px_1fr]">

        {/* ══ LEFT SIDEBAR ══ */}
        <aside className="space-y-4">

          {/* ── Dropzone + staged files card ── */}
          <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-gray-700 dark:bg-gray-800">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-gray-700 dark:text-gray-300">
                <UploadCloud className="h-4 w-4 text-indigo-500" />
                Input Files
              </h2>
              <button
                onClick={refreshFiles}
                className="rounded p-1 text-gray-400 hover:bg-gray-100 hover:text-gray-600 dark:hover:bg-gray-700"
                aria-label="Refresh file list"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
            </div>

            {/* Dropzone */}
            <div
              onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
              onDragLeave={() => setDragOver(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              className={`cursor-pointer rounded-lg border-2 border-dashed px-4 py-5 text-center transition
                ${dragOver
                  ? "border-indigo-400 bg-indigo-50 dark:border-indigo-500 dark:bg-indigo-950/30"
                  : "border-gray-300 hover:border-indigo-300 hover:bg-gray-50 dark:border-gray-600 dark:hover:border-indigo-600 dark:hover:bg-gray-700/30"
                }`}
            >
              <UploadCloud className={`mx-auto mb-1.5 h-7 w-7 transition ${dragOver ? "text-indigo-500" : "text-gray-300 dark:text-gray-600"}`} />
              <p className="text-xs font-medium text-gray-500 dark:text-gray-400">
                Drop files here or <span className="text-indigo-600 dark:text-indigo-400">browse</span>
              </p>
              <p className="mt-0.5 text-[11px] text-gray-400 dark:text-gray-500">
                .txt · .json · .docx
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".txt,.json,.docx"
                multiple
                className="hidden"
                onChange={(e) => uploadFiles(e.target.files)}
              />
            </div>

            {/* Upload feedback */}
            {uploadMsg && (
              <p className="mt-2 flex items-start gap-1.5 rounded-lg bg-indigo-50 p-2 text-[11px] text-indigo-700 dark:bg-indigo-900/30 dark:text-indigo-300">
                <CheckCircle2 className="mt-0.5 h-3 w-3 flex-shrink-0" />
                {uploadMsg}
              </p>
            )}

            {/* Staged file list */}
            <div className="mt-3">
              {stagedFiles === null ? (
                <p className="text-xs text-gray-400">Loading…</p>
              ) : stagedFiles.count === 0 ? (
                <p className="text-center text-xs text-gray-400 dark:text-gray-500">
                  No files staged yet
                </p>
              ) : (
                <ul className="max-h-48 space-y-1.5 overflow-y-auto">
                  {stagedFiles.files.map((f) => (
                    <li
                      key={f}
                      className="flex items-center gap-2 rounded-lg bg-gray-50 px-3 py-2 text-xs text-gray-700 dark:bg-gray-700/50 dark:text-gray-300"
                    >
                      <FileText className="h-3.5 w-3.5 flex-shrink-0 text-indigo-400" />
                      <span className="truncate">{f}</span>
                    </li>
                  ))}
                </ul>
              )}
              <p className="mt-2 text-right text-[11px] text-gray-400">
                {stagedFiles?.count ?? 0} file{stagedFiles?.count !== 1 ? "s" : ""} ready
              </p>
            </div>
          </div>

          {/* ── Pipeline control card ── */}
          <div className="rounded-xl border border-gray-200 bg-white p-5 dark:border-gray-700 dark:bg-gray-800">
            <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-gray-700 dark:text-gray-300">
              <Activity className="h-4 w-4 text-indigo-500" />
              Pipeline Control
            </h2>

            {/* Run button */}
            <button
              onClick={handleAnalyze}
              disabled={isRunning || !apiOnline}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 active:scale-[.98] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isRunning ? (
                <>
                  <RefreshCw className="h-4 w-4 animate-spin" />
                  Running pipeline…
                </>
              ) : (
                <>
                  <ChevronRight className="h-4 w-4" />
                  Run Pipeline Analysis
                </>
              )}
            </button>

            {/* Stage progress tracker */}
            {(isRunning || activeStage >= 0) && (
              <div className="mt-4 space-y-1.5">
                {STAGES.map((stage, i) => {
                  const done    = activeStage > i;
                  const current = activeStage === i;
                  const Icon    = stage.icon;
                  return (
                    <div
                      key={stage.label}
                      className={`flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs transition-all
                        ${done    ? "bg-green-50 text-green-700 dark:bg-green-900/20 dark:text-green-400"
                        : current ? "bg-indigo-50 text-indigo-700 dark:bg-indigo-900/30 dark:text-indigo-300"
                                  : "text-gray-400 dark:text-gray-600"}`}
                    >
                      {done ? (
                        <CheckCircle2 className="h-3.5 w-3.5 flex-shrink-0 text-green-500" />
                      ) : current ? (
                        <RefreshCw className="h-3.5 w-3.5 flex-shrink-0 animate-spin text-indigo-500" />
                      ) : (
                        <Icon className="h-3.5 w-3.5 flex-shrink-0" />
                      )}
                      <span className={current ? "font-medium" : ""}>{stage.label}</span>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Job meta */}
            {jobStatus && (
              <div className="mt-3 space-y-1 rounded-lg bg-gray-50 p-3 text-xs dark:bg-gray-700/50">
                <div className="flex justify-between text-gray-500 dark:text-gray-400">
                  <span>Job ID</span>
                  <code className="max-w-[140px] truncate text-gray-700 dark:text-gray-300">
                    {jobStatus.job_id.slice(0, 8)}…
                  </code>
                </div>
                <div className="flex justify-between text-gray-500 dark:text-gray-400">
                  <span>Status</span>
                  <span className={
                    jobStatus.status === "complete" ? "font-medium text-green-600 dark:text-green-400"
                    : jobStatus.status === "failed"  ? "font-medium text-red-600 dark:text-red-400"
                                                     : "font-medium text-amber-600 dark:text-amber-400"
                  }>
                    {jobStatus.status}
                  </span>
                </div>
              </div>
            )}

            {/* Error */}
            {error && (
              <div className="mt-2 flex items-start gap-1.5 rounded-lg bg-red-50 p-2.5 text-xs text-red-700 dark:bg-red-900/30 dark:text-red-400">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 flex-shrink-0" />
                <span>{error}</span>
                <button onClick={() => setError(null)} className="ml-auto flex-shrink-0">
                  <X className="h-3 w-3" />
                </button>
              </div>
            )}
          </div>
        </aside>

        {/* ══ MAIN OUTPUT PANEL ══ */}
        <section className="space-y-6">

          {/* Empty state */}
          {!result && !isRunning && (
            <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-gray-300 bg-white text-center dark:border-gray-700 dark:bg-gray-800">
              <Cpu className="mb-3 h-10 w-10 text-gray-300 dark:text-gray-600" />
              <p className="text-sm font-medium text-gray-400 dark:text-gray-500">
                No analysis yet
              </p>
              <p className="mt-1 text-xs text-gray-400 dark:text-gray-600">
                Stage your feedback files and click{" "}
                <strong>Run Analysis</strong>
              </p>
            </div>
          )}

          {/* Running state */}
          {isRunning && !result && (
            <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-indigo-200 bg-indigo-50 dark:border-indigo-800 dark:bg-indigo-950/30">
              <RefreshCw className="mb-3 h-8 w-8 animate-spin text-indigo-500" />
              <p className="text-sm font-medium text-indigo-700 dark:text-indigo-300">
                Pipeline running…
              </p>
              <p className="mt-1 text-xs text-indigo-400 dark:text-indigo-500">
                Ingesting → Extracting → Embedding → Synthesising → Ranking
              </p>
            </div>
          )}

          {/* Results */}
          {result && (() => {
            const caps = result.ranked_capabilities;
            const maxCustomers = Math.max(...caps.map((c) => c.customer_count), 1);
            const topFeature   = caps[0]?.capability_name ?? "—";

            return (
              <>
                {/* Summary metric cards */}
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                  <StatCard
                    label="Items Ingested"
                    value={result.total_items_extracted}
                    sub={`from ${result.files_processed} file${result.files_processed !== 1 ? "s" : ""}`}
                  />
                  <StatCard
                    label="Capability Clusters"
                    value={result.total_clusters}
                    sub={`in ${result.processing_time_seconds.toFixed(2)}s`}
                  />
                  <StatCard
                    label="Top Requested Feature"
                    value={topFeature}
                    sub={`${caps[0]?.customer_count ?? 0} customers · ${caps[0]?.item_count ?? 0} mentions`}
                    accent
                  />
                </div>

                {/* Ranked capability cards */}
                <div>
                  <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-gray-700 dark:text-gray-300">
                    <Activity className="h-4 w-4 text-indigo-500" />
                    Ranked Feature Capabilities
                    <span className="ml-auto rounded-full bg-gray-100 px-2 py-0.5 text-[11px] font-normal text-gray-500 dark:bg-gray-700 dark:text-gray-400">
                      {caps.length} cluster{caps.length !== 1 ? "s" : ""}
                    </span>
                  </h2>

                  <div className="space-y-3">
                    {caps.map((cap, idx) => (
                      <CapabilityCard
                        key={cap.cluster_id}
                        cap={cap}
                        rank={idx + 1}
                        total={caps.length}
                        maxCustomers={maxCustomers}
                      />
                    ))}
                  </div>
                </div>
              </>
            );
          })()}
        </section>
      </main>
    </div>
  );
}
