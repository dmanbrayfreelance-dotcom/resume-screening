import React, { useEffect, useState } from "react";
import { fetchExperimentResults, ExperimentResultsResponse } from "../api/client";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
} from "recharts";
import { FlaskConical, RefreshCw, ShieldCheck, Cpu, Clock, AlertCircle } from "lucide-react";

const formatMeanStd = (metric: any, decimals = 4): string => {
  if (!metric || metric.mean === undefined || metric.mean === null) return "—";
  const meanStr = Number(metric.mean).toFixed(decimals);
  if (metric.std === undefined || metric.std === null) return meanStr;
  return `${meanStr} ± ${Number(metric.std).toFixed(decimals)}`;
};

export const ResultsPanel: React.FC = () => {
  const [data, setData] = useState<ExperimentResultsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadResults = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchExperimentResults();
      setData(res);
    } catch (err: any) {
      setError(err.response?.data?.detail || "Could not load experiment results from API.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadResults();
  }, []);

  if (loading) {
    return (
      <div className="p-12 text-center text-slate-400 text-xs bg-[#F7F7F7] rounded-2xl border border-dashed border-slate-200">
        Loading experimental artifacts from backend (`results/*.json`)…
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="p-6 bg-rose-50 border border-rose-200 rounded-2xl text-xs text-rose-700 flex items-center justify-between">
        <span className="flex items-center space-x-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error || "No experimental artifacts found."}</span>
        </span>
        <button onClick={loadResults} className="px-3 py-1.5 rounded-lg bg-white border border-rose-300 font-semibold">
          Retry
        </button>
      </div>
    );
  }

  const comparisonRows: Array<{
    name: string;
    agg: Record<string, any>;
    tag: string;
  }> = [];

  if (data.baselines?.models) {
    Object.entries(data.baselines.models).forEach(([name, entry]: [string, any]) => {
      comparisonRows.push({
        name,
        agg: entry.aggregated || {},
        tag: "Baseline",
      });
    });
  }
  if (data.multiview?.aggregated) {
    comparisonRows.push({
      name: "multiview_full",
      agg: data.multiview.aggregated,
      tag: "Reproduced IEEE",
    });
  }

  const chartData = comparisonRows.map((row) => ({
    name: row.name,
    MAP: Number((row.agg.map?.mean ?? 0).toFixed(4)),
    "nDCG@10": Number((row.agg.ndcg_10?.mean ?? 0).toFixed(4)),
    F1: Number((row.agg.f1?.mean ?? 0).toFixed(4)),
  }));

  const ablationEntries = data.ablation?.variants
    ? Object.entries(data.ablation.variants)
    : [];

  const latencyEntries = data.latency?.backends
    ? Object.entries(data.latency.backends)
    : [];

  const fairnessEval = data.enhancements?.fairness_redaction;
  const claimEval = data.enhancements?.claim_verification;

  return (
    <div className="space-y-6">
      {/* Header & Active Backend */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-slate-900 flex items-center space-x-2">
            <FlaskConical className="w-5 h-5 text-[#EF8A62]" />
            <span>Measured Experiment Results (Live from results/*.json)</span>
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            {data.baselines?.protocol || "5-fold GroupKFold by jd_id"} ·{" "}
            {data.baselines?.dataset || "Generated evaluation benchmark"}
          </p>
        </div>

        <div className="flex items-center space-x-2">
          <div className="text-[11px] px-3 py-1.5 rounded-xl bg-slate-100 border border-slate-200 font-mono text-slate-700 flex items-center space-x-1.5">
            <Cpu className="w-3.5 h-3.5 text-[#67A9CF]" />
            <span>
              backend: <strong>{data.active_models.embedding_backend}</strong> ({data.active_models.embedding_source})
            </span>
          </div>
          <button
            onClick={loadResults}
            className="inline-flex items-center space-x-1 text-xs font-semibold px-3 py-1.5 rounded-xl bg-[#F7F7F7] hover:bg-slate-100 border border-slate-200 text-slate-700 transition"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Reload</span>
          </button>
        </div>
      </div>

      {/* Model Comparison Table */}
      <div className="space-y-3">
        <h3 className="text-sm font-bold text-slate-900">1. Baselines vs Reproduced Multiview Model</h3>
        {comparisonRows.length === 0 ? (
          <div className="p-6 text-xs text-slate-400 bg-[#F7F7F7] rounded-xl border border-dashed border-slate-200">
            Run `experiments/run_baselines.py` and `experiments/train_multiview.py` to populate `results/baselines.json` and `results/multiview.json`.
          </div>
        ) : (
          <div className="overflow-x-auto rounded-2xl border border-slate-200/80 shadow-sm">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="bg-[#F7F7F7] border-b border-slate-200 text-[10px] font-bold text-slate-500 uppercase tracking-wider">
                  <th className="py-3 px-4">Method</th>
                  <th className="py-3 px-4">Type</th>
                  <th className="py-3 px-4">MAP</th>
                  <th className="py-3 px-4">nDCG@10</th>
                  <th className="py-3 px-4">P@1</th>
                  <th className="py-3 px-4">P@3</th>
                  <th className="py-3 px-4">P@5</th>
                  <th className="py-3 px-4">F1 (thr tuned)</th>
                  <th className="py-3 px-4">Accuracy</th>
                </tr>
              </thead>
              <tbody className="bg-white divide-y divide-slate-100 font-mono">
                {comparisonRows.map((row) => (
                  <tr key={row.name} className={row.tag === "Reproduced IEEE" ? "bg-[#EF8A62]/5" : ""}>
                    <td className="py-3 px-4 font-sans font-bold text-slate-900">{row.name}</td>
                    <td className="py-3 px-4 font-sans">
                      <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${
                        row.tag === "Reproduced IEEE"
                          ? "bg-[#EF8A62]/10 text-[#c8603a] border-[#EF8A62]/30"
                          : "bg-slate-100 text-slate-600 border-slate-200"
                      }`}>
                        {row.tag}
                      </span>
                    </td>
                    <td className="py-3 px-4">{formatMeanStd(row.agg.map)}</td>
                    <td className="py-3 px-4">{formatMeanStd(row.agg.ndcg_10)}</td>
                    <td className="py-3 px-4">{formatMeanStd(row.agg.p_at_1)}</td>
                    <td className="py-3 px-4">{formatMeanStd(row.agg.p_at_3)}</td>
                    <td className="py-3 px-4">{formatMeanStd(row.agg.p_at_5)}</td>
                    <td className="py-3 px-4">{formatMeanStd(row.agg.f1)}</td>
                    <td className="py-3 px-4">{formatMeanStd(row.agg.accuracy)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Bar Chart */}
      {chartData.length > 0 && (
        <div className="bg-[#F7F7F7] border border-slate-200 rounded-2xl p-5 space-y-2">
          <div className="text-xs font-bold text-slate-700">Ranking &amp; Screening Metrics Across Backends</div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#334155" }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="MAP" fill="#EF8A62" radius={[4, 4, 0, 0]} />
                <Bar dataKey="nDCG@10" fill="#67A9CF" radius={[4, 4, 0, 0]} />
                <Bar dataKey="F1" fill="#475569" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Ablation Study */}
      <div className="space-y-3">
        <h3 className="text-sm font-bold text-slate-900">2. Multiview Ablation Study (`results/ablation.json`)</h3>
        {ablationEntries.length === 0 ? (
          <div className="p-4 text-xs text-slate-400 bg-[#F7F7F7] rounded-xl border border-dashed border-slate-200">
            No ablation data loaded.
          </div>
        ) : (
          <div className="overflow-x-auto rounded-2xl border border-slate-200/80 shadow-sm">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="bg-[#F7F7F7] border-b border-slate-200 text-[10px] font-bold text-slate-500 uppercase tracking-wider">
                  <th className="py-3 px-4">Variant</th>
                  <th className="py-3 px-4">MAP</th>
                  <th className="py-3 px-4">nDCG@10</th>
                  <th className="py-3 px-4">P@1</th>
                  <th className="py-3 px-4">F1</th>
                  <th className="py-3 px-4">Accuracy</th>
                </tr>
              </thead>
              <tbody className="bg-white divide-y divide-slate-100 font-mono">
                {ablationEntries.map(([variant, payload]: [string, any]) => {
                  const agg = payload.aggregated || {};
                  return (
                    <tr key={variant}>
                      <td className="py-3 px-4 font-sans font-bold text-slate-900">{variant}</td>
                      <td className="py-3 px-4">{formatMeanStd(agg.map)}</td>
                      <td className="py-3 px-4">{formatMeanStd(agg.ndcg_10)}</td>
                      <td className="py-3 px-4">{formatMeanStd(agg.p_at_1)}</td>
                      <td className="py-3 px-4">{formatMeanStd(agg.f1)}</td>
                      <td className="py-3 px-4">{formatMeanStd(agg.accuracy)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Enhancements & Latency Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Enhancements */}
        <div className="bg-white border border-slate-200/80 rounded-2xl p-5 space-y-4 shadow-sm">
          <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
            <ShieldCheck className="w-4 h-4 text-[#67A9CF]" />
            <span>3. Enhancements Verification (`results/enhancements.json`)</span>
          </h3>
          {!data.enhancements ? (
            <p className="text-xs text-slate-400">Run `experiments/eval_enhancements.py` to generate `results/enhancements.json`.</p>
          ) : (
            <div className="space-y-4 text-xs">
              {fairnessEval && (
                <div className="p-3.5 rounded-xl bg-[#67A9CF]/5 border border-[#67A9CF]/25 space-y-1.5">
                  <div className="font-bold text-[#3f7fa0]">PII &amp; Proxy Redaction MAP Invariance ({fairnessEval.backend})</div>
                  <div className="font-mono text-[11px] text-slate-700 grid grid-cols-2 gap-2">
                    <span>MAP before: {Number(fairnessEval.before_redaction?.map ?? 0).toFixed(4)}</span>
                    <span>MAP after: {Number(fairnessEval.after_redaction?.map ?? 0).toFixed(4)}</span>
                    <span>Max |Δ|: {Number(fairnessEval.max_abs_delta ?? 0).toFixed(6)}</span>
                    <span>Status: {fairnessEval.invariance_passed ? "PASSED" : "CHANGED"}</span>
                  </div>
                </div>
              )}
              {claimEval && (
                <div className="p-3.5 rounded-xl bg-[#EF8A62]/5 border border-[#EF8A62]/25 space-y-1.5">
                  <div className="font-bold text-[#c8603a]">
                    Synthetic Cross-Modal Claim Verification ({claimEval.sample_count} transcripts)
                  </div>
                  <div className="font-mono text-[11px] text-slate-700 grid grid-cols-2 gap-2">
                    <span>Precision: {Number(claimEval.precision ?? 0).toFixed(4)}</span>
                    <span>Recall: {Number(claimEval.recall ?? 0).toFixed(4)}</span>
                    <span>F1: {Number(claimEval.f1 ?? 0).toFixed(4)}</span>
                    <span>Accuracy: {Number(claimEval.accuracy ?? 0).toFixed(4)}</span>
                    <span>Clean Credibility: {Number(claimEval.mean_credibility_clean ?? 0).toFixed(1)}%</span>
                    <span>Flagged Credibility: {Number(claimEval.mean_credibility_flagged ?? 0).toFixed(1)}%</span>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Latency */}
        <div className="bg-white border border-slate-200/80 rounded-2xl p-5 space-y-4 shadow-sm">
          <h3 className="text-sm font-bold text-slate-900 flex items-center space-x-2">
            <Clock className="w-4 h-4 text-[#EF8A62]" />
            <span>4. End-to-End Inference Latency (`results/latency.json`)</span>
          </h3>
          {latencyEntries.length === 0 ? (
            <p className="text-xs text-slate-400">Run `experiments/benchmark_latency.py` to populate `results/latency.json`.</p>
          ) : (
            <div className="overflow-x-auto rounded-xl border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="bg-[#F7F7F7] border-b border-slate-200 text-[10px] font-bold text-slate-500 uppercase tracking-wider">
                    <th className="py-2.5 px-3">Backend</th>
                    <th className="py-2.5 px-3">Sec / Resume</th>
                    <th className="py-2.5 px-3">Peak Mem (MB)</th>
                    <th className="py-2.5 px-3">Device</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono">
                  {latencyEntries.map(([backend, info]: [string, any]) => (
                    <tr key={backend}>
                      <td className="py-2.5 px-3 font-sans font-bold text-slate-800">{backend}</td>
                      <td className="py-2.5 px-3">
                        {info.sec_per_resume !== undefined && info.sec_per_resume !== null
                          ? Number(info.sec_per_resume).toFixed(4)
                          : "—"}
                      </td>
                      <td className="py-2.5 px-3">
                        {info.peak_memory_mb !== undefined && info.peak_memory_mb !== null
                          ? Number(info.peak_memory_mb).toFixed(2)
                          : "—"}
                      </td>
                      <td className="py-2.5 px-3 font-sans">{info.device || data.latency?.device || "cpu"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
