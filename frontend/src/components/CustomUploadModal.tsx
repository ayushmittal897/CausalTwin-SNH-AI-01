import React, { useState } from "react";
import { Upload, X } from "lucide-react";

interface Props {
  open: boolean;
  onClose: () => void;
  onSubmit: (formData: FormData) => Promise<void>;
}

export const CustomUploadModal: React.FC<Props> = ({ open, onClose, onSubmit }) => {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("Custom Telemetry System");
  const [targetVar, setTargetVar] = useState("");
  const [threshold, setThreshold] = useState("100");
  const [direction, setDirection] = useState<"below" | "above">("below");
  const [nonActionable, setNonActionable] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setError("Please select a CSV file (at least 30 rows and 3 numeric columns).");
      return;
    }
    if (!targetVar.trim()) {
      setError("Please enter the exact target column name from your CSV.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("name", name);
      fd.append("target_variable", targetVar.trim());
      fd.append("target_threshold", threshold);
      fd.append("target_direction", direction);
      fd.append("non_actionable", nonActionable);
      await onSubmit(fd);
      onClose();
    } catch (err: any) {
      setError(err?.message || "Upload failed");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-xl border border-slate-700 bg-slate-900 p-5 shadow-2xl">
        <div className="mb-4 flex items-center justify-between">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Upload className="h-4 w-4 text-cyan-400" />
            Ingest Custom Multivariate CSV
          </h3>
          <button onClick={onClose} className="text-slate-400 hover:text-slate-200">
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3 text-xs">
          <div>
            <label className="mb-1 block text-slate-300">CSV File (timestamp optional, &gt;=30 rows)</label>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-slate-200"
            />
          </div>
          <div>
            <label className="mb-1 block text-slate-300">Scenario Name</label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
            />
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="mb-1 block text-slate-300">Target Column</label>
              <input
                type="text"
                placeholder="e.g. latency_ms"
                value={targetVar}
                onChange={(e) => setTargetVar(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-slate-300">Target Threshold</label>
              <input
                type="number"
                step="any"
                value={threshold}
                onChange={(e) => setThreshold(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
              />
            </div>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="mb-1 block text-slate-300">Safe Direction</label>
              <select
                value={direction}
                onChange={(e) => setDirection(e.target.value as "below" | "above")}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
              >
                <option value="below">Keep Below (&lt;=)</option>
                <option value="above">Keep Above (&gt;=)</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-slate-300">Non-Actionable Cols</label>
              <input
                type="text"
                placeholder="comma-separated"
                value={nonActionable}
                onChange={(e) => setNonActionable(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100"
              />
            </div>
          </div>

          {error && <div className="rounded-lg bg-rose-500/15 p-2 text-rose-300">{error}</div>}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-700 px-3 py-1.5 text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="rounded-lg bg-cyan-500 px-4 py-1.5 font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
            >
              {submitting ? "Discovering..." : "Run CausalTwin"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
