import React from "react";
import { X, Play, Upload, Sliders, Layers, Cpu, BarChart3, Sparkles, FlaskConical, FileDown, BookOpen } from "lucide-react";
import { startTourWhenReady } from "../tours/tourRunner";
import {
  uploadValidationTour,
  imputationTour,
  featureSelectionTour,
  trainingTour,
  resultsTour,
  xaiTour,
  diceTour,
  testNewDataTour,
  reportTour,
} from "../tours/tourSteps";

const GUIDES = [
  {
    id: "upload",
    icon: Upload,
    label: "Upload & Validation Guide",
    color: "indigo",
    steps: uploadValidationTour,
    requiredSelector: '[data-tour="upload-area"]',
    description: "Learn how to upload a dataset and interpret validation results.",
  },
  {
    id: "imputation",
    icon: Sliders,
    label: "Imputation Guide",
    color: "violet",
    steps: imputationTour,
    requiredSelector: '[data-tour="imputation-section"]',
    description: "Understand how to handle missing values per-column or globally.",
  },
  {
    id: "features",
    icon: Layers,
    label: "Feature Ranking Guide",
    color: "cyan",
    steps: featureSelectionTour,
    requiredSelector: '[data-tour="feature-section"]',
    description: "Discover how to rank features and select the best predictors.",
  },
  {
    id: "training",
    icon: Cpu,
    label: "Training Guide",
    color: "emerald",
    steps: trainingTour,
    requiredSelector: '[data-tour="training-section"]',
    description: "Select models, configure balancing, and launch training.",
  },
  {
    id: "results",
    icon: BarChart3,
    label: "Results Guide",
    color: "amber",
    steps: resultsTour,
    requiredSelector: '[data-tour="results-section"]',
    description: "Read metrics, confusion matrices, and compare models.",
  },
  {
    id: "xai",
    icon: Sparkles,
    label: "XAI Guide",
    color: "rose",
    steps: xaiTour,
    requiredSelector: '[data-tour="xai-section"]',
    description: "Explore PIA, SHAP, LIME, and DiCE explainability methods.",
  },
  {
    id: "dice",
    icon: FlaskConical,
    label: "DiCE Guide",
    color: "orange",
    steps: diceTour,
    requiredSelector: '[data-tour="dice-section"]',
    description: "Generate counterfactual 'what-if' explanations with DiCE.",
  },
  {
    id: "predict",
    icon: Play,
    label: "Test New Data Guide",
    color: "teal",
    steps: testNewDataTour,
    requiredSelector: '[data-tour="prediction-section"]',
    description: "Predict on new samples using a saved model.",
  },
  {
    id: "report",
    icon: FileDown,
    label: "Export Report Guide",
    color: "slate",
    steps: reportTour,
    requiredSelector: '[data-tour="export-report"]',
    description: "Export a full workflow report as a PDF.",
  },
];

const COLOR_CLASSES = {
  indigo: { bg: "bg-indigo-50", border: "border-indigo-200", icon: "text-indigo-600 bg-indigo-100", btn: "bg-indigo-600 hover:bg-indigo-700 shadow-indigo-200", text: "text-indigo-700" },
  violet: { bg: "bg-violet-50", border: "border-violet-200", icon: "text-violet-600 bg-violet-100", btn: "bg-violet-600 hover:bg-violet-700 shadow-violet-200", text: "text-violet-700" },
  cyan:   { bg: "bg-cyan-50",   border: "border-cyan-200",   icon: "text-cyan-600 bg-cyan-100",     btn: "bg-cyan-600 hover:bg-cyan-700 shadow-cyan-200",     text: "text-cyan-700" },
  emerald:{ bg: "bg-emerald-50",border: "border-emerald-200",icon: "text-emerald-600 bg-emerald-100",btn: "bg-emerald-600 hover:bg-emerald-700 shadow-emerald-200",text: "text-emerald-700"},
  amber:  { bg: "bg-amber-50",  border: "border-amber-200",  icon: "text-amber-600 bg-amber-100",   btn: "bg-amber-600 hover:bg-amber-700 shadow-amber-200",   text: "text-amber-700" },
  rose:   { bg: "bg-rose-50",   border: "border-rose-200",   icon: "text-rose-600 bg-rose-100",     btn: "bg-rose-600 hover:bg-rose-700 shadow-rose-200",     text: "text-rose-700" },
  orange: { bg: "bg-orange-50", border: "border-orange-200", icon: "text-orange-600 bg-orange-100", btn: "bg-orange-600 hover:bg-orange-700 shadow-orange-200", text: "text-orange-700" },
  teal:   { bg: "bg-teal-50",   border: "border-teal-200",   icon: "text-teal-600 bg-teal-100",     btn: "bg-teal-600 hover:bg-teal-700 shadow-teal-200",     text: "text-teal-700" },
  slate:  { bg: "bg-slate-50",  border: "border-slate-200",  icon: "text-slate-600 bg-slate-100",   btn: "bg-slate-700 hover:bg-slate-800 shadow-slate-200",   text: "text-slate-700" },
};

export default function GuidelinesModal({ onClose, onStartFullDemo, demoLoading }) {
  const handleGuide = (guide) => {
    onClose();
    setTimeout(() => {
      startTourWhenReady(guide.steps, {}, guide.requiredSelector, 10000);
    }, 300);
  };

  return (
    <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-[200] flex items-center justify-center p-4 animate-in fade-in duration-200">
      <div className="bg-white rounded-3xl shadow-2xl w-full max-w-3xl max-h-[90vh] overflow-hidden flex flex-col animate-in zoom-in-95 duration-300">

        {/* Header */}
        <div className="flex items-center justify-between px-7 py-5 border-b border-slate-100 bg-gradient-to-r from-indigo-600 to-violet-600">
          <div className="flex items-center gap-3">
            <div className="bg-white/20 p-2 rounded-xl">
              <BookOpen className="w-5 h-5 text-white" />
            </div>
            <div>
              <h2 className="text-xl font-black text-white tracking-tight">ApherAI Guidelines</h2>
              <p className="text-indigo-100 text-sm">Interactive guides for every workflow step</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-2 rounded-xl bg-white/10 hover:bg-white/20 transition-colors text-white"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Full Demo Banner */}
        <div className="px-7 py-5 bg-gradient-to-r from-indigo-50 to-violet-50 border-b border-indigo-100">
          <div className="flex items-center justify-between gap-4 flex-wrap">
            <div>
              <div className="text-base font-black text-slate-800">Start Full Demo Tour</div>
              <div className="text-sm text-slate-500 mt-0.5">
                Loads a built-in demo dataset and walks you through the entire workflow — from upload to counterfactual explanations.
              </div>
            </div>
            <button
              onClick={onStartFullDemo}
              disabled={demoLoading}
              className="flex items-center gap-2 px-6 py-3 rounded-2xl bg-indigo-600 hover:bg-indigo-700 text-white font-black text-sm shadow-lg shadow-indigo-200 hover:-translate-y-0.5 transition-all disabled:opacity-60 disabled:cursor-not-allowed shrink-0"
            >
              {demoLoading ? (
                <>
                  <svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4l3-3-3-3v4a8 8 0 100 16v-4l-3 3 3 3v-4a8 8 0 01-8-8z" />
                  </svg>
                  Loading Demo…
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" />
                  Start Full Demo Tour
                </>
              )}
            </button>
          </div>
        </div>

        {/* Guide Cards */}
        <div className="overflow-y-auto flex-1 p-7">
          <div className="text-xs font-black uppercase tracking-widest text-slate-400 mb-4">
            Page-Level Guides — click any guide to start it on the current page
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {GUIDES.map((guide) => {
              const Icon = guide.icon;
              const c = COLOR_CLASSES[guide.color];
              return (
                <button
                  key={guide.id}
                  onClick={() => handleGuide(guide)}
                  className={`flex items-start gap-3 p-4 rounded-2xl border ${c.bg} ${c.border} hover:shadow-md transition-all text-left hover:-translate-y-0.5 active:scale-95`}
                >
                  <div className={`p-2 rounded-xl ${c.icon} shrink-0 mt-0.5`}>
                    <Icon className="w-4 h-4" />
                  </div>
                  <div>
                    <div className={`text-sm font-black ${c.text}`}>{guide.label}</div>
                    <div className="text-xs text-slate-500 mt-0.5 leading-relaxed">{guide.description}</div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Footer */}
        <div className="px-7 py-4 border-t border-slate-100 bg-slate-50 flex items-center justify-between">
          <div className="text-xs text-slate-400">
            Tours skip missing elements automatically — safe to run at any step.
          </div>
          <button onClick={onClose} className="px-5 py-2 rounded-xl bg-slate-200 hover:bg-slate-300 text-slate-700 text-sm font-bold transition-colors">
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
