import React, { useEffect, useMemo, useRef,useState } from "react";
import axios from "axios";
import { toPng } from "html-to-image";
import {
  Upload,
  Activity,
  ArrowRight,
  Download,
  Eye,
  RefreshCw,
  X,
  Table,
  Sparkles,
  Brain,
  BarChart3,
  CheckCircle2,
  BookOpen,
  HelpCircle,
  ArrowLeft,
} from "lucide-react";
import GuidelinesModal from "./components/GuidelinesModal";
import { startTourWhenReady } from "./tours/tourRunner";
import { uploadValidationTour } from "./tours/tourSteps";
import * as XLSX from "xlsx";

function HelpTooltip({ text }) {
  return (
    <span className="relative group inline-flex items-center">
      <HelpCircle className="w-3.5 h-3.5 text-slate-400 hover:text-indigo-500 cursor-help ml-1 transition-colors" />
      <span className="pointer-events-none absolute left-1/2 -translate-x-1/2 bottom-6 w-56 bg-slate-800 text-white text-xs rounded-xl px-3 py-2 shadow-xl opacity-0 group-hover:opacity-100 transition-opacity z-[300] leading-relaxed whitespace-normal">
        {text}
        <span className="absolute left-1/2 -translate-x-1/2 top-full w-0 h-0 border-l-4 border-r-4 border-t-4 border-transparent border-t-slate-800" />
      </span>
    </span>
  );
}
const MODEL_GROUPS = {
  "Linear & Distance-Based": [
    "Logistic Regression",
    "KNN",
    "SVM"
  ],
  "Tree & Ensemble": [
    "Decision Tree",
    "Random Forest",
    "AdaBoost"
  ],
  "Boosting": [
    "XGBoost",
    "CatBoost",
    "LightGBM"
  ],
  "Probabilistic & Neural": [
    "Naive Bayes",
    "Neural Network"
  ]
};

const ALL_MODELS = Object.values(MODEL_GROUPS).flat();
function App() {
  // ── API base URL (Vite proxy keeps requests same-origin in dev) ──
  const API = import.meta.env.VITE_API_URL || "/api";
  axios.defaults.timeout = 24 * 60 * 60 * 1000; // 24 hours

  // =================================================================
  // SECTION 1 — MODEL SELECTION STATES
  // =================================================================
  const [selectedModels, setSelectedModels] = useState([...ALL_MODELS]);

  // =================================================================
  // SECTION 2 — FEATURE SELECTION STATES
  // =================================================================

  // Basic
  const [useFeatureSelection, setUseFeatureSelection] = useState(false);
  const [featureMethod, setFeatureMethod] = useState("anova");
  const [numFeatures, setNumFeatures] = useState(10);

  // Initial ranking analysis
  const [featureAnalysis, setFeatureAnalysis] = useState(null);
  const [isAnalyzingFeatures, setIsAnalyzingFeatures] = useState(false);
  const [featureDisplayLimit, setFeatureDisplayLimit] = useState(25);

  // Strategy: general (one set for all) | advanced (per-model)
  const [featureStrategy, setFeatureStrategy] = useState("general");

  // Mode: auto | manual
  const [featureMode, setFeatureMode] = useState("auto");

  // Auto-K metric (user choice)
  const [autoKMetric, setAutoKMetric] = useState("f1");
  // f1 | accuracy | precision | recall

  // Auto-K speed mode (only for advanced)
  const [useHybridSpeed, setUseHybridSpeed] = useState(true);

  // =========================================================
  // AUTO-K RESULTS (General mode — single result)
  // =========================================================
  const [autoKGeneralResult, setAutoKGeneralResult] = useState(null);
  const [isRunningAutoKGeneral, setIsRunningAutoKGeneral] = useState(false);

  // =========================================================
  // AUTO-K RESULTS (Per-Model mode — results per model)
  // =========================================================
  const [autoKPerModelResult, setAutoKPerModelResult] = useState(null);
  const [isRunningAutoKPerModel, setIsRunningAutoKPerModel] = useState(false);
  const [autoKAbortController, setAutoKAbortController] = useState(null);

  // =========================================================
  // SELECTED FEATURES — Two storage modes
  // =========================================================

  // Used in General mode — same features for all models
  const [selectedFeatureNames, setSelectedFeatureNames] = useState([]);

  // Used in Advanced mode — different features per model
  // Format: { "Random Forest": ["feat1", "feat2"], "XGBoost": [...] }
  const [selectedFeaturesPerModel, setSelectedFeaturesPerModel] = useState({});

  // Manual selection helpers
  const [topXFeatures, setTopXFeatures] = useState(10);

// =========================================================
// MANUAL FEATURE PICKER MODAL
// =========================================================
const [manualPickerOpen, setManualPickerOpen] = useState(false);
const [manualPickerModel, setManualPickerModel] = useState(""); // for advanced mode
const [manualPickerSelected, setManualPickerSelected] = useState([]); // local picker state
const [manualPickerTopX, setManualPickerTopX] = useState(10);

// "Apply to Others" feature
const [applyToOthersTargets, setApplyToOthersTargets] = useState([]);


  // =================================================================
  // SECTION 3 — MODEL SELECTION HANDLERS
  // =================================================================
  const toggleModel = (modelName) => {
    setSelectedModels((prev) =>
      prev.includes(modelName)
        ? prev.filter((m) => m !== modelName)
        : [...prev, modelName]
    );
  };
  
  
  useEffect(() => {
    return () => {
      if (optimizationTimerRef.current) {
        clearInterval(optimizationTimerRef.current);
      }
    };
  }, []);
  const [optimizingModelName, setOptimizingModelName] = useState("");
  const [optimizationSelectedModel, setOptimizationSelectedModel] = useState("");
  const [optimizationElapsedSec, setOptimizationElapsedSec] = useState(0);
  const [optimizationProgressText, setOptimizationProgressText] = useState("");
  const optimizationTimerRef = useRef(null);
  const [optimizationAbortController, setOptimizationAbortController] = useState(null);
  // default | auto

  const [optimizationMethod, setOptimizationMethod] = useState("grid");
  // grid | random

  const [optimizationMetric, setOptimizationMetric] = useState("f1");

  

  const [optimizationLevel, setOptimizationLevel] = useState("fast");
  // fast | balanced | deep

  const [randomSeed, setRandomSeed] = useState(42);
  const [numTrials, setNumTrials] = useState(10);

  
  // all | single



  const toggleGroup = (groupModels) => {
    const allSelected = groupModels.every((m) => selectedModels.includes(m));

    if (allSelected) {
      setSelectedModels((prev) => prev.filter((m) => !groupModels.includes(m)));
    } else {
      setSelectedModels((prev) => [...new Set([...prev, ...groupModels])]);
    }
  };

  const toggleAllModels = () => {
    if (selectedModels.length === ALL_MODELS.length) {
      setSelectedModels([]);
    } else {
      setSelectedModels([...ALL_MODELS]);
    }
  };

  const isGroupFullySelected = (groupModels) =>
    groupModels.every((m) => selectedModels.includes(m));
  // =================================================================
  // SECTION 4 — DATASET, UI, IMPUTATION & DOWNLOAD STATES
  // =================================================================
  // Upload + dataset
  const [file, setFile] = useState(null);
  const [columns, setColumns] = useState([]);
  const [previewData, setPreviewData] = useState([]);
  const [previewKey, setPreviewKey] = useState(0);

  // ── UI state ──────────────────────────────────────────────
  const [loading, setLoading] = useState(false);
  const [step, setStep] = useState(1); // 1 Upload, 2 Validation, 3 Imputation, 4 Target & Analysis, 5 Optimization / Training, 6 Results, 7 XAI
  const [showFullPreview, setShowFullPreview] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false); // upload drop-zone hover state

  // Imputation
  const [selectedMethods, setSelectedMethods] = useState({});
  const [globalNumericalMethod, setGlobalNumericalMethod] = useState("None");
  const [globalCategoricalMethod, setGlobalCategoricalMethod] = useState("None");
  const numericalMethods = [
    "None",
    "Mean",
    "Median",
    "XGBoost",
    "KNN Imputer",
    "Iterative Imputer",
    "Random Forest",
  ];
  const categoricalMethods = ["None", "Most Frequent", "Constant (0)"];

  const [downloadUrl, setDownloadUrl] = useState("");
  const [isDownloadingCurrentData, setIsDownloadingCurrentData] = useState(false);
  const [activeImputationAction, setActiveImputationAction] = useState("");

  // =================================================================
  // SECTION 5 — TARGET, BALANCING & TRAINING STATES
  // =================================================================
  // Feature type overrides
  const [featureTypeOverrides, setFeatureTypeOverrides] = useState({});
  const [isUpdatingTypes, setIsUpdatingTypes] = useState(false);

  // Target + label stats
  const [selectedTarget, setSelectedTarget] = useState("");
  const [labelStats, setLabelStats] = useState(null);
  const [balancedStats, setBalancedStats] = useState(null);
  const [isCheckingLabels, setIsCheckingLabels] = useState(false);

  // Balancing
  const [isBalancing, setIsBalancing] = useState(false);
  const [balanceMethod, setBalanceMethod] = useState("random_oversample");
  const [balanceStrategy, setBalanceStrategy] = useState("auto");
  const [balancingApplied, setBalancingApplied] = useState(false);

  const balancingMethods = [
    { value: "random_oversample", label: "Random Oversampling" },
    { value: "random_undersample", label: "Random Undersampling" },
    { value: "smote", label: "SMOTE (Synthetic Minority)" },
    { value: "adasyn", label: "ADASYN (Adaptive Synthetic)" },
  ];

  // Training
  const [trainingResults, setTrainingResults] = useState([]);
  const [resultsSortMetric, setResultsSortMetric] = useState("f1");
  const [isTraining, setIsTraining] = useState(false);
  
  const [trainMeta, setTrainMeta] = useState({
    used_balanced_data: false,
    balancing_info: null,
    n_classes: null,
    evaluation_mode: null,
    test_size: null,
    k_folds: null,
  });
  const [optimizationResults, setOptimizationResults] = useState([]);
  const [optimizationMeta, setOptimizationMeta] = useState(null);
  const [isOptimizing, setIsOptimizing] = useState(false);

  const [overfittingGapMetric, setOverfittingGapMetric] = useState("f1");
  const [isDownloadingOverfitting, setIsDownloadingOverfitting] = useState(false);
  // =================================================================
  // SECTION 6 — XAI STATES (PIA / SHAP / LIME / DiCE)
  // =================================================================
  const [xaiSetup, setXaiSetup] = useState(null);
  const [shapSupportedModels, setShapSupportedModels] = useState([]);
  const [isLoadingXaiSetup, setIsLoadingXaiSetup] = useState(false);

  // PIA
  const [piaModel, setPiaModel] = useState("");
  const [piaResults, setPiaResults] = useState(null);
  const [isRunningPia, setIsRunningPia] = useState(false);
  const [piaTopN, setPiaTopN] = useState(25);
  const [piaRepeats, setPiaRepeats] = useState(30);

  // SHAP
  const [shapModel, setShapModel] = useState("");
  const [shapResults, setShapResults] = useState(null);
  const [isRunningShap, setIsRunningShap] = useState(false);
  const [shapTopN, setShapTopN] = useState(25);
  const [shapSampleSize, setShapSampleSize] = useState(150);
  const [shapClassIndex, setShapClassIndex] = useState(0);

  // LIME Global class selection
  const [limeGlobalClassIndex, setLimeGlobalClassIndex] = useState(0);

  // LIME
  const [limeModel, setLimeModel] = useState("");
  const [limeSampleIndex, setLimeSampleIndex] = useState(0);
  const [limeNumFeatures, setLimeNumFeatures] = useState(10);
  const [limeResult, setLimeResult] = useState(null);
  const [isRunningLime, setIsRunningLime] = useState(false);

  // =========================================
  // LIME GLOBAL
  // =========================================
  const [limeGlobalNSamples, setLimeGlobalNSamples] = useState(300);
  const [limeGlobalTopN, setLimeGlobalTopN] = useState(20);
  const [limeGlobalResult, setLimeGlobalResult] = useState(null);
  const [isRunningLimeGlobal, setIsRunningLimeGlobal] = useState(false);

  // =========================================
  // LIME LOCAL
  // =========================================
  const [limeLocalTopN, setLimeLocalTopN] = useState(20);
  const [limeSelectedSampleIndex, setLimeSelectedSampleIndex] = useState(null);
  const [limeSelectedSampleData, setLimeSelectedSampleData] = useState(null);
  const [limeLocalResult, setLimeLocalResult] = useState(null);
  const [isRunningLimeLocal, setIsRunningLimeLocal] = useState(false);

  // =========================================
  // LIME SAMPLE PICKER MODAL
  // =========================================
  const [samplePickerOpen, setSamplePickerOpen] = useState(false);
  const [samplePickerData, setSamplePickerData] = useState(null);
  const [isLoadingSamplePicker, setIsLoadingSamplePicker] = useState(false);
  const [samplePickerSearch, setSamplePickerSearch] = useState("");
  const [samplePickerShowAll, setSamplePickerShowAll] = useState(false);

  const MIN_CORRECT_SAMPLES = 50;


  // =========================================
  // DiCE — NEW STATES
  // =========================================
  const [diceModel, setDiceModel] = useState("");
  const [diceClassNames, setDiceClassNames] = useState([]);
  const [diceFailureClassIndex, setDiceFailureClassIndex] = useState(0);
  const [diceSuccessClassIndex, setDiceSuccessClassIndex] = useState(1);

  // Feature suggestions & actionable picker
  const [diceFeatureSuggestions, setDiceFeatureSuggestions] = useState([]);
  const [diceRankingSource, setDiceRankingSource] = useState("");
  const [diceRankingSourceModel, setDiceRankingSourceModel] = useState(null);
  const [diceActionableFeatures, setDiceActionableFeatures] = useState([]);
  const [isLoadingDiceFeatures, setIsLoadingDiceFeatures] = useState(false);

  // Bounds editor
  const [diceBoundsMode, setDiceBoundsMode] = useState("auto"); // auto | manual
  const [diceFeatureBounds, setDiceFeatureBounds] = useState([]); // backend response
  const [diceManualBounds, setDiceManualBounds] = useState({}); // user edits
  const [isLoadingDiceBounds, setIsLoadingDiceBounds] = useState(false);
  const [diceBoundsModalOpen, setDiceBoundsModalOpen] = useState(false);

  // Failing samples picker
  const [dicePickerOpen, setDicePickerOpen] = useState(false);
  const [dicePickerData, setDicePickerData] = useState(null);
  const [isLoadingDicePicker, setIsLoadingDicePicker] = useState(false);
  const [dicePickerSearch, setDicePickerSearch] = useState("");
  const [diceSelectedSampleIndex, setDiceSelectedSampleIndex] = useState(null);
  const [diceSelectedSampleData, setDiceSelectedSampleData] = useState(null);

  // Run config
  const [diceNumCounterfactuals, setDiceNumCounterfactuals] = useState(4);
  const [diceTargetClassIndex, setDiceTargetClassIndex] = useState(1);
  const [diceRankingStrategy, setDiceRankingStrategy] = useState("minimum_changes");

  // Results
  const [diceResult, setDiceResult] = useState(null);
  const [isRunningDice, setIsRunningDice] = useState(false);
  const [diceSelectedOptionIdx, setDiceSelectedOptionIdx] = useState(0);


  // =================================================================
  // SECTION 7 — PREDICTION STATES
  // =================================================================
  // Prediction / Test New Data
  const [predictionSchema, setPredictionSchema] = useState(null);
  const [isLoadingPredictionSchema, setIsLoadingPredictionSchema] = useState(false);
  const [predictionModel, setPredictionModel] = useState("");
  const [predictionMode, setPredictionMode] = useState("manual"); // manual | csv
  const [manualPredictionInput, setManualPredictionInput] = useState({});
  const [predictionCsvFile, setPredictionCsvFile] = useState(null);
  const [predictionCsvRows, setPredictionCsvRows] = useState([]);
  const [predictionCsvPreview, setPredictionCsvPreview] = useState([]);
  const [predictionResult, setPredictionResult] = useState(null);
  const [predictionErrorMessage, setPredictionErrorMessage] = useState("");
  const [isPredicting, setIsPredicting] = useState(false);
  const [resultsSubView, setResultsSubView] = useState("results");

  // =================================================================
  // WORKFLOW REVIEW STATES
  // =================================================================
  const [workflowHistory, setWorkflowHistory] = useState([]);
  const [loadingWorkflowHistory, setLoadingWorkflowHistory] = useState(false);
  const [loadingReport, setLoadingReport] = useState(false);
  const [workflowReportMetric, setWorkflowReportMetric] = useState("f1");
  const [workflowConfusionCount, setWorkflowConfusionCount] = useState(3);

  // =================================================================
  // SECTION — GUIDELINES / TOUR STATE
  // =================================================================
  const [guidelinesOpen, setGuidelinesOpen] = useState(false);
  const [demoLoading, setDemoLoading] = useState(false);


  // =================================================================
  // SECTION 8 — DERIVED DATA (useMemo / computed values)
  // =================================================================
  // Target candidates
  const targetCandidates = useMemo(
    () =>
      columns.filter((c) => {
        const uniqueCount = Number(c.unique_count);
        const finalType = c.type || c.selected_type;
        const nullCount = Number(c.null_count || 0);

        return (
          finalType === "categorical" &&
          uniqueCount >= 2 &&
          uniqueCount <= 15 &&
          nullCount === 0
        );
      }),
    [columns]
  );

  const isTargetPerfectlyBalanced = useMemo(() => {
    const labels = labelStats?.labels || [];
    if (!labels.length) return false;

    const counts = labels
      .map((item) => Number(item.count))
      .filter((count) => Number.isFinite(count));

    if (counts.length !== labels.length || counts.length < 2) return false;
    return counts.every((count) => count === counts[0]);
  }, [labelStats]);

  // =================================================================
  // SECTION 9 — UTILITY HELPERS (formatting, URL normalization)
  // =================================================================
  const formatPercent = (x) => {
    if (x === null || x === undefined) return "N/A";
    const n = Number(x);
    if (Number.isNaN(n)) return "N/A";
    return `${(n * 100).toFixed(1)}%`;
  };

  const formatNum = (x, digits = 4) => {
    if (x === null || x === undefined) return "N/A";
    const n = Number(x);
    if (Number.isNaN(n)) return "N/A";
    return n.toFixed(digits);
  };

  const buildBars = (stats) => {
    if (!stats?.labels || stats.labels.length === 0) return [];
    const maxCount = Math.max(...stats.labels.map((l) => l.count));
    return stats.labels.map((l) => ({
      ...l,
      widthPct: maxCount === 0 ? 0 : Math.round((l.count / maxCount) * 100),
    }));
  };

  // Convert UI label to backend method key
  const toBackendMethod = (uiValue) =>
    uiValue
      .toLowerCase()
      .replace(/\s+/g, "_")
      .replace(/\(0\)/g, "0");

  const getBackendOrigin = () => {
    const apiUrl = import.meta.env.VITE_API_URL;

    if (apiUrl && apiUrl.startsWith("http")) {
      return apiUrl.replace(/\/api\/?$/, "");
    }

    return "http://127.0.0.1:8000";
  };

  const normalizeMediaUrl = (url) => {
    if (!url) return "";

    if (url.startsWith("http://") || url.startsWith("https://")) {
      return url;
    }

    const backendOrigin = getBackendOrigin();

    if (url.startsWith("/media/")) {
      return `${backendOrigin}${url}`;
    }

    return url;
  };

  const normalizeDownloadUrl = normalizeMediaUrl;

  const splitValidationMessages = (messages = []) => {
    const suggestions = [];
    const warnings = [];

    messages.forEach((message) => {
      const text = String(message || "").trim();
      if (!text) return;

      if (/many unique categories|harder to interpret|interpretability/i.test(text)) {
        suggestions.push(text);
      } else {
        warnings.push(text);
      }
    });

    return { suggestions, warnings };
  };

  const getCompactEncodingPreview = (categories = []) => {
    if (categories.length <= 9) {
      return categories.map((cat, idx) => ({ cat, idx, type: "category" }));
    }

    return [
      ...categories.slice(0, 7).map((cat, idx) => ({ cat, idx, type: "category" })),
      { type: "ellipsis", hiddenCount: categories.length - 8 },
      { cat: categories[categories.length - 1], idx: categories.length - 1, type: "category" },
    ];
  };

  const triggerFileDownload = (url, filename = "") => {
    const finalUrl = normalizeDownloadUrl(url);
    if (!finalUrl) return false;

    const link = document.createElement("a");
    link.href = finalUrl;
    link.download = filename;
    link.style.display = "none";

    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);

    return true;
  };

  // Auto label stats when target changes
  useEffect(() => {
    const run = async () => {
      if (!selectedTarget) {
        setLabelStats(null);
        setBalancedStats(null);
        setBalancingApplied(false);
        return;
      }

      setIsCheckingLabels(true);
      try {
        const res = await axios.post(`${API}/label-stats/`, {
          target: selectedTarget,
        });
        setLabelStats(res.data);

        
        // setBalancedStats(null);
        // setBalancingApplied(false);
      } catch (err) {
        console.error("label-stats error:", err);
        setLabelStats(null);
        setBalancedStats(null);
        setBalancingApplied(false);
        alert(
          "Label stats failed: " + (err.response?.data?.error || err.message)
        );
      } finally {
        setIsCheckingLabels(false);
      }
    };

    if (selectedTarget && step >= 4) run();
  }, [selectedTarget]);
  useEffect(() => {
    if (selectedModels.length === 0) {
      setOptimizationSelectedModel("");
      return;
    }

    if (!selectedModels.includes(optimizationSelectedModel)) {
      setOptimizationSelectedModel(selectedModels[0]);
    }
  }, [selectedModels, optimizationSelectedModel]);

  const predictionModels = predictionSchema?.available_models || [];

  const selectedPredictionArtifact = useMemo(() => {
    return predictionModels.find((m) => m.model_name === predictionModel) || null;
  }, [predictionModels, predictionModel]);

  const predictionFeatureSchema = useMemo(() => {
    if (!selectedPredictionArtifact?.raw_feature_schema) return [];
    return Object.values(selectedPredictionArtifact.raw_feature_schema);
  }, [selectedPredictionArtifact]);

  useEffect(() => {
    if (!selectedPredictionArtifact) return;

    const initial = {};
    Object.values(selectedPredictionArtifact.raw_feature_schema || {}).forEach((feature) => {
      initial[feature.name] = "";
    });

    setManualPredictionInput(initial);
    setPredictionResult(null);
  }, [predictionModel, predictionSchema]);



  // =================================================================
  // SECTION 10 — CSV PARSING HELPERS
  // =================================================================
  const parseCsvLine = (line) => {
    const result = [];
    let current = "";
    let insideQuotes = false;

    for (let i = 0; i < line.length; i++) {
      const char = line[i];

      if (char === '"' && line[i + 1] === '"') {
        current += '"';
        i++;
      } else if (char === '"') {
        insideQuotes = !insideQuotes;
      } else if (char === "," && !insideQuotes) {
        result.push(current.trim());
        current = "";
      } else {
        current += char;
      }
    }

    result.push(current.trim());
    return result;
  };

  const parseCsvText = (text) => {
    const lines = text
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean);

    if (lines.length < 2) return [];

    const headers = parseCsvLine(lines[0]).map((h) => h.trim());

    return lines.slice(1).map((line) => {
      const values = parseCsvLine(line);
      const row = {};

      headers.forEach((header, idx) => {
        row[header] = values[idx] ?? "";
      });

      return row;
    });
  };

  const predictionAcceptedFileTypes =
    ".csv,.xls,.xlsx,.xlsm,text/csv,application/vnd.ms-excel,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";

  const isPredictionCsvFile = (fileObj) => /\.csv$/i.test(fileObj?.name || "");
  const isPredictionExcelFile = (fileObj) => /\.(xls|xlsx|xlsm)$/i.test(fileObj?.name || "");

  const getPredictionErrorMessage = (rawMessage) => {
    const message = String(rawMessage || "").trim();

    if (/no matching columns/i.test(message)) {
      return "The uploaded data does not match the training schema. No matching training columns were found. Please upload data with the same feature columns used during training.";
    }

    if (/missing required columns/i.test(message)) {
      return `The uploaded data is missing required training columns. ${message}`;
    }

    if (/unsupported file format|unsupported file type/i.test(message)) {
      return "Unsupported file type. Please upload a CSV or Excel file (.csv, .xls, .xlsx, or .xlsm).";
    }

    return message || "Prediction failed. Please review the input data and try again.";
  };

  const getPredictionWarningCards = (warnings = []) => {
    const cards = [];
    const seenMessages = new Set();
    let hasNumericalMissing = false;
    let hasCategoricalMissing = false;

    warnings.forEach((warning) => {
      const message = String(warning || "").trim();
      if (!message) return;

      if (/outside\s+the\s+training\s+range/i.test(message)) return;

      if (/missing numerical value/i.test(message)) {
        hasNumericalMissing = true;
        return;
      }

      if (/missing categorical value/i.test(message) || /missing value\(s\).*saved preprocessing pipeline/i.test(message)) {
        hasCategoricalMissing = true;
        return;
      }

      const title = /extra columns were ignored/i.test(message)
        ? "Extra columns ignored"
        : /missing training columns/i.test(message)
          ? "Missing training columns handled"
        : /target column .*removed/i.test(message)
          ? "Target column removed"
          : /unseen categorical values/i.test(message)
            ? "Unseen categorical values"
            : "Schema warning";

      if (!seenMessages.has(message)) {
        cards.push({ title, message });
        seenMessages.add(message);
      }
    });

    if (hasCategoricalMissing) {
      cards.unshift({
        title: "Missing categorical values handled",
        message: "Missing categorical values were found and handled using the training-time categorical imputation strategy.",
      });
    }

    if (hasNumericalMissing) {
      cards.unshift({
        title: "Missing numerical values handled",
        message: "Missing numerical values were found and handled using the training-time numerical imputation strategy.",
      });
    }

    return cards;
  };

  // =================================================================
  // SECTION 11 — RESET FUNCTIONS
  // =================================================================
  const resetPostValidationState = () => {
    setSelectedTarget("");
    setLabelStats(null);
    setBalancedStats(null);
    setBalancingApplied(false);



    // NEW: Feature Selection resets
    setFeatureAnalysis(null);
    setAutoKGeneralResult(null);
    setAutoKPerModelResult(null);
    setSelectedFeatureNames([]);
    setSelectedFeaturesPerModel({});
    setFeatureStrategy("general");
    setFeatureMode("auto");
    setManualPickerOpen(false);
    setManualPickerModel("");
    setManualPickerSelected([]);

    setOptimizationResults([]);
    setOptimizationMeta(null);
    setOptimizingModelName("");
    stopOptimizationTimer();
    setOptimizationSelectedModel("");
    setOptimizationElapsedSec(0);
    setOptimizationProgressText("");
    setOptimizationAbortController(null);

    setTrainingResults([]);
    setTrainMeta({
      used_balanced_data: false,
      balancing_info: null,
      n_classes: null,
      evaluation_mode: null,
      test_size: null,
      k_folds: null,
    });

    setXaiSetup(null);

    setPiaModel("");
    setPiaResults(null);
    setIsRunningPia(false);
    setPiaTopN(25);

    setShapModel("");
    setShapResults(null);
    setIsRunningShap(false);
    setShapTopN(25);

    // LIME — reset all
    setLimeModel("");
    setLimeGlobalNSamples(300);
    setLimeGlobalTopN(20);
    setLimeGlobalResult(null);
    setIsRunningLimeGlobal(false);

    setLimeLocalTopN(20);
    setLimeSelectedSampleIndex(null);
    setLimeSelectedSampleData(null);
    setLimeLocalResult(null);
    setIsRunningLimeLocal(false);

    setSamplePickerOpen(false);
    setSamplePickerData(null);
    setSamplePickerSearch("");
    setSamplePickerShowAll(false);


    // DiCE — reset all
    setDiceModel("");
    setDiceClassNames([]);
    setDiceFailureClassIndex(0);
    setDiceSuccessClassIndex(1);
    setDiceTargetClassIndex(1);

    setDiceFeatureSuggestions([]);
    setDiceRankingSource("");
    setDiceRankingSourceModel(null);
    setDiceActionableFeatures([]);

    setDiceBoundsMode("auto");
    setDiceFeatureBounds([]);
    setDiceManualBounds({});
    setDiceBoundsModalOpen(false);

    setDicePickerOpen(false);
    setDicePickerData(null);
    setDicePickerSearch("");
    setDiceSelectedSampleIndex(null);
    setDiceSelectedSampleData(null);

    setDiceNumCounterfactuals(4);
    setDiceRankingStrategy("minimum_changes");
    setDiceResult(null);
    setDiceSelectedOptionIdx(0);

    // Prediction — reset all
    setPredictionSchema(null);
    setIsLoadingPredictionSchema(false);
    setPredictionModel("");
    setPredictionMode("manual");
    setManualPredictionInput({});
    setPredictionCsvFile(null);
    setPredictionCsvRows([]);
    setPredictionCsvPreview([]);
    setPredictionResult(null);
    setPredictionErrorMessage("");
    setIsPredicting(false);

  };

  const resetDownstream = () => {
    resetPostValidationState();

    setValidationData(null);
    setSelectedValidationColumn(null);
    setValidationModalOpen(false);
    setValidationOnlyBlocking(false);
    setDeleteConfirm({ open: false, column: "" });
    setEncodeDialog({
      open: false,
      column: "",
      categories: [],
      supportsBinary: false,
      mode: "auto",
      positiveCategories: [],
    });
  };

  // =================================================================
  // SECTION 12 — UPLOAD HANDLER & DRAG-AND-DROP
  // =================================================================
  const handleUpload = async () => {
    if (!file) return;
    setLoading(true);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await axios.post(`${API}/upload/`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      const cols = response.data.columns || [];
      setColumns(cols);
      setPreviewData(response.data.preview || []);
      setPreviewKey((p) => p + 1);

      const initial = {};
      cols.forEach((c) => (initial[c.name] = "None"));
      setSelectedMethods(initial);

      setFeatureTypeOverrides({});
      setIsUpdatingTypes(false);

      setDownloadUrl("");
      resetDownstream();
      setStep(2);
    } catch (error) {
      console.error("upload error:", error);
      alert("Error connecting to server: " + (error.response?.data?.error || error.message));
    } finally {
      setLoading(false);
    }
  };

  const handleLoadDemo = async () => {
    setDemoLoading(true);
    setGuidelinesOpen(false);
    try {
      const response = await axios.post(`${API}/load-demo-dataset/`);
      const cols = response.data.columns || [];
      setColumns(cols);
      setPreviewData(response.data.preview || []);
      setPreviewKey((p) => p + 1);
      const initial = {};
      cols.forEach((c) => (initial[c.name] = "None"));
      setSelectedMethods(initial);
      setFeatureTypeOverrides({});
      setIsUpdatingTypes(false);
      setDownloadUrl("");
      resetDownstream();
      setStep(2);
      setTimeout(() => {
        startTourWhenReady(uploadValidationTour, {}, '[data-tour="validation-summary"]', 10000);
      }, 600);
    } catch (error) {
      alert("Could not load demo dataset: " + (error.response?.data?.error || error.message));
    } finally {
      setDemoLoading(false);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    const dropped = e.dataTransfer.files?.[0] || null;
    if (dropped) setFile(dropped);
  };

  useEffect(() => {
    if (step === 2) {
      fetchValidationOverview();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step]);
  // =================================================================
  // SECTION 13 — IMPUTATION HANDLERS
  // =================================================================
  const applyGlobalImputationSelection = async () => {
    if (!columns.length) {
      showToast("No columns found yet.", "error");
      return;
    }

    if (globalNumericalMethod === "None" && globalCategoricalMethod === "None") {
      showToast("Please select at least one global imputation strategy before applying.", "error");
      return;
    }

    setActiveImputationAction("global");
    setLoading(true);
    setPreviewData([]);

    try {
      const nextSelectedMethods = {};
      const formattedMethods = {};

      columns.forEach((col) => {
        const uiMethod =
          col.type === "numerical"
            ? globalNumericalMethod
            : globalCategoricalMethod;

        nextSelectedMethods[col.name] = uiMethod;
        formattedMethods[col.name] = toBackendMethod(uiMethod);
      });

      // update dropdowns in UI
      setSelectedMethods(nextSelectedMethods);

      const response = await axios.post(`${API}/process-imputation/`, {
        methods: formattedMethods,
      });

      setPreviewData(response.data.preview || []);
      setPreviewKey((p) => p + 1);

      if (response.data.columns) {
        setColumns(response.data.columns || []);
      }

      setDownloadUrl(normalizeDownloadUrl(response.data.download_url || ""));
      resetDownstream();

      showToast("Global imputation strategies applied successfully.");
    } catch (error) {
      console.error("global imputation error:", error);
      showToast(
        "Global imputation failed: " +
          (error.response?.data?.error || error.message),
        "error"
      );
    } finally {
      setLoading(false);
      setActiveImputationAction("");
    }
  };
  const handleApplyImputation = async () => {
    const hasPerColumnSelection = Object.values(selectedMethods || {}).some(
      (method) => method && method !== "None"
    );

    if (!hasPerColumnSelection) {
      showToast("Please select an imputation method for at least one column.", "error");
      return;
    }

    setActiveImputationAction("per-column");
    setLoading(true);
    setPreviewData([]);

    try {
      const formattedMethods = {};

      columns.forEach((col) => {
        const uiMethod =
          selectedMethods[col.name] ||
          (col.type === "numerical" ? globalNumericalMethod : globalCategoricalMethod) ||
          "None";

        formattedMethods[col.name] = toBackendMethod(uiMethod);
      });

      const response = await axios.post(`${API}/process-imputation/`, {
        methods: formattedMethods,
      });

      setPreviewData(response.data.preview || []);
      setPreviewKey((p) => p + 1);

      if (response.data.columns) setColumns(response.data.columns || []);

      setDownloadUrl(normalizeDownloadUrl(response.data.download_url || ""));
      resetPostValidationState();
      showToast("Per-column imputation completed successfully.");
    } catch (error) {
      console.error("imputation error:", error);
      showToast("Imputation failed: " + (error.response?.data?.error || error.message), "error");
    } finally {
      setLoading(false);
      setActiveImputationAction("");
    }
  };

  const handleDownloadCurrentData = async () => {
    if (downloadUrl) {
      const ok = triggerFileDownload(downloadUrl, "apherai_current_dataset.csv");
      if (!ok) showToast("Download failed. Please try again.", "error");
      return;
    }

    setIsDownloadingCurrentData(true);
    try {
      const res = await axios.get(`${API}/export-current-data/`);
      const ok = triggerFileDownload(res.data.download_url, res.data.filename || "apherai_current_dataset.csv");
      if (ok) showToast("Current dataset downloaded successfully.");
      else showToast("Download failed. Please try again.", "error");
    } catch (err) {
      showToast("Download failed: " + (err.response?.data?.error || err.message), "error");
    } finally {
      setIsDownloadingCurrentData(false);
    }
  };
  // =================================================================
  // SECTION 14 — VALIDATION STATES & HANDLERS
  // =================================================================
  const [validationData, setValidationData] = useState(null);
  const [isLoadingValidation, setIsLoadingValidation] = useState(false);
  const [selectedValidationColumn, setSelectedValidationColumn] = useState(null);
  const [validationModalOpen, setValidationModalOpen] = useState(false);
  const [validationOnlyBlocking, setValidationOnlyBlocking] = useState(false);
  const [toasts, setToasts] = useState([]);
  const showToast = (message, type = "success") => {
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev, { id, message, type }]);
    setTimeout(() => setToasts((prev) => prev.filter((t) => t.id !== id)), 3500);
  };

  const [deleteConfirm, setDeleteConfirm] = useState({
    open: false,
    column: "",
  });

  const [encodeDialog, setEncodeDialog] = useState({
    open: false,
    column: "",
    categories: [],
    supportsBinary: false,
    warning: "",
    mode: "auto",
    positiveCategories: [],
  });

  const [outlierConstantValue, setOutlierConstantValue] = useState(0);
  const [invalidConstantValue, setInvalidConstantValue] = useState(0);
  const [activeValidationAction, setActiveValidationAction] = useState("");
  const [isApplyingEncoding, setIsApplyingEncoding] = useState(false);
  
  const handleChangeFeatureType = async (colName, newType) => {
    const currentCol = columns.find((c) => c.name === colName);
    if (!currentCol) return;

    if (newType === "categorical" && currentCol.allow_categorical === false) {
      return alert(currentCol.categorical_reason || "This column cannot be changed to categorical.");
    }

    if (newType === "numerical" && currentCol.allow_numerical === false) {
      return alert(currentCol.numerical_reason || "This column cannot be changed to numerical.");
    }

    const nextOverrides = { ...featureTypeOverrides, [colName]: newType };
    setFeatureTypeOverrides(nextOverrides);

    setColumns((prev) =>
      prev.map((c) => (c.name === colName ? { ...c, type: newType } : c))
    );
    setSelectedMethods((prev) => ({ ...prev, [colName]: "None" }));

    setDownloadUrl("");
    resetPostValidationState();

    setIsUpdatingTypes(true);
    try {
      const res = await axios.post(`${API}/update-feature-types/`, {
        overrides: nextOverrides,
      });

      if (res.data?.columns) setColumns(res.data.columns || []);
    } catch (err) {
      console.error("update types error:", err);
      alert("Failed to update feature type: " + (err.response?.data?.error || err.message));
    } finally {
      setIsUpdatingTypes(false);
    }
  };
  const fetchValidationOverview = async () => {
    setIsLoadingValidation(true);
    try {
      const res = await axios.get(`${API}/data-validation-overview/`);
      setValidationData(res.data || null);

      if (res.data?.preview) {
        setPreviewData(res.data.preview || []);
        setPreviewKey((p) => p + 1);
      }
      if (res.data?.columns) {
        setColumns(res.data.columns || []);
      }
    } catch (err) {
      console.error("validation overview error:", err);
      alert("Validation loading failed: " + (err.response?.data?.error || err.message));
    } finally {
      setIsLoadingValidation(false);
    }
};

  const refreshValidationFromResponse = (data) => {
    resetPostValidationState();

    setValidationData({
      summary: data.summary,
      gate: data.gate,
      features: data.features,
      columns: data.columns,
      preview: data.preview,
    });

    if (data.columns) setColumns(data.columns || []);
    if (data.preview) {
      setPreviewData(data.preview || []);
      setPreviewKey((p) => p + 1);
    }

    // update open modal with latest column state if possible
    if (selectedValidationColumn) {
          const latest = (data.features || []).find(
      (f) => f.name === selectedValidationColumn.name
    );
      setSelectedValidationColumn(latest || null);
      setValidationModalOpen(!!latest);
    }
  };

  const openValidationModal = (feature) => {
    setSelectedValidationColumn(feature);
    setValidationModalOpen(true);
  };

  const closeValidationModal = () => {
    setSelectedValidationColumn(null);
    setValidationModalOpen(false);
  };

  const handleAskDeleteColumn = (column) => {
    setDeleteConfirm({ open: true, column });
  };

  const handleConfirmDeleteColumn = async () => {
    if (!deleteConfirm.column) return;

    try {
      const res = await axios.post(`${API}/drop-column/`, {
        column: deleteConfirm.column,
      });

      setDeleteConfirm({ open: false, column: "" });
      refreshValidationFromResponse(res.data);
      showToast("Column deleted successfully");
    } catch (err) {
      console.error("drop column error:", err);
      showToast("Drop failed: " + (err.response?.data?.error || err.message), "error");
    }
  };

  const handleApplySuggestedFixes = async (column, fixes) => {
    try {
      const res = await axios.post(`${API}/apply-suggested-fixes/`, {
        column,
        fixes,
      });
      refreshValidationFromResponse(res.data);
      showToast("Suggested fixes applied successfully");
    } catch (err) {
      console.error("suggested fixes error:", err);
      showToast("Suggested fixes failed: " + (err.response?.data?.error || err.message), "error");
    }
  };
  const hasOptimizedModels = optimizationResults.some(
    (m) => m.final_training_mode === "optimized"
  );

  const handleApplyNumericAction = async (column, action, constantValue = null) => {
    try {
      const payload = { column, action };
      if (action === "replace_invalid_with_constant") {
        payload.constant_value = constantValue ?? 0;
      }

      const res = await axios.post(`${API}/apply-numeric-invalid-action/`, payload);

      // safer: reload full overview so colors and counts stay consistent
      await fetchValidationOverview();
      const latestFeature = (res.data?.diagnostic?.name)
        ? (await axios.get(`${API}/data-validation-overview/`)).data?.features?.find(
            (f) => f.name === res.data.diagnostic.name
          )
        : null;

      if (latestFeature) {
        setSelectedValidationColumn(latestFeature);
        setValidationModalOpen(true);
      }
      const _numericLabels = {
        "set_invalid_to_missing": "Invalid values set as missing",
        "replace_invalid_with_mean": "Invalid values replaced with column mean",
        "replace_invalid_with_median": "Invalid values replaced with column median",
        "replace_invalid_with_constant": "Invalid values replaced with constant value",
      };
      showToast(_numericLabels[action] || "Action applied successfully");
    } catch (err) {
      console.error("numeric invalid fix error:", err);
      showToast("Fix failed: " + (err.response?.data?.error || err.message), "error");
    }
  };

  const handleApplyOutlierAction = async (column, action, constantValue = null) => {
    const actionKey = `${column}-${action}`;
    setActiveValidationAction(actionKey);

    try {
      const payload = { column, action };

      if (action === "replace_outliers_with_constant") {
        payload.constant_value = constantValue ?? 0;
      }

      const res = await axios.post(`${API}/apply-numeric-outlier-action/`, payload);

      await fetchValidationOverview();

      const latestFeature = (res.data?.diagnostic?.name)
        ? (await axios.get(`${API}/data-validation-overview/`)).data?.features?.find(
            (f) => f.name === res.data.diagnostic.name
          )
        : null;

      if (latestFeature) {
        setSelectedValidationColumn(latestFeature);
        setValidationModalOpen(true);
      }
      const _outlierLabels = {
        "set_outliers_to_missing": "Outliers set as missing",
        "replace_outliers_with_mean": "Outliers replaced with column mean",
        "replace_outliers_with_median": "Outliers replaced with column median",
        "replace_outliers_with_constant": "Outliers replaced with constant value",
        "keep_as_is": "Outliers kept as-is — no change applied",
      };
      showToast(_outlierLabels[action] || "Outlier action applied");
    } catch (err) {
      console.error("outlier fix error:", err);
      showToast("Outlier action failed: " + (err.response?.data?.error || err.message), "error");
    } finally {
      setActiveValidationAction("");
    }
  };

  const handleOpenEncodeDialog = async (column) => {
    try {
      const res = await axios.post(`${API}/column-encoding-options/`, { column });

      if (!res.data?.eligible) {
        return alert(res.data?.reason || "This column cannot be converted.");
      }

      setEncodeDialog({
        open: true,
        column,
        categories: res.data.categories || [],
        supportsBinary: !!res.data.supports_binary,
        warning: res.data.warning || "",
        mode: "auto",
        positiveCategories: [],
      });
    } catch (err) {
      console.error("encoding options error:", err);
      alert("Failed to load encoding options: " + (err.response?.data?.error || err.message));
    }
  };

  const handleApplyEncoding = async () => {
    setIsApplyingEncoding(true);
    try {
      const payload = {
        column: encodeDialog.column,
        mode: encodeDialog.mode,
      };

      if (encodeDialog.mode === "binary") {
        payload.positive_categories = encodeDialog.positiveCategories;
      }

      const res = await axios.post(`${API}/convert-categorical-to-numeric/`, payload);

      setEncodeDialog({
        open: false,
        column: "",
        categories: [],
        supportsBinary: false,
        warning: "",
        mode: "auto",
        positiveCategories: [],
      });

      refreshValidationFromResponse(res.data);
      showToast("Column converted to numeric successfully");
    } catch (err) {
      console.error("encoding error:", err);
      showToast("Encoding failed: " + (err.response?.data?.error || err.message), "error");
    } finally {
      setIsApplyingEncoding(false);
    }
  };

  const getValidationRowClasses = (status) => {
    if (status === "red") {
      return "bg-red-50 border-red-200 hover:bg-red-100/70";
    }
    if (status === "blue") {
      return "bg-blue-50 border-blue-200 hover:bg-blue-100/70";
    }
    return "bg-green-50 border-green-200 hover:bg-green-100/70";
  };

  const getValidationActionLabel = (status) => {
    if (status === "red") return "Review Warnings & Fix";
    if (status === "blue") return "View Suggestions";
    return "View Details";
  };

  const getValidationActionButtonClass = (status) => {
    if (status === "red") return "bg-red-600 hover:bg-red-700 text-white";
    if (status === "blue") return "bg-blue-600 hover:bg-blue-700 text-white";
    return "bg-emerald-600 hover:bg-emerald-700 text-white";
  };
  // =================================================================
  // SECTION 15 — BALANCING HANDLER
  // =================================================================
  const handleApplyBalancing = async () => {
    if (!selectedTarget) return showToast("Please select a target column first.", "error");
    if (!labelStats) return showToast("Label stats not ready yet.", "error");
    if (isTargetPerfectlyBalanced) return showToast("Target already balanced.", "error");

    setIsBalancing(true);
    try {
      const res = await axios.post(`${API}/apply-balancing/`, {
        target: selectedTarget,
        method: balanceMethod,
        params: { strategy: balanceStrategy },
      });

      setBalancedStats(res.data.after);
      setBalancingApplied(true);
      showToast("Balancing applied successfully. Training will use balanced data automatically.");
    } catch (err) {
      console.error("balancing error:", err);
      showToast("Balancing failed: " + (err.response?.data?.error || err.message), "error");
    } finally {
      setIsBalancing(false);
    }
  };
  const handleGoToOptimizationStep = () => {
    if (!selectedTarget) return alert("Please select a target column.");
    if (selectedModels.length === 0) return alert("Please select at least one model.");
    setStep(5);
  };
  const startOptimizationTimer = (modelName) => {
    if (optimizationTimerRef.current) {
      clearInterval(optimizationTimerRef.current);
    }

    setOptimizationElapsedSec(0);
    setOptimizationProgressText(`Optimizing ${modelName}...`);

    optimizationTimerRef.current = setInterval(() => {
      setOptimizationElapsedSec((prev) => prev + 1);
    }, 1000);
  };

  const stopOptimizationTimer = () => {
    if (optimizationTimerRef.current) {
      clearInterval(optimizationTimerRef.current);
      optimizationTimerRef.current = null;
    }
  };

  const handleStopOptimization = () => {
    if (optimizationAbortController) {
      optimizationAbortController.abort();
    }

    stopOptimizationTimer();
    setOptimizationProgressText("Optimization stopped by user.");
    setIsOptimizing(false);
    setOptimizingModelName("");
  };
  // =================================================================
  // SECTION 16 — OPTIMIZATION HANDLERS
  // =================================================================
  const handleRunOptimization = async (modelName) => {
    if (!selectedTarget) return alert("Please select a target column first.");
    if (!modelName) return alert("Please select a model for optimization.");

    // =========================================================
    // GET FEATURES FOR THIS SPECIFIC MODEL (per-model aware)
    // =========================================================
    let modelFeatures = [];
    if (useFeatureSelection) {
      if (featureStrategy === "general") {
        modelFeatures = selectedFeatureNames;
      } else if (featureStrategy === "advanced") {
        modelFeatures = selectedFeaturesPerModel[modelName] || [];
      }

    }

    const controller = new AbortController();
    setOptimizationAbortController(controller);

    setIsOptimizing(true);
    setOptimizingModelName(modelName);
    startOptimizationTimer(modelName);

    try {
      const res = await axios.post(
        `${API}/optimize-models/`,
        {
          target: selectedTarget,
          mode: evaluationMode,
          test_size: parseFloat(testSize),
          k_folds: parseInt(kFolds),

          selected_models: [modelName],

          use_feature_selection: useFeatureSelection,
          selected_features: modelFeatures,  // ← per-model aware

          optimization_method: optimizationMethod,
          optimization_metric: optimizationMetric,
          optimization_level: optimizationLevel,
          num_trials: parseInt(numTrials),
          random_seed: parseInt(randomSeed),
        },
        {
          signal: controller.signal,
        }
      );

      const rows = (res.data.optimization_results || []).map((item) => ({
        ...item,
        final_training_mode: item.final_training_mode || "default",
      }));

      setOptimizationResults((prev) => {
        const others = prev.filter((x) => x.model_name !== modelName);
        return [...others, ...rows];
      });

      setOptimizationMeta((prev) => ({
        recommended_model: res.data.recommended_model || prev?.recommended_model || null,
        errors: [...(prev?.errors || []), ...(res.data.errors || [])],
      }));

      setOptimizationProgressText(`Optimization finished for ${modelName}.`);
    } catch (err) {
      if (err.name === "CanceledError" || err.code === "ERR_CANCELED") {
        setOptimizationProgressText(`Optimization cancelled for ${modelName}.`);
      } else {
        console.error("optimization error:", err);
        alert(`Optimization failed for ${modelName}: ` + (err.response?.data?.error || err.message));
        setOptimizationProgressText(`Optimization failed for ${modelName}.`);
      }
    } finally {
      stopOptimizationTimer();
      setIsOptimizing(false);
      setOptimizingModelName("");
      setOptimizationAbortController(null);
    }
  };

  const handleChangeFinalTrainingMode = (modelName, mode) => {
    setOptimizationResults((prev) =>
      prev.map((item) =>
        item.model_name === modelName
          ? { ...item, final_training_mode: mode }
          : item
      )
    );
  };

  const buildSelectedTrainingModels = () => {
    return selectedModels
      .map((modelName) => {
        const optimizedRow = optimizationResults.find((x) => x.model_name === modelName);

        if (!optimizedRow) {
          return {
            model_name: modelName,
            mode: "default",
            params: {},
          };
        }

        if (optimizedRow.final_training_mode === "excluded") {
          return null;
        }

        return {
          model_name: optimizedRow.model_name,
          mode: optimizedRow.final_training_mode,
          params:
            optimizedRow.final_training_mode === "optimized"
              ? (optimizedRow.best_params || {})
              : {},
        };
      })
      .filter(Boolean);
  };
  const [evaluationMode, setEvaluationMode] = useState("split");
  const [testSize, setTestSize] = useState(0.2);
  const [kFolds, setKFolds] = useState(5);

  // =================================================================
  // SECTION 17 — TRAINING HANDLER
  // =================================================================
  const handleStartTraining = async () => {
    if (!selectedTarget) return alert("Please select a target column.");

    const selectedTrainingModels = buildSelectedTrainingModels();

    if (selectedTrainingModels.length === 0) {
      return alert("Please include at least one model for final training.");
    }

    // =========================================================
    // VALIDATION: Feature selection consistency
    // =========================================================
    if (useFeatureSelection) {
      if (featureStrategy === "general") {
        if (selectedFeatureNames.length === 0) {
          return alert(
            "Feature Selection is enabled but no features are selected. " +
            "Please run Auto-K or pick features manually."
          );
        }
      } else if (featureStrategy === "advanced") {
        // Check that every model has at least one feature configured
        const trainingModelNames = selectedTrainingModels.map((m) => m.model_name);
        const missing = trainingModelNames.filter(
          (name) =>
            !selectedFeaturesPerModel[name] ||
            selectedFeaturesPerModel[name].length === 0
        );

        if (missing.length > 0) {
          return alert(
            `These models have no features configured:\n\n${missing.join(", ")}\n\n` +
            "Please run Auto-K Per-Model or configure them manually."
          );
        }
      }
    }

    // =========================================================
    // BUILD PAYLOAD
    // =========================================================
    const payload = {
      target: selectedTarget,
      mode: evaluationMode,
      test_size: parseFloat(testSize),
      k_folds: parseInt(kFolds),

      selected_models: selectedTrainingModels.map((m) => m.model_name),
      selected_training_models: selectedTrainingModels,

      use_feature_selection: useFeatureSelection,
      feature_method: featureMethod,
      num_features: parseInt(numFeatures),
    };

    // =========================================================
    // FEATURE SELECTION PAYLOAD (depends on strategy)
    // =========================================================
    if (useFeatureSelection) {
      if (featureStrategy === "general") {
        // General mode: send single list for all models
        payload.selected_features = selectedFeatureNames;
        payload.selected_features_per_model = {};
      } else if (featureStrategy === "advanced") {
        // Advanced mode: send per-model dict
        // Filter to only include models in training (not excluded ones)
        const trainingModelNames = selectedTrainingModels.map((m) => m.model_name);
        const filteredPerModel = {};
        trainingModelNames.forEach((name) => {
          if (selectedFeaturesPerModel[name]) {
            filteredPerModel[name] = selectedFeaturesPerModel[name];
          }
        });

        payload.selected_features = [];
        payload.selected_features_per_model = filteredPerModel;
      }
    } else {
      payload.selected_features = [];
      payload.selected_features_per_model = {};
    }

    // =========================================================
    // SEND REQUEST
    // =========================================================
    setIsTraining(true);
    try {
      const response = await axios.post(`${API}/train-models/`, payload);

      setTrainingResults(response.data.model_results || []);
      setTrainMeta({
        used_balanced_data: !!response.data.used_balanced_data,
        balancing_info: response.data.balancing_info || null,
        n_classes: response.data.n_classes ?? null,
        evaluation_mode: response.data.evaluation_mode || evaluationMode,
        test_size: response.data.test_size ?? parseFloat(testSize),
        k_folds: response.data.k_folds ?? parseInt(kFolds),
      });

      setStep(6);
    } catch (error) {
      console.error("train error:", error);
      alert(
        "Error during training: " +
          (error.response?.data?.error || error.message)
      );
    } finally {
      setIsTraining(false);
    }
  };

  // =================================================================
  // SECTION 18 — EXPORT & DOWNLOAD HANDLERS
  // =================================================================
  const handleDownloadModel = async (modelName) => {
    if (!selectedTarget) return alert("Select target first.");

    try {
      const res = await axios.post(`${API}/export-model/`, {
        target: selectedTarget,
        model_name: modelName,
      });

      const safeModelName = String(modelName || "model")
        .replace(/\s+/g, "_")
        .replace(/[^\w-]/g, "");

      const ok = triggerFileDownload(
        res.data.download_url,
        `${safeModelName}_artifact.joblib`
      );

      if (!ok) return alert("No download URL returned.");
    } catch (err) {
      console.error("export error:", err);
      alert("Export failed: " + (err.response?.data?.error || err.message));
    }
  };
  const handleDownloadResultsReport = async () => {
    try {
      const res = await axios.post(`${API}/export-results-report/`);
      const ok = triggerFileDownload(
        res.data.download_url,
        `apherai_results_report_${selectedTarget || "results"}.xlsx`
      );

      if (!ok) return alert("No download URL returned.");
    } catch (err) {
      console.error("report export error:", err);
      alert("Report export failed: " + (err.response?.data?.error || err.message));
    }
  };
  
  const fileInputRef = useRef(null); // hidden file input for the upload drop-zone
  const errorsTableRef = useRef(null);
  const confusionSectionRef = useRef(null);

  const handleDownloadErrorsReport = async () => {
    try {
      const res = await axios.post(`${API}/export-errors-report/`);
      const ok = triggerFileDownload(
        res.data.download_url,
        `apherai_errors_report_${selectedTarget || "results"}.xlsx`
      );

      if (!ok) return alert("No download URL returned.");
    } catch (err) {
      console.error("errors export error:", err);
      alert("Errors export failed: " + (err.response?.data?.error || err.message));
    }
  };

  const handleDownloadConfusionMatrices = async () => {
    if (!confusionSectionRef.current) return;

    try {
      const dataUrl = await toPng(confusionSectionRef.current, {
        cacheBust: true,
        pixelRatio: 3,
        backgroundColor: "#ffffff",
        style: {
          overflow: "visible",
          width: `${confusionSectionRef.current.scrollWidth}px`,
          height: `${confusionSectionRef.current.scrollHeight}px`,
        },
      });

      const link = document.createElement("a");
      link.download = `confusion_matrices_${selectedTarget || "results"}.png`;
      link.href = dataUrl;
      link.click();
    } catch (err) {
      console.error("confusion matrices image export error:", err);
      alert("Failed to download confusion matrices image.");
    }
  };

  const handleDownloadOverfittingResults = async () => {
    setIsDownloadingOverfitting(true);
    try {
      const res = await axios.post(`${API}/export-overfitting-results/`, {
        selected_metric: overfittingGapMetric,
      });
      if (res.data?.download_url) {
        triggerFileDownload(
          res.data.download_url,
          res.data.filename || "apherai_overfitting_results.xlsx"
        );
      }
    } catch (err) {
      alert("Export failed: " + (err.response?.data?.error || err.message));
    } finally {
      setIsDownloadingOverfitting(false);
    }
  };

  // =================================================================
  // SECTION 19 — INLINE COMPONENTS & RENDERING HELPERS
  // =================================================================
  const getDiagnosticTheme = (status) => {
    if (status === "warning") {
      return {
        wrap: "bg-rose-50 border-rose-200",
        badge: "bg-rose-100 text-rose-700",
        title: "text-rose-700",
      };
    }
    if (status === "attention" || status === "info") {
      return {
        wrap: "bg-amber-50 border-amber-200",
        badge: "bg-amber-100 text-amber-700",
        title: "text-amber-700",
      };
    }
    return {
      wrap: "bg-emerald-50 border-emerald-200",
      badge: "bg-emerald-100 text-emerald-700",
      title: "text-emerald-700",
    };
  };

  const OverfittingOverviewCard = ({ results = [], gapMetric = "f1" }) =>  {
    const label = resultMetricLabels?.[gapMetric] || gapMetric.toUpperCase();

    const getMetricValue = (item, type) => {
      if (type === "train") {
        return item.train_metrics?.[gapMetric] ?? item[`train_${gapMetric}`] ?? null;
      }

      if (type === "eval") {
        return item.eval_metrics?.[gapMetric] ?? item[`test_${gapMetric}`] ?? null;
      }

      return item.abs_gaps?.[gapMetric] ?? item.gaps?.[gapMetric] ?? item[`gap_${gapMetric}`] ?? null;
    };
    const items = results
      .filter((r) => r?.diagnostics?.overfitting)
      .map((r) => ({
        model_name: r.model_name,
        optimized: !!r.optimized,
        ...r.diagnostics.overfitting,
      }))
      .sort((a, b) => {
        const av = getMetricValue(a, "gap");
        const bv = getMetricValue(b, "gap");

        const an = av === null || av === undefined ? Infinity : Math.abs(Number(av));
        const bn = bv === null || bv === undefined ? Infinity : Math.abs(Number(bv));

        return an - bn;
      });

    if (!items.length) return null;

    return (
      <div className="rounded-3xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-start justify-between gap-3 mb-4 flex-wrap">
          <div>
            <h4 className="text-lg font-black uppercase tracking-tight text-slate-800 flex items-center gap-2">
              <Activity className="w-5 h-5 text-emerald-600" />
              Overfitting Diagnostics
            </h4>
            <p className="text-sm text-slate-600 mt-1">
              Training and evaluation scores are shown per model using the selected gap metric.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {items.map((item) => {
            const trainValue = getMetricValue(item, "train");
            const evalValue = getMetricValue(item, "eval");
            const gapValue = getMetricValue(item, "gap");
            const localStatus = (() => {
              const tv = trainValue != null ? Number(trainValue) : null;
              const ev = evalValue != null ? Number(evalValue) : null;
              const gv = gapValue != null ? Math.abs(Number(gapValue)) : (tv != null && ev != null ? Math.abs(tv - ev) : null);
              if (tv === null || ev === null) return { status: "good", title: "No Data", message: "Metric not available for this model." };
              if (tv < 0.65 && ev < 0.65) return { status: "attention", title: "Weak Model / Possible Underfitting", message: "Both training and evaluation scores are low for the selected metric." };
              if (gv !== null && gv >= 0.12 && tv > ev) return { status: "warning", title: "Possible Overfitting", message: "The selected metric is noticeably higher on training data than evaluation data." };
              if (gv !== null && gv >= 0.07 && tv > ev) return { status: "attention", title: "Slight Training Gap", message: "There is a mild gap between training and evaluation performance for the selected metric." };
              return { status: "good", title: "Healthy Generalization", message: "Training and evaluation performance are reasonably close for the selected metric." };
            })();
            const theme = getDiagnosticTheme(localStatus.status);

            return (
              <div
                key={item.model_name}
                className={`rounded-2xl border px-4 py-4 ${theme.wrap}`}
              >
               <div className="flex items-start justify-between gap-3 flex-wrap mb-3">
                  <div className="flex flex-col">
                    <span className="font-black text-slate-800">
                      {item.model_name}
                    </span>

                    {item.optimized && (
                      <span className="mt-1 inline-block text-[10px] font-semibold px-2 py-1 rounded-full bg-slate-100 text-slate-500 border border-slate-200 w-fit">
                        optimized params
                      </span>
                    )}
                  </div>

                <span className={`text-[10px] px-2.5 py-1 rounded-full font-black ${theme.badge}`}>
                    {localStatus.title}
                  </span>
              </div>

                {localStatus.message && (
                  <p className="text-xs font-bold text-slate-600 leading-relaxed mb-3">
                    {localStatus.message}
                  </p>
                )}

              <div className="grid sm:grid-cols-3 gap-3">
                  <div className="rounded-2xl bg-white/80 border border-white px-4 py-3">
                    <div className="text-[11px] uppercase font-black text-slate-500">
                      Training {label}
                    </div>
                    <div className="text-lg font-black text-slate-800">
                      {formatDash(trainValue, 4)}
                    </div>
                  </div>

                  <div className="rounded-2xl bg-white/80 border border-white px-4 py-3">
                    <div className="text-[11px] uppercase font-black text-slate-500">
                      Evaluation {label}
                    </div>
                    <div className="text-lg font-black text-slate-800">
                      {formatDash(evalValue, 4)}
                    </div>
                  </div>

                  <div className="rounded-2xl bg-white/80 border border-white px-4 py-3">
                    <div className="text-[11px] uppercase font-black text-slate-500">
                      Gap
                    </div>
                    <div className="text-lg font-black text-slate-800">
                      {formatDash(gapValue, 4)}
                    </div>
                  </div>
              </div>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  const DataLeakageCard = ({ data }) => {
    if (!data) return null;

    const theme = getDiagnosticTheme(data.status);

    return (
      <div className={`rounded-3xl border p-6 ${theme.wrap}`}>
        <div className="flex items-start justify-between gap-3 mb-4 flex-wrap">
          <div>
            <h4 className="text-lg font-black uppercase tracking-tight text-slate-800">
              Data Leakage Check
            </h4>
            <p className="text-sm text-slate-600 mt-1">{data.message}</p>
            <p className="text-xs text-slate-500 mt-2">{data.explanation}</p>
          </div>

          <span className={`text-xs px-3 py-1.5 rounded-full font-black ${theme.badge}`}>
            {data.title}
          </span>
        </div>

        <div className="bg-white/70 rounded-2xl border border-white px-4 py-4 mb-4">
          <div className="text-[11px] uppercase font-black text-slate-500">Flagged Columns</div>
          <div className="text-2xl font-black text-slate-800">{data.flagged_count ?? 0}</div>
        </div>

        {!!data.flagged_features?.length && (
          <div className="space-y-3">
            {data.flagged_features.slice(0, 5).map((item) => (
              <div key={item.feature} className="bg-white/70 rounded-2xl border border-white px-4 py-4">
                <div className="flex items-center justify-between gap-3 flex-wrap mb-2">
                  <span className="font-black text-slate-800">{item.feature}</span>
                  <span className={`text-[10px] px-2.5 py-1 rounded-full font-black ${
                    item.risk === "high"
                      ? "bg-rose-100 text-rose-700"
                      : "bg-amber-100 text-amber-700"
                  }`}>
                    {item.risk === "high" ? "High Risk" : "Needs Review"}
                  </span>
                </div>

                <div className="space-y-1 text-xs text-slate-600">
                  {(item.reasons || []).map((reason, idx) => (
                    <div key={idx}>• {reason}</div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  };

  const ModelDiagnosticCard = ({ title, data }) => {
  if (!data) return null;

  const theme = getDiagnosticTheme(data.status);

    return (
      <div className={`rounded-3xl border p-5 ${theme.wrap}`}>
        <div className="flex items-start justify-between gap-3 mb-3 flex-wrap">
          <h4 className="text-sm font-black uppercase tracking-wide text-slate-800">
            {title}
          </h4>
          <span className={`text-[11px] px-3 py-1 rounded-full font-black ${theme.badge}`}>
            {data.title}
          </span>
        </div>

        <p className="text-sm text-slate-600 leading-6 mb-4">
          {data.message}
        </p>

        {title === "Overfitting Check" && (
          <div className="grid sm:grid-cols-2 gap-3">
            <div className="bg-white/70 rounded-2xl border border-white px-4 py-3">
              <div className="text-[11px] uppercase font-black text-slate-500">Training {label}</div>
              <div className="text-lg font-black text-slate-800">
                {data.train_f1 ?? "N/A"}
              </div>
            </div>
            <div className="bg-white/70 rounded-2xl border border-white px-4 py-3">
              <div className="text-[11px] uppercase font-black text-slate-500">Evaluation {label}</div>
              <div className="text-lg font-black text-slate-800">
                {data.test_f1 ?? "N/A"}
              </div>
            </div>
          </div>
        )}

        {title === "Data Leakage Check" && (
          <>
            <div className="bg-white/70 rounded-2xl border border-white px-4 py-3 mb-3">
              <div className="text-[11px] uppercase font-black text-slate-500">Flagged Columns</div>
              <div className="text-lg font-black text-slate-800">
                {data.flagged_count ?? 0}
              </div>
            </div>

            {!!data.flagged_features?.length && (
              <div className="space-y-2">
                {data.flagged_features.slice(0, 3).map((item) => (
                  <div key={item.feature} className="bg-white/70 rounded-2xl border border-white px-4 py-3">
                    <div className="flex items-center justify-between gap-3">
                      <span className="font-black text-slate-800">{item.feature}</span>
                      <span className={`text-[10px] px-2.5 py-1 rounded-full font-black ${
                        item.risk === "high"
                          ? "bg-rose-100 text-rose-700"
                          : "bg-amber-100 text-amber-700"
                      }`}>
                        {item.risk?.toUpperCase()}
                      </span>
                    </div>
                    <p className="text-xs text-slate-600 mt-2">
                      {item.reasons?.[0]}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    );
  };
  const getDiceFeatureName = (feature) =>
    diceResult?.feature_display_names?.[feature] ||
    diceSetup?.feature_display_names?.[feature] ||
    feature;

  // Models eligible for XAI: must be selected by user AND have actual training results
  const eligibleXaiModels = useMemo(() => {
    const trainedNames = new Set((trainingResults || []).map((r) => r.model_name));
    return (selectedModels || []).filter((m) => trainedNames.has(m));
  }, [selectedModels, trainingResults]);

  const shapEligibleModels = useMemo(
    () => eligibleXaiModels.filter((m) => shapSupportedModels.includes(m)),
    [eligibleXaiModels, shapSupportedModels]
  );

  const normalizeClassValues = (value) => {
    if (Array.isArray(value)) return value.map((v) => String(v));
    if (value === null || value === undefined) return [];
    return [String(value)];
  };

  const isSameNumericClassValue = (value, classIndex) => {
    const raw = String(value ?? "").trim();
    if (raw === "") return false;
    const n = Number(raw);
    return Number.isFinite(n) && Number.isFinite(Number(classIndex)) && n === Number(classIndex);
  };

  const getClassMappingValues = (classIndex, classNames = [], mappingInfo = null) => {
    const human = mappingInfo?.human_readable || {};
    const mapped = human[String(classIndex)] ?? human[classIndex];
    const rawValues = mapped !== undefined
      ? normalizeClassValues(mapped)
      : normalizeClassValues(classNames?.[classIndex]);

    return rawValues
      .map((v) => String(v).trim())
      .filter((v) => v && !isSameNumericClassValue(v, classIndex));
  };

  const getClassOptionLabel = (classIndex, classNames = [], mappingInfo = null) => {
    const values = getClassMappingValues(classIndex, classNames, mappingInfo);

    if (values.length === 1) {
      return `${classIndex} - ${values[0]}`;
    }

    if (values.length > 1) {
      return `${classIndex} - Group ${classIndex}`;
    }

    return `Class ${classIndex}`;
  };

  const shouldShowClassMappingNote = (classNames = [], mappingInfo = null) => {
    return (classNames || []).some((_, idx) =>
      getClassMappingValues(idx, classNames, mappingInfo).length > 0
    );
  };

  const ClassMappingNote = ({ classNames = [], mappingInfo = null, accent = "violet" }) => {
    if (!shouldShowClassMappingNote(classNames, mappingInfo)) return null;

    const accentClass =
      accent === "cyan"
        ? "bg-cyan-50 border-cyan-200 text-cyan-800"
        : accent === "amber"
        ? "bg-amber-50 border-amber-200 text-amber-800"
        : "bg-violet-50 border-violet-200 text-violet-800";

    const chipClass =
      accent === "cyan"
        ? "bg-white border-cyan-100 text-cyan-800"
        : accent === "amber"
        ? "bg-white border-amber-100 text-amber-800"
        : "bg-white border-violet-100 text-violet-800";

    return (
      <div className={`mt-3 rounded-2xl border px-4 py-3 text-xs ${accentClass}`}>
        <div className="font-black uppercase tracking-wide mb-2">Class mapping</div>
        <div className="flex flex-wrap gap-2">
          {(classNames || []).map((_, idx) => {
            const values = getClassMappingValues(idx, classNames, mappingInfo);
            if (!values.length) return null;

            return (
              <span
                key={idx}
                className={`inline-flex max-w-full items-start gap-1 rounded-xl border px-3 py-1.5 font-bold ${chipClass}`}
              >
                <span className="shrink-0">{idx} =</span>
                <span className="break-words">{values.join(", ")}</span>
              </span>
            );
          })}
        </div>
      </div>
    );
  };

  const xaiClassNames = xaiSetup?.class_names || [];
  const xaiTargetMapping = xaiSetup?.target_mapping || null;

  // =================================================================
  // SECTION 20 — XAI HANDLERS (PIA / SHAP / LIME / DiCE / Prediction)
  // =================================================================
  const handleRunPia = async () => {
    if (!piaModel) return alert("Please select a model for PIA.");

    setIsRunningPia(true);
    try {
      const res = await axios.post(`${API}/run-pia-analysis/`, {
        model_name: piaModel,
        top_n: parseInt(piaTopN) || 25,
        n_repeats: parseInt(piaRepeats) || 30,
      });

      setPiaResults(res.data || null);
      if (diceModel) {
        await handleLoadDiceFeatureSuggestions(diceModel);
      }
    } catch (err) {
      console.error("PIA error:", err);
      alert("PIA failed: " + (err.response?.data?.error || err.message));
    } finally {
      setIsRunningPia(false);
    }
  };

  const handleRunShap = async () => {
    if (!shapModel) return alert("Please select a SHAP-supported model.");

    if (!shapSupportedModels.includes(shapModel)) {
      return alert("This model does not support SHAP. Please choose a tree-based model.");
    }

    setIsRunningShap(true);
    try {
      const res = await axios.post(`${API}/run-shap-analysis/`, {
        model_name: shapModel,
        top_n: parseInt(shapTopN) || 25,
        max_samples: parseInt(shapSampleSize) || 150,
        class_index: shapClassIndex,
      });

      setShapResults(res.data || null);
      if (diceModel) {
        await handleLoadDiceFeatureSuggestions(diceModel);
      }
    } catch (err) {
      console.error("SHAP error:", err);
      alert("SHAP failed: " + (err.response?.data?.error || err.message));
    } finally {
      setIsRunningShap(false);
    }
  };

  const XaiImageCard = ({ title, description, imageUrl, downloadUrl, accent = "violet" }) => {
    if (!imageUrl) return null;

    const accentBorder =
      accent === "emerald" ? "border-emerald-200" :
      accent === "violet" ? "border-violet-200" : "border-slate-200";

    const accentBg =
      accent === "emerald" ? "bg-emerald-50" :
      accent === "violet" ? "bg-violet-50" : "bg-slate-50";

    const accentText =
      accent === "emerald" ? "text-emerald-700" :
      accent === "violet" ? "text-violet-700" : "text-slate-700";

    return (
      <div className={`rounded-3xl border ${accentBorder} ${accentBg} overflow-hidden`}>
        <div className="px-5 py-4 flex items-center justify-between gap-4 border-b border-white/60">
          <div>
            <h5 className={`font-black text-sm ${accentText}`}>{title}</h5>
            {description && (
              <p className="text-xs text-slate-500 mt-0.5">{description}</p>
            )}
          </div>
        </div>

        <div className="relative p-3">
          <a
            href={normalizeMediaUrl(downloadUrl || imageUrl)}
            download
            target="_blank"
            rel="noreferrer"
            title="Download image"
            className="absolute top-5 right-5 z-10 inline-flex items-center justify-center w-10 h-10 rounded-full bg-slate-900/80 hover:bg-slate-900 text-white shadow-lg backdrop-blur transition-all hover:scale-110"
          >
            <Download className="w-4 h-4" />
          </a>

          <img
            src={normalizeMediaUrl(imageUrl)}
            alt={title}
            className="w-full rounded-2xl border border-white bg-white shadow-sm"
          />
        </div>
      </div>
    );
  };

  const ImportanceBars = ({ rows = [], color = "bg-violet-600" }) => {
    if (!rows.length) {
      return (
        <div className="text-sm text-slate-500 bg-slate-50 border border-slate-200 rounded-2xl p-4 font-bold">
          No results yet.
        </div>
      );
    }

    const maxImp = rows[0]?.importance || 1;

    return (
      <div className="space-y-3">
        {rows.map((item) => {
          const width = maxImp > 0 ? (item.importance / maxImp) * 100 : 0;

          return (
            <div key={item.name}>
              <div className="flex justify-between items-center mb-1 gap-3">
                <span className="text-sm font-bold text-slate-700 truncate">
                  #{item.rank} {item.display_name || item.name}
                </span>

                <span className="text-xs text-slate-500 whitespace-nowrap font-semibold">
                  {formatNum(item.importance, 4)}
                </span>
              </div>

              <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                <div
                  className={`h-full ${color}`}
                  style={{ width: `${Math.max(0, Math.min(100, width))}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    );
  };
    


  const handleOpenPrediction = async () => {
    setIsLoadingPredictionSchema(true);

    try {
      const res = await axios.get(`${API}/prediction-schema/`);
      const data = res.data || {};
      const models = data.available_models || [];

      if (!models.length) {
        return alert("No trained models found. Please train models first.");
      }

      setPredictionSchema(data);

      const bestModelName =
        bestBySelectedMetric?.model_name &&
        models.some((m) => m.model_name === bestBySelectedMetric.model_name)
          ? bestBySelectedMetric.model_name
          : data.recommended_model || models[0].model_name;

      setPredictionModel(bestModelName);
      setPredictionMode("manual");
      setPredictionCsvFile(null);
      setPredictionCsvRows([]);
      setPredictionCsvPreview([]);
      setPredictionResult(null);
      setPredictionErrorMessage("");

      setStep(6);
      setResultsSubView("prediction");
    } catch (err) {
      console.error("prediction schema error:", err);
      alert("Prediction setup failed: " + (err.response?.data?.error || err.message));
    } finally {
      setIsLoadingPredictionSchema(false);
    }
  };

  const handleManualPredictionChange = (featureName, value) => {
    setManualPredictionInput((prev) => ({
      ...prev,
      [featureName]: value,
    }));
    setPredictionResult(null);
    setPredictionErrorMessage("");
  };

  const handlePredictionCsvChange = async (e) => {
    const fileObj = e.target.files?.[0] || null;
    setPredictionCsvFile(fileObj);
    setPredictionResult(null);
    setPredictionErrorMessage("");

    if (!fileObj) {
      setPredictionCsvRows([]);
      setPredictionCsvPreview([]);
      return;
    }

    if (!isPredictionCsvFile(fileObj) && !isPredictionExcelFile(fileObj)) {
      setPredictionCsvFile(null);
      setPredictionCsvRows([]);
      setPredictionCsvPreview([]);
      setPredictionErrorMessage("Unsupported file type. Please upload a CSV or Excel file (.csv, .xls, .xlsx, or .xlsm).");
      return;
    }

    if (isPredictionExcelFile(fileObj)) {
      try {
        const arrayBuffer = await fileObj.arrayBuffer();
        const workbook = XLSX.read(arrayBuffer, { type: "array" });
        const sheetName = workbook.SheetNames[0];
        const sheet = workbook.Sheets[sheetName];
        const rows = XLSX.utils.sheet_to_json(sheet, { defval: "" });
        if (!rows.length) {
          setPredictionErrorMessage("The uploaded Excel file appears empty or invalid.");
          setPredictionCsvRows([]);
          setPredictionCsvPreview([]);
          return;
        }
        setPredictionCsvRows(rows);
        setPredictionCsvPreview(rows.slice(0, 10));
      } catch (err) {
        console.error("Excel parse error:", err);
        setPredictionErrorMessage("Failed to read the Excel file. Please check the file and try again.");
        setPredictionCsvRows([]);
        setPredictionCsvPreview([]);
      }
      return;
    }

    try {
      const text = await fileObj.text();
      const rows = parseCsvText(text);

      if (!rows.length) {
        setPredictionErrorMessage("The uploaded CSV file appears empty or invalid.");
        setPredictionCsvRows([]);
        setPredictionCsvPreview([]);
        return;
      }

      setPredictionCsvRows(rows);
      setPredictionCsvPreview(rows.slice(0, 10));
    } catch (err) {
      console.error("csv parse error:", err);
      setPredictionErrorMessage("Failed to read the CSV file. Please check the file and try again.");
      setPredictionCsvRows([]);
      setPredictionCsvPreview([]);
    }
  };

  const handleRunPrediction = async () => {
    if (!predictionModel) return alert("Please select a trained model.");

    setIsPredicting(true);
    setPredictionResult(null);
    setPredictionErrorMessage("");

    try {
      let payload;

      if (predictionMode === "manual") {
        payload = {
          model_name: predictionModel,
          input_type: "manual",
          data: manualPredictionInput,
        };
      } else {
        if (predictionCsvFile && isPredictionExcelFile(predictionCsvFile)) {
          const formData = new FormData();
          formData.append("model_name", predictionModel);
          formData.append("input_type", "file");
          formData.append("file", predictionCsvFile);

          const res = await axios.post(`${API}/predict-new-data/`, formData);
          setPredictionResult(res.data || null);
          return;
        }

        if (!predictionCsvRows.length) {
          setIsPredicting(false);
          setPredictionErrorMessage("Please upload a valid CSV or Excel file first.");
          return;
        }

        payload = {
          model_name: predictionModel,
          input_type: "rows",
          data: predictionCsvRows,
        };
      }

      const res = await axios.post(`${API}/predict-new-data/`, payload);
      setPredictionResult(res.data || null);
    } catch (err) {
      console.error("prediction error:", err);
      setPredictionErrorMessage(getPredictionErrorMessage(err.response?.data?.error || err.message));
    } finally {
      setIsPredicting(false);
    }
  };



  const handleOpenXai = async () => {
    setIsLoadingXaiSetup(true);
    try {
      const res = await axios.get(`${API}/xai-setup/`);

      setXaiSetup(res.data || null);

      const supported = res.data?.shap_supported_models || [];
      setShapSupportedModels(supported);

      const recommended = res.data?.recommended_xai_model || "";
      const trainedNames = new Set((trainingResults || []).map((r) => r.model_name));
      const eligibleNow = (selectedModels || []).filter((m) => trainedNames.has(m));

      const firstAvailable = eligibleNow[0] || "";
      const firstShap = eligibleNow.find((m) => supported.includes(m)) || "";

      const piaPick = eligibleNow.includes(recommended) ? recommended : firstAvailable;
      const shapPick =
        supported.includes(recommended) && eligibleNow.includes(recommended)
          ? recommended
          : firstShap;

      setPiaModel(piaPick);
      setShapModel(shapPick);
      setPiaResults(null);
      setShapResults(null);
      const _xaiClasses = res.data?.class_names || [];
      const _defaultCi = _xaiClasses.length >= 2 ? _xaiClasses.length - 1 : 0;
      setShapClassIndex(_defaultCi);
      setLimeGlobalClassIndex(_defaultCi);


      setLimeModel(piaPick);
      setLimeGlobalResult(null);
      setLimeLocalResult(null);
      setLimeSelectedSampleIndex(null);
      setLimeSelectedSampleData(null);

      setStep(7);

      // preload DiCE setup (class names) and feature suggestions for default model
      setDiceModel(piaPick);
      await handleLoadDiceSetup();
      if (piaPick) {
        await handleLoadDiceFeatureSuggestions(piaPick);
      }
      setDiceActionableFeatures([]);
      setDiceFeatureBounds([]);
      setDiceManualBounds({});
      setDiceSelectedSampleIndex(null);
      setDiceSelectedSampleData(null);
      setDiceResult(null);
    } catch (err) {
      console.error("xai setup error:", err);
      alert("XAI setup failed: " + (err.response?.data?.error || err.message));
    } finally {
      setIsLoadingXaiSetup(false);
    }
  };
  
  // =========================================
  // LIME GLOBAL HANDLER
  // =========================================
  const handleRunLimeGlobal = async () => {
    if (!limeModel) return alert("Please select a model for LIME.");

    setIsRunningLimeGlobal(true);
    try {
      const res = await axios.post(`${API}/run-lime-analysis/`, {
        model_name: limeModel,
        mode: "global",
        n_samples: parseInt(limeGlobalNSamples) || 300,
        top_n: parseInt(limeGlobalTopN) || 20,
        class_index: limeGlobalClassIndex,
      });
      setLimeGlobalResult(res.data || null);
    } catch (err) {
      console.error("LIME global error:", err);
      alert("Global LIME failed: " + (err.response?.data?.error || err.message));
    } finally {
      setIsRunningLimeGlobal(false);
    }
  };

  // =========================================
  // LIME LOCAL HANDLER
  // =========================================
  const handleRunLimeLocal = async () => {
    if (!limeModel) return alert("Please select a model for LIME.");
    if (limeSelectedSampleIndex === null || limeSelectedSampleIndex === undefined) {
      return alert("Please pick a sample first.");
    }

    setIsRunningLimeLocal(true);
    try {
      const res = await axios.post(`${API}/run-lime-analysis/`, {
        model_name: limeModel,
        mode: "local",
        sample_index: parseInt(limeSelectedSampleIndex),
        top_n: parseInt(limeLocalTopN) || 20,
      });
      setLimeLocalResult(res.data || null);
    } catch (err) {
      console.error("LIME local error:", err);
      alert("Local LIME failed: " + (err.response?.data?.error || err.message));
    } finally {
      setIsRunningLimeLocal(false);
    }
  };

  // =========================================
  // SAMPLE PICKER — FETCH SAMPLES
  // =========================================
  const handleOpenSamplePicker = async () => {
    if (!limeModel) return alert("Please select a model first.");

    setSamplePickerOpen(true);
    setSamplePickerSearch("");
    setSamplePickerShowAll(false);
    setIsLoadingSamplePicker(true);

    try {
      const res = await axios.post(`${API}/lime-samples-preview/`, {
        model_name: limeModel,
        limit: 2000,
      });
      setSamplePickerData(res.data || null);
    } catch (err) {
      console.error("sample picker error:", err);
      alert("Failed to load samples: " + (err.response?.data?.error || err.message));
      setSamplePickerOpen(false);
    } finally {
      setIsLoadingSamplePicker(false);
    }
  };

  const handleCloseSamplePicker = () => {
    setSamplePickerOpen(false);
  };

  const handlePickSample = (row) => {
    setLimeSelectedSampleIndex(row.sample_index);
    setLimeSelectedSampleData(row);
    setSamplePickerOpen(false);
    setLimeLocalResult(null); // clear previous result
  };

  // =========================================
  // DiCE — FETCH SETUP (when XAI page opens)
  // =========================================
  const handleLoadDiceSetup = async () => {
    try {
      const res = await axios.get(`${API}/dice-setup/`);
      const data = res.data || {};

      setDiceClassNames(data.class_names || []);
      setDiceFailureClassIndex(data.failure_class_index ?? 0);
      setDiceSuccessClassIndex(data.success_class_index ?? 1);
      setDiceTargetClassIndex(data.success_class_index ?? 1);
    } catch (err) {
      console.error("dice setup error:", err);
    }
  };

  // =========================================
  // DiCE — FETCH FEATURE SUGGESTIONS
  // =========================================
  const handleLoadDiceFeatureSuggestions = async (modelName) => {
    if (!modelName) return;

    setIsLoadingDiceFeatures(true);
    try {
      const res = await axios.post(`${API}/dice-feature-suggestions/`, {
        model_name: modelName,
      });
      setDiceFeatureSuggestions(res.data?.features || []);
      setDiceRankingSource(res.data?.ranking_source || "");
      setDiceRankingSourceModel(res.data?.ranking_source_model || null);
    } catch (err) {
      console.error("dice feature suggestions error:", err);
      alert("Failed to load feature suggestions: " + (err.response?.data?.error || err.message));
    } finally {
      setIsLoadingDiceFeatures(false);
    }
  };

  // =========================================
  // DiCE — TOGGLE ACTIONABLE FEATURE
  // =========================================
  const toggleDiceActionableFeature = (featName) => {
    setDiceActionableFeatures((prev) =>
      prev.includes(featName)
        ? prev.filter((f) => f !== featName)
        : [...prev, featName]
    );

    // reset downstream state when actionable list changes
    setDiceFeatureBounds([]);
    setDiceManualBounds({});
    setDiceResult(null);
  };

  const selectAllDiceFeatures = () => {
    const all = diceFeatureSuggestions.map((f) => f.name);
    setDiceActionableFeatures(all);
    setDiceFeatureBounds([]);
    setDiceManualBounds({});
    setDiceResult(null);
  };

  const clearAllDiceFeatures = () => {
    setDiceActionableFeatures([]);
    setDiceFeatureBounds([]);
    setDiceManualBounds({});
    setDiceResult(null);
  };

  const selectTopXDiceFeatures = (x) => {
    const top = diceFeatureSuggestions.slice(0, x).map((f) => f.name);
    setDiceActionableFeatures(top);
    setDiceFeatureBounds([]);
    setDiceManualBounds({});
    setDiceResult(null);
  };

  // =========================================
  // DiCE — FETCH AUTO BOUNDS
  // =========================================
  const handleLoadDiceBounds = async () => {
    if (!diceModel) return alert("Please select a model first.");
    if (diceActionableFeatures.length === 0) {
      return alert("Please select at least one actionable feature.");
    }

    setIsLoadingDiceBounds(true);
    try {
      const res = await axios.post(`${API}/dice-feature-bounds/`, {
        model_name: diceModel,
        actionable_features: diceActionableFeatures,
        target_class_index: diceTargetClassIndex,
      });

      const bounds = res.data?.bounds || [];
      setDiceFeatureBounds(bounds);

      // pre-fill manual bounds from auto values
      const initialManual = {};
      bounds.forEach((b) => {
        if (b.type === "numeric") {
          initialManual[b.feature] = {
            lower: b.auto_realistic_lower,
            upper: b.auto_realistic_upper,
          };
        } else if (b.type === "categorical") {
          initialManual[b.feature] = {
            allowed_categories: b.auto_allowed_categories || [],
          };
        }
      });
      setDiceManualBounds(initialManual);
      setDiceBoundsModalOpen(true);
    } catch (err) {
      console.error("dice bounds error:", err);
      alert("Failed to load bounds: " + (err.response?.data?.error || err.message));
    } finally {
      setIsLoadingDiceBounds(false);
    }
  };

  const handleUpdateManualBound = (feature, key, value) => {
    setDiceManualBounds((prev) => ({
      ...prev,
      [feature]: {
        ...(prev[feature] || {}),
        [key]: value,
      },
    }));
  };

  const handleToggleAllowedCategory = (feature, category) => {
    setDiceManualBounds((prev) => {
      const current = prev[feature]?.allowed_categories || [];
      const next = current.includes(category)
        ? current.filter((c) => c !== category)
        : [...current, category];
      return {
        ...prev,
        [feature]: { ...(prev[feature] || {}), allowed_categories: next },
      };
    });
  };

  // =========================================
  // DiCE — OPEN FAILING SAMPLES PICKER
  // =========================================
  const handleOpenDicePicker = async () => {
    if (!diceModel) return alert("Please select a model first.");

    setDicePickerOpen(true);
    setDicePickerSearch("");
    setIsLoadingDicePicker(true);

    try {
      const res = await axios.post(`${API}/dice-failing-samples/`, {
        model_name: diceModel,
        limit: 2000,
        target_class_index: diceTargetClassIndex,
      });
      setDicePickerData(res.data || null);
    } catch (err) {
      console.error("dice picker error:", err);
      alert("Failed to load failing samples: " + (err.response?.data?.error || err.message));
      setDicePickerOpen(false);
    } finally {
      setIsLoadingDicePicker(false);
    }
  };

  const handleCloseDicePicker = () => {
    setDicePickerOpen(false);
  };

  const handlePickDiceSample = (row) => {
    setDiceSelectedSampleIndex(row.sample_index);
    setDiceSelectedSampleData(row);
    setDicePickerOpen(false);
    setDiceResult(null);
  };

  // =========================================
  // DiCE — RUN ANALYSIS
  // =========================================
  const handleRunDice = async () => {
    if (!diceModel) return alert("Please select a model.");
    if (diceActionableFeatures.length === 0) {
      return alert("Please select at least one actionable feature.");
    }
    if (diceSelectedSampleIndex === null || diceSelectedSampleIndex === undefined) {
      return alert("Please pick a sample to convert.");
    }

    setIsRunningDice(true);
    setDiceSelectedOptionIdx(0);

    try {
      const payload = {
        model_name: diceModel,
        sample_index: diceSelectedSampleIndex,
        actionable_features: diceActionableFeatures,
        bounds_mode: diceBoundsMode,
        num_counterfactuals: parseInt(diceNumCounterfactuals) || 4,
        target_class_index: diceTargetClassIndex,
        ranking_strategy: diceRankingStrategy,
      };

      if (diceBoundsMode === "manual") {
        payload.manual_bounds = diceManualBounds;
      }

      const res = await axios.post(`${API}/run-dice-analysis/`, payload);
      setDiceResult(res.data || null);
    } catch (err) {
      console.error("dice run error:", err);
      alert("DiCE failed: " + (err.response?.data?.error || err.message));
    } finally {
      setIsRunningDice(false);
    }
  };

  // =========================================
  // DiCE — FILTER PICKER ROWS
  // =========================================
  const dicePickerVisibleRows = useMemo(() => {
    if (!dicePickerData?.rows) return [];

    const term = dicePickerSearch.trim().toLowerCase();
    if (!term) return dicePickerData.rows;

    return dicePickerData.rows.filter((row) => {
      if (String(row.sample_index).includes(term)) return true;
      if (String(row.predicted_class || "").toLowerCase().includes(term)) return true;
      if (String(row.actual_class || "").toLowerCase().includes(term)) return true;
      return Object.values(row.values || {}).some((v) =>
        String(v ?? "").toLowerCase().includes(term)
      );
    });
  }, [dicePickerData, dicePickerSearch]);

  // =========================================
  // SAMPLE PICKER — SORTED & FILTERED ROWS
  // =========================================
  const samplePickerProcessedRows = useMemo(() => {
    if (!samplePickerData?.rows) return { correct: [], wrong: [] };

    const rows = samplePickerData.rows;

    // separate correct vs wrong
    const correct = rows
      .filter((r) => r.is_correct === true)
      .sort((a, b) => (b.predicted_proba ?? 0) - (a.predicted_proba ?? 0));

    const wrong = rows
      .filter((r) => r.is_correct === false)
      .sort((a, b) => (a.predicted_proba ?? 0) - (b.predicted_proba ?? 0));

    return { correct, wrong };
  }, [samplePickerData]);

  const samplePickerVisibleRows = useMemo(() => {
    const { correct, wrong } = samplePickerProcessedRows;

    let visible;
    if (samplePickerShowAll) {
      visible = [...correct, ...wrong];
    } else if (correct.length >= MIN_CORRECT_SAMPLES) {
      visible = correct;
    } else {
      // not enough correct → fill with wrong (highlighted red)
      visible = [...correct, ...wrong];
    }

    // search filter
    const term = samplePickerSearch.trim().toLowerCase();
    if (!term) return visible;

    return visible.filter((row) => {
      if (String(row.sample_index).includes(term)) return true;
      if (String(row.predicted_class || "").toLowerCase().includes(term)) return true;
      if (String(row.actual_class || "").toLowerCase().includes(term)) return true;

      return Object.values(row.values || {}).some((v) =>
        String(v ?? "").toLowerCase().includes(term)
      );
    });
  }, [samplePickerProcessedRows, samplePickerShowAll, samplePickerSearch]);

  
  
  const handleDiceManualValueChange = (feature, value) => {
    setDiceManualValues((prev) => ({
      ...prev,
      [feature]: value,
    }));
  };


  // =================================================================
  // SECTION 21 — FEATURE SELECTION HANDLERS (Auto-K, Manual Picker)
  // =================================================================
  const handleRunAutoKGeneral = async () => {
    if (!selectedTarget) return alert("Please select a target column first.");
    if (!useFeatureSelection) return alert("Enable Feature Selection first.");
    if (!featureAnalysis) return alert("Please run feature analysis first.");

    const controller = new AbortController();
    setAutoKAbortController(controller);
    setIsRunningAutoKGeneral(true);
    try {
      const res = await axios.post(`${API}/auto-k-selection/`, {
        target: selectedTarget,
        ranking_method: featureMethod,
        evaluation_mode: evaluationMode,
        test_size: parseFloat(testSize),
        k_folds: parseInt(kFolds),
        max_k: null,
        quick_model: "Random Forest",
        scoring: autoKMetric,
      }, { signal: controller.signal });

      setAutoKGeneralResult(res.data || null);

      // Auto-apply recommended features to selectedFeatureNames
      const recommended = res.data?.recommended_features || [];
      setSelectedFeatureNames(recommended.map((f) => f.name));
    } catch (err) {
      if (axios.isCancel(err) || err.name === "CanceledError") {
        console.log("Auto-K general cancelled.");
      } else {
        console.error("Auto-K general error:", err);
        alert(
          "Auto-K failed: " +
            (err.response?.data?.error || err.message)
        );
      }
    } finally {
      setIsRunningAutoKGeneral(false);
      setAutoKAbortController(null);
    }
  };

  // =========================================================
  // AUTO-K — PER-MODEL MODE
  // =========================================================
  const handleRunAutoKPerModel = async () => {
    if (!selectedTarget) return alert("Please select a target column first.");
    if (!useFeatureSelection) return alert("Enable Feature Selection first.");
    if (selectedModels.length === 0) {
      return alert("Please select at least one model.");
    }
    if (!featureAnalysis) return alert("Please run feature analysis first.");

    const controller = new AbortController();
    setAutoKAbortController(controller);
    setIsRunningAutoKPerModel(true);
    try {
      const res = await axios.post(`${API}/auto-k-per-model/`, {
        target: selectedTarget,
        selected_models: selectedModels,
        ranking_method: featureMethod,
        evaluation_mode: evaluationMode,
        test_size: parseFloat(testSize),
        k_folds: parseInt(kFolds),
        max_k: null,
        metric: autoKMetric,
        use_hybrid_speed: useHybridSpeed,
      }, { signal: controller.signal });

      setAutoKPerModelResult(res.data || null);

      // Auto-apply per-model features
      const perModel = res.data?.per_model_results || {};
      const newSelections = {};
      Object.entries(perModel).forEach(([modelName, info]) => {
        const features = (info.selected_features || []).map((f) => f.name);
        newSelections[modelName] = features;
      });
      setSelectedFeaturesPerModel(newSelections);
    } catch (err) {
      if (axios.isCancel(err) || err.name === "CanceledError") {
        console.log("Auto-K per-model cancelled.");
      } else {
        console.error("Auto-K per-model error:", err);
        alert(
          "Auto-K Per-Model failed: " +
            (err.response?.data?.error || err.message)
        );
      }
    } finally {
      setIsRunningAutoKPerModel(false);
      setAutoKAbortController(null);
    }
  };

  // =========================================================
  // MANUAL PICKER — OPEN MODAL
  // =========================================================
  const handleOpenManualPicker = (modelName = "") => {
    if (!featureAnalysis) {
      return alert("Please analyze features first.");
    }

    setManualPickerModel(modelName); // empty string for general mode

    // Pre-fill with current selection
    if (modelName) {
      // Advanced: load current per-model selection or top X
      const current =
        selectedFeaturesPerModel[modelName] ||
        featureAnalysis.ranked_features.slice(0, manualPickerTopX).map((f) => f.name);
      setManualPickerSelected(current);
    } else {
      // General: load current global selection
      setManualPickerSelected(
        selectedFeatureNames.length > 0
          ? selectedFeatureNames
          : featureAnalysis.ranked_features.map((f) => f.name)
      );
    }

    setApplyToOthersTargets([]);
    setManualPickerOpen(true);
  };

  const handleCloseManualPicker = () => {
    setManualPickerOpen(false);
    setManualPickerModel("");
    setManualPickerSelected([]);
    setApplyToOthersTargets([]);
  };

  // =========================================================
  // MANUAL PICKER — INTERNAL HELPERS
  // =========================================================
  const togglePickerFeature = (featureName) => {
    setManualPickerSelected((prev) =>
      prev.includes(featureName)
        ? prev.filter((f) => f !== featureName)
        : [...prev, featureName]
    );
  };

  const pickerSelectAll = () => {
    if (!featureAnalysis?.ranked_features) return;
    setManualPickerSelected(
      featureAnalysis.ranked_features.map((f) => f.name)
    );
  };

  const pickerSelectTopX = () => {
    if (!featureAnalysis?.ranked_features) return;
    const top = featureAnalysis.ranked_features
      .slice(0, parseInt(manualPickerTopX) || 10)
      .map((f) => f.name);
    setManualPickerSelected(top);
  };

  const pickerClearAll = () => {
    setManualPickerSelected([]);
  };

  // =========================================================
  // MANUAL PICKER — APPLY (with optional Apply to Others)
  // =========================================================
  const handleApplyManualPicker = () => {
    if (manualPickerSelected.length === 0) {
      return alert("Please select at least one feature.");
    }

    if (!manualPickerModel) {
      // General mode
      setSelectedFeatureNames([...manualPickerSelected]);
    } else {
      // Advanced mode — apply to current model
      const newSelections = {
        ...selectedFeaturesPerModel,
        [manualPickerModel]: [...manualPickerSelected],
      };

      // Apply to others if user selected any
      applyToOthersTargets.forEach((otherModel) => {
        newSelections[otherModel] = [...manualPickerSelected];
      });

      setSelectedFeaturesPerModel(newSelections);
    }

    handleCloseManualPicker();
  };

  // =========================================================
  // APPLY TO OTHERS — TOGGLE
  // =========================================================
  const toggleApplyToOthersTarget = (modelName) => {
    setApplyToOthersTargets((prev) =>
      prev.includes(modelName)
        ? prev.filter((m) => m !== modelName)
        : [...prev, modelName]
    );
  };

  // =========================================================
  // HELPERS — Get features for a specific model (used in display)
  // =========================================================
  const getFeaturesForModel = (modelName) => {
    if (featureStrategy === "advanced") {
      return selectedFeaturesPerModel[modelName] || [];
    }
    return selectedFeatureNames;
  };

  // =========================================================
  // HELPERS — Reset feature selection state when target/method changes
  // =========================================================
  const resetFeatureSelectionResults = () => {
    setFeatureAnalysis(null);
    setAutoKGeneralResult(null);
    setAutoKPerModelResult(null);
    setSelectedFeatureNames([]);
    setSelectedFeaturesPerModel({});
  };

  const handleAnalyzeFeatures = async () => {
    if (!selectedTarget) return alert("Please select a target column first.");
    if (!useFeatureSelection) return alert("Enable Feature Selection first.");

    setIsAnalyzingFeatures(true);

    // Reset previous results when re-analyzing
    setAutoKGeneralResult(null);
    setAutoKPerModelResult(null);
    setSelectedFeatureNames([]);
    setSelectedFeaturesPerModel({});

    try {
      const response = await axios.post(`${API}/feature-ranking/`, {
        target: selectedTarget,
        method: featureMethod,
        limit: parseInt(featureDisplayLimit),
      });

      const ranked = response.data.ranked_features || [];
      setFeatureAnalysis(response.data);

      // Default behavior: select all features (user will choose strategy/mode next)
      setSelectedFeatureNames(ranked.map((f) => f.name));
    } catch (error) {
      console.error("feature ranking error:", error);
      alert(
        "Feature analysis failed: " +
          (error.response?.data?.error || error.message)
      );
    } finally {
      setIsAnalyzingFeatures(false);
    }
  };

  
  

  // =================================================================
  // SECTION 22 — RESULTS HELPERS & TABLE COMPONENTS
  // =================================================================
  const resultMetricLabels = {
    f1: "F1 Score",
    recall: "Recall",
    precision: "Precision",
    accuracy: "Accuracy",
    auc: "AUC",
  };

  const formatDash = (value, digits = 4) => {
    if (value === null || value === undefined) return "—";
    const n = Number(value);
    if (Number.isNaN(n)) return "—";
    return n.toFixed(digits);
  };

  const sortedTrainingResults = useMemo(() => {
    return [...(trainingResults || [])].sort((a, b) => {
      const aValue = a?.[resultsSortMetric];
      const bValue = b?.[resultsSortMetric];

      const an = aValue === null || aValue === undefined ? -Infinity : Number(aValue);
      const bn = bValue === null || bValue === undefined ? -Infinity : Number(bValue);

      return bn - an;
    });
  }, [trainingResults, resultsSortMetric]);

  const bestBySelectedMetric = sortedTrainingResults[0] || null;

  const resultsClassCount = Number(
    trainMeta.n_classes ?? bestBySelectedMetric?.n_classes ?? sortedTrainingResults?.[0]?.n_classes
  );
  const isBinaryResults = resultsClassCount === 2;
  const isMulticlassResults = resultsClassCount > 2;
  const trainedEvaluationMode = trainMeta.evaluation_mode || evaluationMode;
  const trainedKFolds = trainMeta.k_folds ?? kFolds;
  const trainedTestSize = trainMeta.test_size ?? testSize;
  const trainedTestPct = Number.isFinite(Number(trainedTestSize))
    ? `${Math.round(Number(trainedTestSize) * 100)}% test set`
    : "configured test split";
  const resultsEvaluationDescription =
    trainedEvaluationMode === "kfold"
      ? `${trainedKFolds}-fold cross-validation`
      : trainedEvaluationMode === "split_kfold"
      ? `train/test split (${trainedTestPct}) plus ${trainedKFolds}-fold cross-validation`
      : `train/test split (${trainedTestPct})`;
  const resultsAveragingNote = isMulticlassResults
    ? "Multiclass classification detected. Precision, Recall, and F1 are shown using macro averaging."
    : "";
  const shouldShowConfusionPreview = resultsClassCount > 0 && resultsClassCount <= 5;
  const confusionGridClass =
    isBinaryResults
      ? "grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6"
      : isMulticlassResults
      ? "grid grid-cols-1 lg:grid-cols-2 gap-6"
      : "grid grid-cols-1 gap-6";

  
  const ConfusionMatrixTable = ({ cm, labels }) => {
    if (!cm || !labels || labels.length === 0) return null;
    const size = labels.length;
    const labelClass = size <= 3 ? "h-14 text-sm" : "h-13 text-xs";
    const valueClass = size <= 3 ? "h-14 text-lg" : "h-13 text-base";
    return (
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
        <table className="w-full table-fixed border-collapse overflow-hidden rounded-xl">
          <thead className="bg-blue-50/70">
            <tr>
              <th className={`border border-blue-100 px-3 py-3 text-center font-black text-slate-500 uppercase leading-tight ${labelClass}`}>
                Actual / Pred
              </th>
              {labels.map((l) => (
                <th
                  key={l}
                  className={`border border-blue-100 px-3 py-3 text-center font-black text-blue-700 uppercase truncate ${labelClass}`}
                  title={String(l)}
                >
                  {l}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cm.map((row, i) => (
              <tr key={i}>
                <td
                  className={`border border-blue-100 bg-blue-50/70 px-3 py-3 text-center font-black text-blue-700 truncate ${labelClass}`}
                  title={String(labels[i])}
                >
                  {labels[i]}
                </td>
                {row.map((v, j) => (
                  <td
                    key={j}
                    className={`border px-3 py-3 text-center font-black ${
                      i === j
                       ? "bg-emerald-50 border-emerald-100 text-emerald-700"
                       : Number(v) > 0
                        ? "bg-rose-50/70 border-rose-100 text-rose-700"
                        : "bg-slate-50/80 border-slate-100 text-slate-500"
                    } ${valueClass}`}
                  >
                    {v}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  };
  
  
  // =================================================================
  // WORKFLOW REVIEW HANDLERS
  // =================================================================
  const handleFetchWorkflowHistory = async () => {
    setLoadingWorkflowHistory(true);
    try {
      const res = await axios.get(`${API}/workflow-history/`);
      setWorkflowHistory(res.data.workflow_history || []);
    } catch (err) {
      showToast("Failed to load workflow history: " + (err.response?.data?.error || err.message), "error");
    } finally {
      setLoadingWorkflowHistory(false);
    }
  };

  const handleExportWorkflowReport = async () => {
    setLoadingReport(true);
    try {
      const res = await axios.post(`${API}/export-workflow-report/`, {
        sort_metric: workflowReportMetric,
        confusion_matrix_count: parseInt(workflowConfusionCount) || 3,
      });
      if (res.data.success) {
        const ok = triggerFileDownload(res.data.download_url, res.data.filename);
        if (ok) showToast("Workflow report downloaded successfully.");
        else showToast("Download triggered — check your browser's downloads.", "error");
      } else {
        showToast("Report generation failed.", "error");
      }
    } catch (err) {
      showToast("Export failed: " + (err.response?.data?.error || err.message), "error");
    } finally {
      setLoadingReport(false);
    }
  };

  const workflowBestModel = useMemo(() => {
    if (!trainingResults.length) return null;
    return [...trainingResults].sort((a, b) => (b?.f1 ?? -Infinity) - (a?.f1 ?? -Infinity))[0];
  }, [trainingResults]);

  const formatWorkflowStepLabel = (value) => {
    const label = String(value || "workflow").replace(/_/g, " ");
    return label.charAt(0).toUpperCase() + label.slice(1);
  };

  const getWorkflowEventTitle = (evt) => {
    const action = String(evt?.action || "").toLowerCase();
    const stepName = String(evt?.step || "").toLowerCase();

    if (stepName.includes("upload") || action.includes("upload")) return "Dataset uploaded";
    if (stepName.includes("validation") || action.includes("valid")) return "Validation completed";
    if (stepName.includes("imputation") || action.includes("imput")) return "Imputation applied";
    if (stepName.includes("feature") || action.includes("feature")) return "Feature selection updated";
    if (stepName.includes("optimization") || action.includes("optim")) return "Optimization completed";
    if (stepName.includes("training") || action.includes("train")) return "Training completed";
    if (stepName.includes("xai") || action.includes("shap") || action.includes("lime") || action.includes("pia") || action.includes("dice")) return "Explainability analysis run";
    if (stepName.includes("prediction") || action.includes("predict")) return "Prediction run";

    return formatWorkflowStepLabel(action || stepName);
  };

  const getWorkflowEventDetails = (evt) => {
    const details = evt?.details || {};
    const rows = [];
    const columnCount = Array.isArray(details.columns)
      ? details.columns.length
      : details.columns;

    if (details.filename || details.file_name) rows.push(`File: ${details.filename || details.file_name}`);
    if (details.rows !== undefined || details.columns !== undefined) rows.push(`Shape: ${details.rows ?? "?"} rows x ${columnCount ?? "?"} columns`);
    if (details.target) rows.push(`Target: ${details.target}`);
    if (details.evaluation_mode) rows.push(`Evaluation: ${details.evaluation_mode}${details.k_folds ? ` (${details.k_folds}-fold)` : ""}`);
    if (details.best_model) rows.push(`Best model: ${details.best_model}`);
    if (details.best_f1 !== undefined) rows.push(`Best F1: ${formatDash(details.best_f1, 4)}`);
    if (Array.isArray(details.models)) rows.push(`Models: ${details.models.length}`);
    if (Array.isArray(details.methods)) rows.push(`Methods: ${details.methods.join(", ")}`);
    if (details.method) rows.push(`Method: ${details.method}`);
    if (details.metric) rows.push(`Metric: ${details.metric}`);
    if (details.selected_feature_count !== undefined) rows.push(`Selected features: ${details.selected_feature_count}`);
    if (details.prediction_mode || details.input_type) rows.push(`Input: ${details.prediction_mode || details.input_type}`);
    if (details.rows_predicted !== undefined) rows.push(`Rows predicted: ${details.rows_predicted}`);

    if (!rows.length && evt?.summary) rows.push(evt.summary);
    return rows.slice(0, 5);
  };

  const getWorkflowUploadColumnItems = (evt) => {
    const action = String(evt?.action || "").toLowerCase();
    const stepName = String(evt?.step || "").toLowerCase();
    if (!action.includes("upload") && !stepName.includes("upload")) return [];

    const rawColumns = evt?.details?.columns ?? evt?.details?.column_names ?? "";

    if (Array.isArray(rawColumns)) {
      return rawColumns.map((col) => String(col).trim()).filter(Boolean);
    }

    if (typeof rawColumns === "string" && Number.isNaN(Number(rawColumns))) {
      return rawColumns.split(",").map((col) => col.trim()).filter(Boolean);
    }

    return [];
  };
return (
    <div className="min-h-screen bg-[#f8fafc] font-sans text-slate-900">
      {/* Preview Modal */}
      {showFullPreview && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl w-full max-w-6xl max-h-[90vh] overflow-hidden flex flex-col shadow-2xl animate-in zoom-in duration-300">
            <div className="p-6 border-b flex justify-between items-center bg-slate-50">
              <h3 className="text-xl font-bold flex items-center gap-2 text-slate-800">
                <Table className="text-blue-600" /> Data Preview
              </h3>
              <button
                onClick={() => setShowFullPreview(false)}
                className="p-2 hover:bg-red-50 text-red-500 rounded-full transition-colors"
              >
                <X />
              </button>
            </div>
            <div className="overflow-auto p-4 bg-white">
              <table key={previewKey} className="w-full text-[11px] border-collapse">
                <thead className="sticky top-0 z-10">
                  <tr className="bg-slate-200">
                    {Object.keys(previewData[0] || {}).map((key) => (
                      <th
                        key={key}
                        className="p-2 border border-slate-300 font-bold text-slate-700 uppercase whitespace-nowrap"
                      >
                        {key}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {previewData.length > 0 ? (
                    previewData.map((row, i) => (
                      <tr
                        key={i}
                        className="hover:bg-blue-50/50 odd:bg-white even:bg-slate-50/50 transition-colors"
                      >
                        {Object.values(row).map((val, j) => (
                          <td
                            key={j}
                            className="p-2 border border-slate-200 text-slate-600 whitespace-nowrap text-center"
                          >
                            {String(val)}
                          </td>
                        ))}
                      </tr>
                    ))
                  ) : (
                    <tr>
                      <td className="p-10 text-center text-slate-400" colSpan="20">
                        No data.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
      {validationModalOpen && selectedValidationColumn && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl w-full max-w-3xl max-h-[90vh] overflow-hidden flex flex-col shadow-2xl animate-in zoom-in duration-300">
            <div className="px-6 py-5 border-b flex justify-between items-center bg-slate-50">
              <div className="flex items-center gap-3">
                <div className={`w-3 h-3 rounded-full shrink-0 ${
                  selectedValidationColumn.status === "red" ? "bg-red-500" :
                  selectedValidationColumn.status === "blue" ? "bg-blue-500" : "bg-emerald-500"
                }`} />
                <div>
                  <h3 className="text-lg font-black text-slate-800">
                    {selectedValidationColumn.status === "red"
                      ? "Review & Fix Blocking Issues"
                      : selectedValidationColumn.status === "blue"
                      ? "Optional Suggestions"
                      : "Column Details"}
                  </h3>
                  <p className="text-sm text-slate-500">{selectedValidationColumn.display_name || selectedValidationColumn.name}</p>
                </div>
              </div>
              <button
                onClick={closeValidationModal}
                className="p-2 hover:bg-red-50 text-slate-400 hover:text-red-500 rounded-xl transition-all cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="overflow-auto p-6 space-y-5">
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <div className="bg-slate-50 rounded-xl p-4 border">
                  <div className="text-xs font-black uppercase text-slate-400 mb-1">Missing</div>
                  <div className="text-2xl font-black text-slate-800">{selectedValidationColumn.missing_count}</div>
                </div>
                <div className="bg-slate-50 rounded-xl p-4 border">
                  <div className="text-xs font-black uppercase text-slate-400 mb-1">Valid</div>
                  <div className="text-2xl font-black text-slate-800">{selectedValidationColumn.valid_count}</div>
                </div>
                <div className="bg-slate-50 rounded-xl p-4 border">
                  <div className="text-xs font-black uppercase text-slate-400 mb-1">Invalid</div>
                  <div className="text-2xl font-black text-slate-800">{selectedValidationColumn.invalid_count}</div>
                </div>
                <div className="bg-slate-50 rounded-xl p-4 border">
                  <div className="text-xs font-black uppercase text-slate-400 mb-1">Unique</div>
                  <div className="text-2xl font-black text-slate-800">{selectedValidationColumn.unique_count}</div>
                </div>
              </div>

              <div className="bg-slate-50 rounded-2xl p-5 border">
                <div className="text-base font-black text-slate-700 mb-3">Column Information</div>
                <div className="space-y-2 text-base text-slate-600">
                  <div><span className="font-bold">Original dtype:</span> {selectedValidationColumn.original_dtype}</div>
                  <div><span className="font-bold">Auto type:</span> {selectedValidationColumn.auto_type}</div>
                  <div><span className="font-bold">Selected type:</span> {selectedValidationColumn.selected_type}</div>
                  {!!selectedValidationColumn.recommendation && (
                    <div><span className="font-bold">Recommendation:</span> {selectedValidationColumn.recommendation}</div>
                  )}
                  {!!selectedValidationColumn.blocking_reason && (
                    <div className="text-red-600 font-bold">
                      Blocking reason: {selectedValidationColumn.blocking_reason}
                    </div>
                  )}
                </div>
              </div>

              {(() => {
                const { warnings, suggestions } = splitValidationMessages(selectedValidationColumn.warnings || []);
                return (
                  <>
                    {warnings.length > 0 && (
                      <div className="bg-amber-50 rounded-2xl border border-amber-200 p-5">
                        <div className="text-base font-black text-amber-800 mb-3">Warnings</div>
                        <div className="space-y-2 text-base text-amber-900">
                          {warnings.map((w, idx) => (
                            <div key={idx}>• {w}</div>
                          ))}
                        </div>
                      </div>
                    )}

                    {suggestions.length > 0 && (
                      <div className="bg-white rounded-2xl border border-slate-200 p-5">
                        <div className="text-base font-black text-slate-700 mb-3">Suggestions</div>
                        <div className="space-y-2 text-base text-slate-600">
                          {suggestions.map((w, idx) => (
                            <div key={idx}>• {w}</div>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                );
              })()}

              {selectedValidationColumn.invalid_examples?.length > 0 && (
                <div className="bg-white rounded-2xl border border-slate-200 p-5">
                  <div className="text-base font-black text-slate-700 mb-3">Invalid Examples</div>
                  <div className="flex flex-wrap gap-2">
                    {selectedValidationColumn.invalid_examples.map((x, i) => (
                      <span key={i} className="px-3 py-1 rounded-full bg-red-50 border border-red-200 text-red-700 text-xs font-bold">
                        {String(x)}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {(selectedValidationColumn.outlier_rows?.length > 0 ||
                selectedValidationColumn.outlier_examples?.length > 0) && (
                <div className="bg-white rounded-2xl border border-slate-200 p-5">
                  <div className="text-base font-black text-slate-700 mb-3">
                    Potential Outliers
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-4">
                    <div className="bg-slate-50 rounded-xl p-3 border">
                      <div className="text-[10px] font-black uppercase text-slate-400 mb-1">
                        Count
                      </div>
                      <div className="font-black text-slate-800">
                        {selectedValidationColumn.outlier_count}
                      </div>
                    </div>

                    <div className="bg-slate-50 rounded-xl p-3 border">
                      <div className="text-[10px] font-black uppercase text-slate-400 mb-1">
                        Lower Bound
                      </div>
                      <div className="font-black text-slate-800">
                        {formatNum(selectedValidationColumn.outlier_lower_bound, 4)}
                      </div>
                    </div>

                    <div className="bg-slate-50 rounded-xl p-3 border">
                      <div className="text-[10px] font-black uppercase text-slate-400 mb-1">
                        Upper Bound
                      </div>
                      <div className="font-black text-slate-800">
                        {formatNum(selectedValidationColumn.outlier_upper_bound, 4)}
                      </div>
                    </div>
                  </div>

                  {selectedValidationColumn.outlier_rows?.length > 0 ? (
                    <div className="space-y-2">
                      {selectedValidationColumn.outlier_rows.map((row, i) => (
                        <div
                          key={i}
                          className="flex flex-col md:flex-row md:items-center md:justify-between gap-2 bg-blue-50 border border-blue-200 rounded-xl px-4 py-3 text-sm"
                        >
                          <div className="font-bold text-blue-800">
                            Sample #{row.sample ?? row.row_index}
                          </div>

                          <div className="text-slate-700">
                            Value: <span className="font-black">{formatNum(row.value, 4)}</span>
                          </div>

                          <div className="text-xs font-black text-blue-700 uppercase">
                            {row.reason === "below_lower_bound"
                              ? "Below lower bound"
                              : "Above upper bound"}
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="flex flex-wrap gap-2">
                      {selectedValidationColumn.outlier_examples.map((x, i) => (
                        <span
                          key={i}
                          className="px-3 py-1 rounded-full bg-blue-50 border border-blue-200 text-blue-700 text-xs font-bold"
                        >
                          {String(x)}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {selectedValidationColumn.status === "green" ? (
                <div className="bg-emerald-50 border border-emerald-200 rounded-2xl p-5">
                  <div className="flex items-center gap-2.5 text-emerald-700 font-black">
                    <CheckCircle2 className="w-5 h-5 shrink-0 text-emerald-600" />
                    This column is clean — no action required.
                  </div>
                  <p className="text-sm text-emerald-600 mt-2 ml-7 leading-relaxed">
                    It passed all validation checks and is ready for the next step. You may continue without making any changes.
                  </p>
                </div>
              ) : (
                <div className="bg-white rounded-2xl border border-slate-200 p-5 space-y-5">

                  {/* Blue optional banner */}
                  {selectedValidationColumn.status === "blue" && (
                    <div className="flex items-start gap-2.5 bg-blue-50 border border-blue-200 rounded-xl px-4 py-3 text-sm text-blue-800">
                      <div className="w-2 h-2 rounded-full bg-blue-400 mt-1 shrink-0" />
                      <span><span className="font-black">Optional — </span>This column is usable as-is. The suggestions below are optional. You can continue without applying them.</span>
                    </div>
                  )}

                  {/* Fix invalid values (numerical) */}
                  {selectedValidationColumn.kind === "numerical" && selectedValidationColumn.invalid_count > 0 && (
                    <div>
                      <div className="text-xs font-black uppercase text-slate-400 tracking-wider mb-3">
                        Fix Invalid Values <span className="text-slate-500 normal-case font-bold">({selectedValidationColumn.invalid_count} affected)</span>
                      </div>
                      <div className="flex flex-wrap gap-2">
                        <button
                          onClick={() => handleApplyNumericAction(selectedValidationColumn.name, "set_invalid_to_missing")}
                          disabled={!!activeValidationAction}
                          className="px-4 py-2.5 rounded-xl bg-amber-50 text-amber-800 border border-amber-200 text-base font-bold cursor-pointer transition-all duration-150 hover:bg-amber-100 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed"
                        >
                          Mark as Missing
                        </button>
                        <button
                          onClick={() => handleApplyNumericAction(selectedValidationColumn.name, "replace_invalid_with_mean")}
                          disabled={!!activeValidationAction}
                          className="px-4 py-2.5 rounded-xl bg-blue-50 text-blue-800 border border-blue-200 text-base font-bold cursor-pointer transition-all duration-150 hover:bg-blue-100 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed"
                        >
                          Replace with Mean
                        </button>
                        <button
                          onClick={() => handleApplyNumericAction(selectedValidationColumn.name, "replace_invalid_with_median")}
                          disabled={!!activeValidationAction}
                          className="px-4 py-2.5 rounded-xl bg-blue-50 text-blue-800 border border-blue-200 text-base font-bold cursor-pointer transition-all duration-150 hover:bg-blue-100 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed"
                        >
                          Replace with Median
                        </button>
                        <div className="flex items-stretch rounded-xl border border-blue-200 overflow-hidden bg-blue-50">
                          <button
                            onClick={() => handleApplyNumericAction(selectedValidationColumn.name, "replace_invalid_with_constant", invalidConstantValue)}
                            disabled={!!activeValidationAction}
                            className="px-4 py-2.5 text-blue-800 text-sm font-bold cursor-pointer transition-all duration-150 hover:bg-blue-100 active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed"
                          >
                            Replace with Constant:
                          </button>
                          <input
                            type="number"
                            value={invalidConstantValue}
                            onChange={(e) => setInvalidConstantValue(e.target.value)}
                            className="border-l border-blue-200 bg-white px-3 w-24 text-sm font-bold text-slate-700 focus:outline-none focus:ring-2 focus:ring-indigo-200"
                            placeholder="0"
                          />
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Handle outliers (numerical) */}
                  {selectedValidationColumn.kind === "numerical" && selectedValidationColumn.outlier_count > 0 && (
                    <div data-tour="validation-outlier-actions">
                      <div className="text-xs font-black uppercase text-slate-400 tracking-wider mb-3">
                        Handle Outliers <span className="text-slate-500 normal-case font-bold">({selectedValidationColumn.outlier_count} detected)</span>
                      </div>
                      <div className="flex flex-wrap gap-2">
                        <button
                          onClick={() => handleApplyOutlierAction(selectedValidationColumn.name, "set_outliers_to_missing")}
                          disabled={!!activeValidationAction}
                          className={`px-4 py-2.5 rounded-xl border text-base font-bold cursor-pointer transition-all duration-150 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed ${
                            activeValidationAction === `${selectedValidationColumn.name}-set_outliers_to_missing`
                              ? "bg-amber-200 text-amber-900 border-amber-300"
                              : "bg-amber-50 text-amber-800 border-amber-200 hover:bg-amber-100"
                          }`}
                        >
                          {activeValidationAction === `${selectedValidationColumn.name}-set_outliers_to_missing` ? "Applying…" : "Mark as Missing"}
                        </button>
                        <button
                          onClick={() => handleApplyOutlierAction(selectedValidationColumn.name, "replace_outliers_with_mean")}
                          disabled={!!activeValidationAction}
                          className={`px-4 py-2.5 rounded-xl border text-base font-bold cursor-pointer transition-all duration-150 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed ${
                            activeValidationAction === `${selectedValidationColumn.name}-replace_outliers_with_mean`
                              ? "bg-blue-200 text-blue-900 border-blue-300"
                              : "bg-blue-50 text-blue-800 border-blue-200 hover:bg-blue-100"
                          }`}
                        >
                          {activeValidationAction === `${selectedValidationColumn.name}-replace_outliers_with_mean` ? "Applying…" : "Replace with Mean"}
                        </button>
                        <button
                          onClick={() => handleApplyOutlierAction(selectedValidationColumn.name, "replace_outliers_with_median")}
                          disabled={!!activeValidationAction}
                          className={`px-4 py-2.5 rounded-xl border text-base font-bold cursor-pointer transition-all duration-150 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed ${
                            activeValidationAction === `${selectedValidationColumn.name}-replace_outliers_with_median`
                              ? "bg-blue-200 text-blue-900 border-blue-300"
                              : "bg-blue-50 text-blue-800 border-blue-200 hover:bg-blue-100"
                          }`}
                        >
                          {activeValidationAction === `${selectedValidationColumn.name}-replace_outliers_with_median` ? "Applying…" : "Replace with Median"}
                        </button>
                        <div className={`flex items-stretch rounded-xl border overflow-hidden transition-colors ${
                          activeValidationAction === `${selectedValidationColumn.name}-replace_outliers_with_constant`
                            ? "bg-blue-200 border-blue-300" : "bg-blue-50 border-blue-200"
                        }`}>
                          <button
                            onClick={() => handleApplyOutlierAction(selectedValidationColumn.name, "replace_outliers_with_constant", outlierConstantValue)}
                            disabled={!!activeValidationAction}
                            className="px-4 py-2.5 text-blue-800 text-sm font-bold cursor-pointer transition-all duration-150 hover:bg-blue-100 active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed"
                          >
                            {activeValidationAction === `${selectedValidationColumn.name}-replace_outliers_with_constant` ? "Applying…" : "Replace with Constant:"}
                          </button>
                          <input
                            type="number"
                            value={outlierConstantValue}
                            onChange={(e) => setOutlierConstantValue(e.target.value)}
                            className="border-l border-blue-200 bg-white px-3 w-24 text-sm font-bold text-slate-700 focus:outline-none focus:ring-2 focus:ring-indigo-200"
                            placeholder="0"
                          />
                        </div>
                        <button
                          onClick={() => handleApplyOutlierAction(selectedValidationColumn.name, "keep_as_is")}
                          disabled={!!activeValidationAction}
                          className={`px-4 py-2.5 rounded-xl border text-base font-bold cursor-pointer transition-all duration-150 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed ${
                            activeValidationAction === `${selectedValidationColumn.name}-keep_as_is`
                              ? "bg-slate-200 text-slate-900 border-slate-300"
                              : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                          }`}
                        >
                          {activeValidationAction === `${selectedValidationColumn.name}-keep_as_is` ? "Applying…" : "Keep As-Is (no change)"}
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Categorical — convert to numeric */}
                  {selectedValidationColumn.kind === "categorical" && selectedValidationColumn.can_convert_to_numeric && (
                    <div data-tour="convert-to-numeric-action">
                      <div className="text-xs font-black uppercase text-slate-400 tracking-wider mb-3">Encoding</div>
                      <button
                        onClick={() => handleOpenEncodeDialog(selectedValidationColumn.name)}
                        disabled={!!activeValidationAction}
                        className="px-4 py-2.5 rounded-xl bg-indigo-50 text-indigo-700 border border-indigo-200 text-base font-bold cursor-pointer transition-all duration-150 hover:bg-indigo-100 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed"
                      >
                        Convert to Numeric
                      </button>
                    </div>
                  )}

                  {/* Categorical — apply suggested fixes (blue only) */}
                  {selectedValidationColumn.kind === "categorical" && selectedValidationColumn.status === "blue" && (
                    <div>
                      <div className="text-xs font-black uppercase text-slate-400 tracking-wider mb-3">Text Cleaning</div>
                      <button
                        onClick={() => handleApplySuggestedFixes(selectedValidationColumn.name, ["trim_spaces", "lowercase", "collapse_spaces", "normalize_empty_to_nan"])}
                        disabled={!!activeValidationAction}
                        className="px-4 py-2.5 rounded-xl bg-blue-50 text-blue-800 border border-blue-200 text-base font-bold cursor-pointer transition-all duration-150 hover:bg-blue-100 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed"
                      >
                        Apply Suggested Fixes
                      </button>
                      <p className="text-xs text-slate-400 mt-2">Trims spaces, normalizes case, collapses repeated whitespace, and converts empty strings to missing.</p>
                    </div>
                  )}

                  {/* Delete column — RED: inside actions as required fix; BLUE: secondary danger section */}
                  {selectedValidationColumn.status === "red" && (
                    <div className="pt-3 border-t border-slate-100">
                      <div className="text-xs font-black uppercase text-red-400 tracking-wider mb-3">Remove Column</div>
                      <button
                        onClick={() => handleAskDeleteColumn(selectedValidationColumn.name)}
                        disabled={!!activeValidationAction}
                        className="px-4 py-2.5 rounded-xl bg-red-50 text-red-700 border border-red-200 text-base font-bold cursor-pointer transition-all duration-150 hover:bg-red-100 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed"
                      >
                        Remove This Column
                      </button>
                    </div>
                  )}
                  {selectedValidationColumn.status === "blue" && (
                    <div className="pt-3 border-t border-slate-100">
                      <p className="text-xs text-slate-400 mb-2">If you prefer to remove this column entirely:</p>
                      <button
                        onClick={() => handleAskDeleteColumn(selectedValidationColumn.name)}
                        disabled={!!activeValidationAction}
                        className="px-4 py-2 rounded-xl bg-white text-slate-500 border border-slate-200 text-sm font-bold cursor-pointer transition-all duration-150 hover:bg-red-50 hover:text-red-600 hover:border-red-200 hover:-translate-y-0.5 active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed"
                      >
                        Remove Column
                      </button>
                    </div>
                  )}

                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {deleteConfirm.open && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl w-full max-w-md shadow-2xl overflow-hidden">
            <div className="p-6 border-b bg-slate-50">
              <h3 className="text-xl font-black text-slate-800">Delete Column</h3>
            </div>

            <div className="p-6 space-y-4">
              <p className="text-slate-600">
                Are you sure you want to delete <span className="font-black">{columns.find(c => c.name === deleteConfirm.column)?.display_name || deleteConfirm.column}</span>?
              </p>

              <div className="flex justify-end gap-3">
                <button
                  onClick={() => setDeleteConfirm({ open: false, column: "" })}
                  className="px-5 py-2 rounded-xl border border-slate-200 font-bold text-slate-700 transition-all duration-150 cursor-pointer hover:bg-slate-50 hover:shadow-md hover:-translate-y-0.5 active:scale-95"
                >
                  Cancel
                </button>

                <button
                  onClick={handleConfirmDeleteColumn}
                  className="px-5 py-2 rounded-xl bg-red-600 text-white font-bold transition-all duration-150 cursor-pointer hover:bg-red-700 hover:shadow-md hover:-translate-y-0.5 active:scale-95"
                >
                  Delete
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {encodeDialog.open && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div data-tour="encoding-mapping-dialog" className="bg-white rounded-2xl w-full max-w-2xl max-h-[90vh] overflow-hidden shadow-2xl flex flex-col">
            <div className="p-6 border-b bg-slate-50 flex justify-between items-center">
              <h3 className="text-xl font-black text-slate-800">
                Convert "{columns.find(c => c.name === encodeDialog.column)?.display_name || encodeDialog.column}" to Numeric
              </h3>
              <button
                onClick={() =>
                  setEncodeDialog({
                    open: false,
                    column: "",
                    categories: [],
                    supportsBinary: false,
                    warning: "",
                    mode: "auto",
                    positiveCategories: [],
                  })
                }
                className="p-2 hover:bg-red-50 text-red-500 rounded-full"
              >
                <X />
              </button>
            </div>

            <div className="p-6 space-y-6 overflow-y-auto">

              {/* Conversion mode selector */}
              <div>
                <div className="text-base font-black text-slate-700 mb-3">Conversion Mode</div>
                <div className="flex flex-wrap gap-4">
                  <label className="flex items-center gap-2.5 cursor-pointer">
                    <input
                      type="radio"
                      checked={encodeDialog.mode === "auto"}
                      onChange={() =>
                        setEncodeDialog((prev) => ({ ...prev, mode: "auto", positiveCategories: [] }))
                      }
                      disabled={isApplyingEncoding}
                    />
                    <span className="text-base font-bold text-slate-700">Auto numeric mapping</span>
                  </label>
                  {encodeDialog.supportsBinary && (
                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="radio"
                        checked={encodeDialog.mode === "binary"}
                        onChange={() =>
                          setEncodeDialog((prev) => ({ ...prev, mode: "binary", positiveCategories: [] }))
                        }
                        disabled={isApplyingEncoding}
                      />
                      <span className="text-base font-bold text-slate-700">Binary mapping (0/1)</span>
                    </label>
                  )}
                </div>
              </div>

              {encodeDialog.warning && (
                <div className="rounded-2xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm font-bold text-amber-800">
                  {encodeDialog.warning}
                </div>
              )}

              {/* Auto mapping preview — shows the exact numeric values the backend will assign */}
              {encodeDialog.mode === "auto" && (
                <div>
                  <div className="text-base font-black text-slate-700 mb-3">Encoding Preview</div>
                  <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                    <div className="text-xs font-black uppercase text-slate-400 tracking-wider mb-3">
                      Category → Numeric Value (exact mapping)
                    </div>
                    <div className={`grid grid-cols-1 sm:grid-cols-2 gap-2 ${encodeDialog.categories.length > 9 ? "max-h-72 overflow-y-auto pr-1" : ""}`}>
                      {getCompactEncodingPreview(encodeDialog.categories).map((item, idx) => (
                        item.type === "ellipsis" ? (
                          <div key="encoding-ellipsis" className="sm:col-span-2 flex items-center justify-center bg-white/70 border border-dashed border-slate-200 rounded-xl px-3 py-2 text-sm font-black text-slate-400">
                            ... {item.hiddenCount} categories hidden in preview ...
                          </div>
                        ) : (
                          <div key={`${String(item.cat)}-${item.idx}-${idx}`} className="flex items-center justify-between bg-white border border-slate-200 rounded-xl px-3 py-2">
                            <span className="text-sm font-bold text-slate-700 truncate">{item.cat === null || item.cat === "" ? "(empty)" : String(item.cat)}</span>
                            <span className="text-base font-black text-indigo-600 ml-2 shrink-0">→ {item.idx}</span>
                          </div>
                        )
                      ))}
                    </div>
                    <p className="text-xs text-slate-400 mt-3 leading-relaxed">
                      Categories are assigned numeric values in the order shown (0, 1, 2, …). This matches the exact encoding the backend will apply.
                    </p>
                  </div>
                </div>
              )}

              {/* Binary mode — choose which categories become 1 */}
              {encodeDialog.mode === "binary" && (
                <div data-tour="binary-mapping-section">
                  <div className="text-base font-black text-slate-700 mb-3">
                    Choose categories that should become <span className="text-indigo-600">1</span>
                    <span className="text-slate-400 font-bold ml-2 text-sm">(all others → 0)</span>
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                    {encodeDialog.categories.map((cat) => {
                      const checked = encodeDialog.positiveCategories.includes(cat);
                      return (
                        <label
                          key={cat}
                          className="flex items-center gap-2.5 p-3 rounded-xl border border-slate-200 hover:bg-slate-50 cursor-pointer text-base"
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={isApplyingEncoding}
                            onChange={(e) => {
                              setEncodeDialog((prev) => ({
                                ...prev,
                                positiveCategories: e.target.checked
                                  ? [...prev.positiveCategories, cat]
                                  : prev.positiveCategories.filter((x) => x !== cat),
                              }));
                            }}
                          />
                          <span className="font-bold text-slate-700">{cat === null || cat === "" ? "(empty)" : String(cat)}</span>
                          <span className="ml-auto font-black text-indigo-600 text-sm">{checked ? "→ 1" : "→ 0"}</span>
                        </label>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Footer actions */}
              <div className="flex justify-end gap-3 pt-4 border-t border-slate-100 bg-white sticky bottom-0">
                <button
                  disabled={isApplyingEncoding}
                  onClick={() =>
                    setEncodeDialog({
                      open: false,
                      column: "",
                    categories: [],
                    supportsBinary: false,
                    warning: "",
                    mode: "auto",
                    positiveCategories: [],
                    })
                  }
                  className="px-5 py-2.5 rounded-xl border border-slate-200 text-base font-bold text-slate-600 cursor-pointer transition-all duration-150 hover:bg-slate-50 hover:-translate-y-0.5 hover:shadow-md active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  Cancel
                </button>
                <button
                  disabled={isApplyingEncoding}
                  onClick={handleApplyEncoding}
                  className="px-5 py-2.5 rounded-xl bg-indigo-600 text-white text-base font-bold cursor-pointer transition-all duration-150 hover:bg-indigo-700 hover:-translate-y-0.5 hover:shadow-lg shadow-indigo-200 active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-2"
                >
                  {isApplyingEncoding ? (
                    <>
                      <RefreshCw className="w-4 h-4 animate-spin" />
                      Applying…
                    </>
                  ) : (
                    "Apply Encoding"
                  )}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
      {/* ============================================ */}
      {/* MANUAL FEATURE PICKER MODAL                 */}
      {/* ============================================ */}
      {manualPickerOpen && featureAnalysis && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl w-full max-w-4xl max-h-[92vh] overflow-hidden flex flex-col shadow-2xl animate-in zoom-in duration-300">
            
            {/* HEADER */}
            <div className="p-6 border-b bg-slate-50 flex justify-between items-start gap-4 flex-wrap">
              <div>
                <h3 className="text-xl font-black flex items-center gap-2 text-slate-800">
                  <Sparkles className="text-violet-600" /> 
                  {manualPickerModel
                    ? `Select Features — ${manualPickerModel}`
                    : "Select Features (General)"}
                </h3>
                <p className="text-xs text-slate-500 mt-1">
                  {manualPickerModel
                    ? "These features will be used only for this model."
                    : "These features will be used for all selected models."}
                </p>
              </div>

              <button
                onClick={handleCloseManualPicker}
                className="p-2 hover:bg-red-50 text-red-500 rounded-full transition-colors"
              >
                <X />
              </button>
            </div>

            {/* QUICK ACTIONS BAR */}
            <div className="p-4 border-b bg-white flex flex-wrap items-center gap-3">
              <button
                onClick={pickerSelectAll}
                className="text-xs font-bold px-3 py-2 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 transition-all"
              >
                ✓ Select All ({featureAnalysis.ranked_features?.length || 0})
              </button>

              <div className="flex items-center gap-2 bg-slate-100 rounded-lg px-2 py-1">
                <span className="text-xs font-bold text-slate-700">Top</span>
                <input
                  type="number"
                  min="1"
                  max={featureAnalysis.ranked_features?.length || 100}
                  value={manualPickerTopX}
                  onChange={(e) => setManualPickerTopX(e.target.value)}
                  className="w-16 bg-white border border-slate-200 rounded px-2 py-1 text-xs font-bold text-center"
                />
                <button
                  onClick={pickerSelectTopX}
                  className="text-xs font-bold px-3 py-1 rounded-lg bg-violet-600 hover:bg-violet-700 text-white transition-all"
                >
                  Apply
                </button>
              </div>

              <button
                onClick={pickerClearAll}
                className="text-xs font-bold px-3 py-2 rounded-lg bg-rose-100 hover:bg-rose-200 text-rose-700 transition-all"
              >
                ✗ Clear All
              </button>

              <span className="ml-auto text-xs font-bold text-slate-600">
                Selected: <span className="text-violet-700">{manualPickerSelected.length}</span> / {featureAnalysis.ranked_features?.length || 0}
              </span>
            </div>

            {/* FEATURES LIST */}
            <div className="overflow-auto flex-1 p-4 bg-white">
              <div className="space-y-1">
                {(featureAnalysis.ranked_features || []).map((f) => {
                  const checked = manualPickerSelected.includes(f.name);

                  return (
                    <label
                      key={f.name}
                      className={`flex items-center justify-between gap-3 p-3 rounded-xl border cursor-pointer transition-all ${
                        checked
                          ? "bg-violet-50 border-violet-300"
                          : "bg-white border-slate-200 hover:bg-slate-50"
                      }`}
                    >
                      <div className="flex items-center gap-3 flex-1 min-w-0">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => togglePickerFeature(f.name)}
                          className="w-4 h-4"
                        />
                        <span className="text-[10px] font-black px-2 py-0.5 rounded-full bg-violet-100 text-violet-700 whitespace-nowrap">
                          #{f.rank}
                        </span>
                        <span className="font-bold text-slate-800 truncate">
                          {f.display_name || f.name}
                        </span>
                      </div>
                      <span className="text-xs text-slate-500 whitespace-nowrap">
                        Score: {f.score?.toFixed(4) || "N/A"}
                      </span>
                    </label>
                  );
                })}
              </div>
            </div>

            {/* APPLY TO OTHERS — only in advanced mode */}
            {manualPickerModel && featureStrategy === "advanced" && selectedModels.length > 1 && (
              <div className="p-4 border-t bg-amber-50">
                <div className="flex items-center gap-2 mb-3">
                  <Sparkles className="w-4 h-4 text-amber-600" />
                  <h5 className="text-sm font-black text-amber-800 uppercase tracking-tight">
                    Apply this selection to others (optional)
                  </h5>
                </div>

                <p className="text-xs text-amber-700 mb-3">
                  Save time by applying the same features to other models.
                </p>

                <div className="flex flex-wrap gap-2 max-h-32 overflow-y-auto">
                  {selectedModels
                    .filter((m) => m !== manualPickerModel)
                    .map((otherModel) => {
                      const checked = applyToOthersTargets.includes(otherModel);
                      return (
                        <label
                          key={otherModel}
                          className={`flex items-center gap-2 px-3 py-2 rounded-lg cursor-pointer transition-all border ${
                            checked
                              ? "bg-amber-200 border-amber-400 text-amber-900"
                              : "bg-white border-amber-200 text-amber-700 hover:bg-amber-100"
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleApplyToOthersTarget(otherModel)}
                            className="w-3 h-3"
                          />
                          <span className="text-xs font-bold">{otherModel}</span>
                        </label>
                      );
                    })}
                </div>

                {applyToOthersTargets.length > 0 && (
                  <p className="text-xs font-bold text-amber-800 mt-2">
                    ⚡ Will apply to: {applyToOthersTargets.join(", ")}
                  </p>
                )}
              </div>
            )}

            {/* FOOTER */}
            <div className="p-4 border-t bg-slate-50 flex items-center justify-between gap-4 flex-wrap">
              <div className="text-xs text-slate-600 font-bold">
                {manualPickerSelected.length === 0 ? (
                  <span className="text-rose-600">⚠ No features selected</span>
                ) : (
                  <span className="text-emerald-700">
                    ✓ {manualPickerSelected.length} feature{manualPickerSelected.length !== 1 ? "s" : ""} ready
                    {applyToOthersTargets.length > 0 && (
                      <span className="text-amber-700">
                        {" "}+ apply to {applyToOthersTargets.length} other model{applyToOthersTargets.length !== 1 ? "s" : ""}
                      </span>
                    )}
                  </span>
                )}
              </div>

              <div className="flex gap-3">
                <button
                  onClick={handleCloseManualPicker}
                  className="px-5 py-2 rounded-xl border border-slate-300 font-bold text-slate-700 hover:bg-slate-100 transition-all"
                >
                  CANCEL
                </button>

                <button
                  onClick={handleApplyManualPicker}
                  disabled={manualPickerSelected.length === 0}
                  className={`px-5 py-2 rounded-xl font-black text-white transition-all ${
                    manualPickerSelected.length === 0
                      ? "bg-violet-400 cursor-not-allowed"
                      : "bg-violet-600 hover:bg-violet-700"
                  }`}
                >
                  APPLY SELECTION
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
      {/* Enhanced Professional Navbar */}
      <nav className="z-[60] bg-white border-b border-slate-200 px-8 py-3 flex items-center justify-between shadow-sm backdrop-blur-md bg-white/90">
        
        {/* 1. Brand Identity - Vertically Aligned */}
        <div
          onClick={() => setStep(1)}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              setStep(1);
            }
          }}
          className="flex items-center gap-3 shrink-0 group cursor-pointer w-48"
        >
          <div className="relative">
            <div className="absolute -inset-1 bg-gradient-to-r from-indigo-500 to-violet-500 rounded-xl blur opacity-20 group-hover:opacity-40 transition duration-500"></div>
            <div className="relative w-10 h-10 bg-gradient-to-br from-indigo-600 to-violet-700 rounded-xl flex items-center justify-center shadow-md">
              {/* Premium ApherAI Pro SVG Logo */}
              <svg 
                viewBox="0 0 40 40" 
                fill="none" 
                xmlns="http://www.w3.org/2000/svg" 
                className="w-7 h-7 transform group-hover:rotate-180 transition-transform duration-700 ease-in-out"
              >
                {/* Outer Glowing Hexagon */}
                <path 
                  d="M20 2L4 11V29L20 38L36 29V11L20 2Z" 
                  stroke="url(#apher-gradient)" 
                  strokeWidth="2.5" 
                  strokeLinecap="round" 
                  strokeLinejoin="round"
                />
                
                {/* Inner Core Solid Hexagon */}
                <path 
                  d="M20 10L12 14.5V25.5L20 30L28 25.5V14.5L20 10Z" 
                  fill="url(#apher-gradient)" 
                  fillOpacity="0.8"
                />
                
                {/* Center AI Node */}
                <circle cx="20" cy="20" r="3.5" fill="#ffffff" className="animate-pulse" />
                
                {/* Network Connections */}
                <path d="M20 2V10M20 30V38M4 11L12 14.5M36 29L28 25.5M36 11L28 14.5M4 29L12 25.5" stroke="url(#apher-gradient)" strokeWidth="2" strokeLinecap="round"/>

                {/* Gradients Definitions */}
                <defs>
                  <linearGradient id="apher-gradient" x1="4" y1="2" x2="36" y2="38" gradientUnits="userSpaceOnUse">
                    <stop stopColor="#ffffff" /> {/* White start */}
                    <stop offset="0.5" stopColor="#e0e7ff" /> {/* Light Indigo */}
                    <stop offset="1" stopColor="#a5b4fc" /> {/* Deeper Indigo */}
                  </linearGradient>
                </defs>
              </svg>
            </div>
          </div>
          <div className="flex flex-col">
            <span className="text-2xl font-black tracking-tight text-slate-800 flex items-center leading-none">
              Apher<span className="bg-clip-text text-transparent bg-gradient-to-r from-indigo-600 to-violet-600">AI</span>
              <span className="ml-2 px-1.5 py-0.5 bg-indigo-50 text-indigo-600 text-[10px] font-bold uppercase tracking-wider rounded border border-indigo-100">
                Pro
              </span>
            </span>
          </div>
        </div>

        {/* 2. Horizontal Stepper — Compact & Lowered for better alignment */}
        <div className="flex-1 flex items-center justify-center pt-2"> {/* Added pt-2 to lower the steps */}
          <div className="flex items-center">
            {[
              { num: 1, label: "Uploading" },
              { num: 2, label: "Validation" },
              { num: 3, label: "Data Preparation" },
              { num: 4, label: "Training Setup" },
              { num: 5, label: "Optimization & Training" },
              { num: 6, label: "Results & Test" },
              { num: 7, label: "Explain Models" },
              { num: 8, label: "Workflow Review" },
            ].map((s, idx, arr) => (
              <React.Fragment key={s.num}>
                {/* Step Container - Reduced min-w for compactness */}
                <div className="flex flex-col items-center min-w-[55px]">
                  {/* Step Circle - Completed steps now use Indigo color */}
                  <div className={`w-8 h-8 rounded-full flex items-center justify-center text-xs font-black transition-all duration-300 ${
                    s.num === step
                      ? "bg-indigo-600 text-white ring-[3px] ring-indigo-100 shadow-md scale-110"
                      : s.num < step
                      ? "bg-indigo-500 text-white shadow-sm" // Changed from emerald to indigo
                      : "bg-white border-[1.5px] border-slate-200 text-slate-400"
                  }`}>
                    {s.num < step ? (
                      <CheckCircle2 size={16} strokeWidth={3} />
                    ) : s.num}
                  </div>

                  {/* Step Label */}
                  <div className={`mt-2 text-[9px] font-bold uppercase tracking-tight transition-colors duration-300 ${
                    s.num === step 
                      ? "text-indigo-700 font-black" 
                      : s.num < step 
                      ? "text-indigo-500" // Matching label color to indigo
                      : "text-slate-400"
                  }`}>
                    {s.label}
                  </div>
                </div>

                {/* Connecting Line - Reduced width to bring items closer */}
                {idx < arr.length - 1 && (
                  <div className={`w-6 h-[2px] mb-5 mx-0.5 rounded-full transition-colors duration-300 ${
                    s.num < step ? "bg-indigo-300" : "bg-slate-200"
                  }`} />
                )}
              </React.Fragment>
            ))}
          </div>
        </div>
        <div className="w-48 hidden md:flex justify-end shrink-0">

        </div>

      </nav>
        

      <main className="max-w-6xl mx-auto py-12 px-6">
        {/* STEP 1 — Upload */}
        {step === 1 && (
          <div className="min-h-[76vh] flex items-center justify-center py-8">
            <div className="w-full max-w-3xl">

              {/* Page header */}
              <div className="text-center mb-8">
                <h1 className="text-4xl font-black text-slate-900 mb-3 tracking-tight">
                  Start with your dataset
                </h1>
                <p className="text-slate-500 text-base max-w-lg mx-auto leading-relaxed">
                  Upload any labeled tabular dataset. ApherAI will guide you through
                  validation, cleaning, feature selection, model training, and explainability.
                </p>
              </div>

              {/* Upload card */}
              <div className="bg-white rounded-3xl shadow-xl border border-slate-100 overflow-hidden">

                {/* Drop zone */}
                <div
                  data-tour="upload-area"
                  onDragOver={handleDragOver}
                  onDragLeave={handleDragLeave}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                  className={`relative cursor-pointer border-2 border-dashed m-6 rounded-2xl p-14 text-center select-none transition-all duration-300 ${
                    isDragOver
                      ? "border-indigo-400 bg-indigo-50/80 scale-[1.015] shadow-inner ring-4 ring-indigo-100"
                      : file
                      ? "border-emerald-400 bg-emerald-50"
                      : "border-slate-200 bg-slate-50 hover:border-indigo-300 hover:bg-indigo-50/30 hover:scale-[1.005] hover:shadow-sm"
                  }`}
                >
                  {/* Hidden native file input */}
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".csv,.xlsx,.xls"
                    onChange={(e) => setFile(e.target.files?.[0] || null)}
                    className="hidden"
                  />

                  {file ? (
                    // File selected state
                    <div>
                      <div className="w-16 h-16 bg-emerald-100 rounded-2xl flex items-center justify-center mx-auto mb-4">
                        <CheckCircle2 className="w-8 h-8 text-emerald-600" />
                      </div>
                      <div className="text-xl font-black text-slate-800 mb-1 truncate max-w-sm mx-auto">
                        {file.name}
                      </div>
                      <div className="text-sm text-slate-500 mb-4">
                        {(file.size / 1024).toFixed(0)} KB &mdash; ready to analyze
                      </div>
                      <button
                        onClick={(e) => { e.stopPropagation(); setFile(null); }}
                        className="text-xs text-slate-400 hover:text-red-500 font-bold transition-colors underline underline-offset-2"
                      >
                        Remove file
                      </button>
                    </div>
                  ) : (
                    // Empty / drag-over state
                    <div>
                      <div className={`w-16 h-16 rounded-2xl flex items-center justify-center mx-auto mb-5 transition-all duration-300 ${
                        isDragOver ? "bg-indigo-100 scale-110" : "bg-slate-100"
                      }`}>
                        <Upload className={`w-7 h-7 transition-all duration-300 ${
                          isDragOver ? "text-indigo-600 -translate-y-0.5" : "text-slate-400"
                        }`} />
                      </div>
                      {isDragOver ? (
                        <div className="text-lg font-black text-indigo-600 animate-pulse">
                          Drop your file here
                        </div>
                      ) : (
                        <>
                          <div className="text-lg font-black text-slate-700 mb-2">
                            Drag &amp; drop your dataset here
                          </div>
                          <div className="text-slate-400 text-sm mb-5">
                            or click anywhere in this area to browse
                          </div>
                          <div className="inline-flex items-center gap-2 text-xs text-slate-500 bg-white border border-slate-200 rounded-full px-4 py-1.5 font-bold shadow-sm">
                            CSV &nbsp;·&nbsp; XLSX &nbsp;·&nbsp; XLS
                          </div>
                        </>
                      )}
                    </div>
                  )}
                </div>

                {/* Analyze button + guidance chips */}
                <div className="px-6 pb-6">
                  <button
                    data-tour="upload-button"
                    onClick={handleUpload}
                    disabled={!file || loading}
                    className={`w-full py-4 rounded-2xl font-black text-lg flex justify-center items-center gap-3 transition-all duration-200 ${
                      file && !loading
                        ? "bg-indigo-600 hover:bg-indigo-700 text-white shadow-lg shadow-indigo-200 hover:shadow-indigo-300 hover:-translate-y-0.5"
                        : "bg-slate-100 text-slate-400 cursor-not-allowed"
                    }`}
                  >
                    {loading ? (
                      <>
                        <RefreshCw className="w-5 h-5 animate-spin" />
                        Analyzing dataset…
                      </>
                    ) : (
                      <>
                        Analyze Dataset
                        <ArrowRight className="w-5 h-5" />
                      </>
                    )}
                  </button>

                  
                </div>
              </div>

            </div>
          </div>
        )}
        {step === 2 && (
          <div className="space-y-5 animate-in fade-in slide-in-from-right-4 duration-500">

            {/* Header row */}
            <div className="bg-white rounded-2xl border border-slate-100 shadow-sm p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
              <div>
                  <h2 className="text-2xl font-black text-slate-800 tracking-tight">Data Validation</h2>
                  <p className="text-slate-500 text-[15px] mt-1 leading-relaxed">Review each column before proceeding. Red columns must be resolved first.</p>
              </div>
              <div className="flex items-center gap-2.5 flex-wrap shrink-0">
                <button
                  onClick={() => setStep(1)}
                  className="flex items-center gap-2 bg-white text-slate-700 px-6 py-2.5 rounded-xl font-black border border-slate-200 hover:bg-slate-50 hover:border-slate-300 transition-all text-[17px] shadow-sm"
                >
                  <ArrowLeft className="w-5 h-5" /> Back 
                </button>
                {!(validationData?.features || []).length && (
                <button
                  onClick={fetchValidationOverview}
                  disabled={isLoadingValidation}
                  className="flex items-center gap-2 bg-white text-slate-600 px-6 py-2.5 rounded-xl font-black border border-slate-200 hover:bg-slate-50 transition-all text-[17px] shadow-sm"
                >
                  <RefreshCw className={`w-5 h-5 ${isLoadingValidation ? "animate-spin" : ""}`} />
                  Refresh
                </button>
                )}
                <button
                  onClick={() => setValidationOnlyBlocking((p) => !p)}
                  className={`flex items-center gap-2 px-6 py-2.5 rounded-xl font-black border transition-all text-[17px] shadow-sm ${
                    validationOnlyBlocking
                      ? "bg-red-50 border-red-200 text-red-700 hover:bg-red-100"
                      : "bg-white border-slate-200 text-slate-600 hover:bg-slate-50"
                  }`}
                >
                  {validationOnlyBlocking ? "Show All Columns" : "Show Blocking Only"}
                </button>
                <button
                    data-tour="validation-continue"
                  onClick={() => setStep(3)}
                  disabled={!validationData?.gate?.can_continue}
                  className={`flex items-center gap-2 px-6 py-2.5 rounded-xl font-black text-[17px] transition-all ${
                    validationData?.gate?.can_continue
                      ? "bg-emerald-600 text-white hover:bg-emerald-700 shadow-md shadow-emerald-200 hover:-translate-y-0.5"
                      : "bg-emerald-600/30 text-white cursor-not-allowed"
                  }`}
                >
                  Data Preparation <ArrowRight className="w-5 h-5" />
                </button>
              </div>
            </div>

            {/* Color legend */}
              <div data-tour="validation-legend" className="bg-white rounded-2xl border border-slate-100 shadow-sm px-5 py-4">
              <div className="text-xs font-black uppercase tracking-widest text-slate-400 mb-3">Column Status Guide</div>
              <div className="flex flex-col sm:flex-row gap-4">
                <div className="flex items-start gap-2.5 flex-1">
                  <div className="w-3 h-3 rounded-full bg-red-500 mt-0.5 shrink-0" />
                  <div>
                    <div className="text-base font-black text-red-700">Red — Blocking</div>
                    <div className="text-[15px] text-slate-500 leading-relaxed">Critical issues (invalid values, incompatible types) that must be fixed or the column removed before you can continue.</div>
                  </div>
                </div>
                <div className="flex items-start gap-2.5 flex-1">
                  <div className="w-3 h-3 rounded-full bg-blue-500 mt-0.5 shrink-0" />
                  <div>
                    <div className="text-base font-black text-blue-700">Blue — Suggestions</div>
                    <div className="text-[15px] text-slate-500 leading-relaxed">Usable column with optional improvements (missing values, encoding). You can proceed or apply the suggestions.</div>
                  </div>
                </div>
                <div className="flex items-start gap-2.5 flex-1">
                  <div className="w-3 h-3 rounded-full bg-emerald-500 mt-0.5 shrink-0" />
                  <div>
                    <div className="text-base font-black text-emerald-700">Green — Clean</div>
                    <div className="text-[15px] text-slate-500 leading-relaxed">Column passed all checks. No action required — ready for the next step.</div>
                  </div>
                </div>
              </div>
            </div>

            {/* Stats strip */}
            {validationData?.summary && (
                <div data-tour="validation-summary" className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-3">
                <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
                  <div className="text-sm font-black uppercase text-slate-400 mb-1.5">Rows</div>
                  <div className="text-3xl font-black text-slate-800">{validationData.summary.row_count}</div>
                </div>
                <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
                  <div className="text-sm font-black uppercase text-slate-400 mb-1.5">Features</div>
                  <div className="text-3xl font-black text-slate-800">{validationData.summary.total_features}</div>
                </div>
                <div data-tour="validation-green-column" className="bg-emerald-50/80 rounded-2xl border border-emerald-200 p-4 shadow-sm ring-1 ring-emerald-100/70">
                  <div className="flex items-center gap-2 mb-1.5">
                    <div className="w-2.5 h-2.5 rounded-full bg-emerald-500 shrink-0 ring-4 ring-emerald-100" />
                    <div className="text-sm font-black uppercase text-emerald-700">Green</div>
                  </div>
                  <div className="text-3xl font-black text-emerald-800">{validationData.summary.green_features}</div>
                </div>
                <div data-tour="validation-blue-column" className="bg-blue-50/80 rounded-2xl border border-blue-200 p-4 shadow-sm ring-1 ring-blue-100/70">
                  <div className="flex items-center gap-2 mb-1.5">
                    <div className="w-2.5 h-2.5 rounded-full bg-blue-500 shrink-0 ring-4 ring-blue-100" />
                    <div className="text-sm font-black uppercase text-blue-700">Blue</div>
                  </div>
                  <div className="text-3xl font-black text-blue-800">{validationData.summary.blue_features}</div>
                </div>
                <div data-tour="validation-red-column" className="bg-rose-50/80 rounded-2xl border border-rose-200 p-4 shadow-sm ring-1 ring-rose-100/70">
                  <div className="flex items-center gap-2 mb-1.5">
                    <div className="w-2.5 h-2.5 rounded-full bg-rose-500 shrink-0 ring-4 ring-rose-100" />
                    <div className="text-sm font-black uppercase text-red-700">Red</div>
                  </div>
                  <div className="text-3xl font-black text-rose-800">{validationData.summary.red_features}</div>
                </div>
                <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm">
                  <div className="text-sm font-black uppercase text-slate-400 mb-1.5">Status</div>
                  <div className={`text-lg font-black leading-tight ${
                    validationData.summary.status === "Blocked"
                      ? "text-red-600"
                      : validationData.summary.status === "Ready with suggestions"
                      ? "text-blue-600"
                      : "text-emerald-600"
                  }`}>
                    {validationData.summary.status}
                  </div>
                </div>
              </div>
            )}

            {/* Blocking gate warning */}
            {validationData?.gate && !validationData.gate.can_continue && (
              <div className="bg-red-50 border border-red-200 rounded-2xl p-5 overflow-hidden">
                <div className="flex items-center gap-2 font-black text-red-700 mb-2">
                  <div className="w-2 h-2 rounded-full bg-red-500 shrink-0" />
                  You cannot continue until all blocking columns are resolved.
                </div>
                <div className="text-[15px] text-red-600 space-y-1 pl-4 min-w-0 max-w-full overflow-hidden">
                  {validationData.gate.blocking_columns.map((b) => (
                    <div key={b.name} className="min-w-0 max-w-full whitespace-normal break-words leading-relaxed overflow-hidden">
                      <span className="font-bold whitespace-normal break-words">{b.name}</span>: {b.reason}
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Feature cards */}
            <div className="space-y-3">
              {(validationOnlyBlocking
                ? (validationData?.features || []).filter((f) => f.is_blocking)
                : (validationData?.features || [])
              ).map((feature) => (
                <div
                  key={feature.namee}
                  className={`rounded-2xl border p-5 transition-all duration-200 ${getValidationRowClasses(feature.status)}`}
                >
                  <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
                    {/* Column info */}
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2.5 mb-2 flex-wrap">
                        <div className={`w-2.5 h-2.5 rounded-full shrink-0 ${
                          feature.status === "red" ? "bg-red-500" : feature.status === "blue" ? "bg-blue-500" : "bg-emerald-500"
                        }`} />
                        <h3 className="text-xl font-black text-slate-800 truncate">{feature.display_name || feature.name}</h3>
                    <span className={`text-xs px-3 py-1 rounded-full font-black uppercase tracking-widest ${
                          feature.status === "red"
                            ? "bg-red-100 text-red-700"
                            : feature.status === "blue"
                            ? "bg-blue-100 text-blue-700"
                            : "bg-emerald-100 text-emerald-700"
                        }`}>
                          {feature.status}
                        </span>
                      </div>
                  <div data-tour="validation-column-stats" className="flex flex-wrap gap-4 text-[15px] text-slate-600">
                        <span><span className="font-bold text-slate-500">Missing:</span> {feature.missing_count}</span>
                        <span><span className="font-bold text-slate-500">Valid:</span> {feature.valid_count}</span>
                        <span><span className="font-bold text-slate-500">Invalid:</span> {feature.invalid_count}</span>
                        <span><span className="font-bold text-slate-500">Unique:</span> {feature.unique_count}</span>
                      </div>
                    </div>

                    {/* Actions */}
                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        onClick={() => openValidationModal(feature)}
                    className={`px-5 py-2.5 rounded-xl text-[15px] font-black transition-all duration-150 hover:-translate-y-0.5 hover:shadow-md active:scale-95 cursor-pointer ${getValidationActionButtonClass(feature.status)}`}
                      >
                        {getValidationActionLabel(feature.status)}
                      </button>
                      <button
                        onClick={() => handleAskDeleteColumn(feature.name)}
                    className={`p-2.5 rounded-xl border transition-all duration-150 hover:-translate-y-0.5 active:scale-95 group cursor-pointer ${
                          feature.status === "red"
                            ? "bg-red-50 border-red-200 hover:bg-red-100"
                            : "bg-white border-slate-200 hover:bg-red-50 hover:border-red-300"
                        }`}
                        title="Remove this column"
                      >
                    <X className={`w-5 h-5 transition-colors ${
                          feature.status === "red" ? "text-red-500" : "text-slate-400 group-hover:text-red-500"
                        }`} />
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>

          </div>
        )}
        {/* STEP 3 */}
        {step === 3 && (
          <div className="space-y-6 animate-in fade-in slide-in-from-right-4 duration-500">
              <div data-tour="imputation-section" className="flex flex-col lg:flex-row lg:justify-between lg:items-start gap-5 bg-white p-6 rounded-2xl border border-slate-100 shadow-sm">
              <div>
                <h2 className="text-2xl font-black text-slate-800 uppercase tracking-tighter text-left">
                  Missing Value Handling
                </h2>
                <p className="text-slate-500 text-[15px] text-left leading-relaxed mt-1 max-w-2xl">
                  Imputation fills missing values so tabular data can be used reliably for modeling. Choose default strategies for all numerical or categorical columns, then adjust individual columns if needed.
                </p>
              </div>

              <div className="flex gap-3 items-center flex-wrap justify-start lg:justify-end">
                <button
                  onClick={() => setStep(2)}
                  className="flex items-center gap-2 bg-white border border-slate-200 px-6 py-2.5 rounded-xl font-black text-[17px] text-slate-700 hover:bg-slate-50 hover:border-slate-300 shadow-sm transition-all hover:-translate-y-0.5 active:scale-95"
                >
                 <ArrowLeft className="w-5 h-5" /> Back 
                </button>

                <button data-tour="imputation-preview"
                  onClick={() => setShowFullPreview(true)}
                  className="flex items-center gap-2 bg-white text-slate-700 px-6 py-2.5 rounded-xl font-black text-[17px] border border-slate-200 hover:bg-slate-50 hover:border-slate-300 transition-all shadow-sm hover:-translate-y-0.5 active:scale-95"
                >
                  <Eye className="w-5 h-5" /> Preview
                </button>

                <button data-tour="download-cleaned-data"
                  onClick={handleDownloadCurrentData}
                  disabled={isDownloadingCurrentData}
                  className={`flex items-center gap-2 bg-slate-800 text-white px-6 py-2.5 rounded-xl font-black text-[17px] hover:bg-slate-900 transition-all shadow-lg shadow-slate-200 hover:-translate-y-0.5 active:scale-95 ${
                    isDownloadingCurrentData ? "opacity-60 cursor-not-allowed hover:translate-y-0" : ""
                  }`}
                >
                  <Download className="w-5 h-5" /> {isDownloadingCurrentData ? "Preparing..." : "Download Data"}
                </button>

                <button data-tour="imputation-continue"
                  onClick={() => setStep(4)}
                  className="flex items-center gap-2 bg-emerald-600 text-white px-6 py-2.5 rounded-xl font-black text-[17px] hover:bg-emerald-700 shadow-lg shadow-emerald-200 transition-all hover:-translate-y-0.5 active:scale-95"
                >
                  Training Setup <ArrowRight className="w-5 h-5" />
                </button>
              </div>
            </div>

            {isUpdatingTypes && (
              <div className="bg-blue-50 border border-blue-200 text-blue-700 font-black text-[13px] px-4 py-3 rounded-2xl">
                Updating feature types... (auto-save)
              </div>
            )}
              <div data-tour="imputation-global" className="bg-white p-6 rounded-2xl border border-slate-200 shadow-sm">
              <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-3 mb-5">
                <div>
                  <h3 className="text-lg font-black text-slate-800">Global Imputation Defaults</h3>
                  <p className="text-sm text-slate-500 mt-1 leading-relaxed">
                    Apply one default strategy to all numerical columns and one default strategy to all categorical columns.
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
                <div>
                  <label className="block text-sm font-black uppercase text-slate-500 mb-2">Numerical Columns</label>
                  <select
                    value={globalNumericalMethod}
                    onChange={(e) => setGlobalNumericalMethod(e.target.value)}
                    className="h-12 w-full appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                  >
                    {numericalMethods.map((m) => (
                      <option key={m}>{m}</option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-sm font-black uppercase text-slate-500 mb-2">Categorical Columns</label>
                  <select
                    value={globalCategoricalMethod}
                    onChange={(e) => setGlobalCategoricalMethod(e.target.value)}
                    className="h-12 w-full appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                  >
                    {categoricalMethods.map((m) => (
                      <option key={m}>{m}</option>
                    ))}
                  </select>
                </div>

                <div>
                  <button
                    onClick={applyGlobalImputationSelection}
                    disabled={loading || isUpdatingTypes || activeImputationAction === "per-column"}
                    className="w-full bg-indigo-600 text-white px-5 py-3 rounded-xl font-black text-[15px] hover:bg-indigo-700 shadow-lg shadow-indigo-100 transition-all hover:-translate-y-0.5 active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed disabled:hover:translate-y-0 disabled:shadow-none"
                  >
                    {activeImputationAction === "global" ? "Applying..." : "Apply to All Columns"}
                  </button>
                </div>
              </div>

              <p className="text-sm text-slate-500 mt-4 leading-relaxed">
                This updates the selections below. You can still override any individual column before processing imputation.
              </p>
            </div>

            <div data-tour="imputation-per-column" className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
              <div>
                <h3 className="text-lg font-black text-slate-800">Column-Level Imputation</h3>
                <p className="text-sm text-slate-500 mt-1 leading-relaxed">
                  Review each column and process the selected imputation strategies when ready.
                </p>
              </div>
              <button
                onClick={handleApplyImputation}
                disabled={loading || isUpdatingTypes || activeImputationAction === "global"}
                className="flex items-center justify-center gap-2 bg-indigo-600 text-white px-6 py-3 rounded-xl font-black text-[15px] hover:bg-indigo-700 shadow-lg shadow-indigo-100 transition-all hover:-translate-y-0.5 active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed disabled:hover:translate-y-0 disabled:shadow-none"
              >
                <RefreshCw className={`w-5 h-5 ${activeImputationAction === "per-column" ? "animate-spin" : ""}`} />
                {activeImputationAction === "per-column" ? "Applying..." : "Apply Per-Column Imputation"}
              </button>
            </div>

            <div className="bg-white rounded-2xl shadow-sm border border-slate-200 overflow-hidden">
              <table className="w-full text-left border-collapse">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 uppercase text-xs font-black tracking-widest text-center">
                  <tr>
                    <th className="px-7 py-5 text-left">Feature Name</th>
                    <th className="px-7 py-5">Type</th>
                    <th className="px-7 py-5">Missing</th>
                    <th className="px-7 py-5 text-left">Imputation Strategy</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-center">
                  {columns.map((col, idx) => (
                    <tr key={idx} className="hover:bg-blue-50/30 transition-colors group">
                      <td className="px-7 py-5 text-left">
                        <div className="font-black text-[16px] text-slate-800 group-hover:text-blue-700 transition-all">
                          {col.display_name || col.name}
                        </div>
                        <div className="text-xs font-bold text-slate-400 mt-1 uppercase tracking-wide">
                          Column {idx + 1}
                        </div>
                      </td>

                      <td className="px-7 py-5">
                        <div className="flex flex-col items-center gap-2">
                          <select
                            value={col.type}
                            onChange={(e) => handleChangeFeatureType(col.name, e.target.value)}
                            disabled={isUpdatingTypes}
                            className="h-11 min-w-[150px] appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-4 py-2.5 text-xs font-black uppercase tracking-wide text-slate-700 shadow-sm
                                      outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100 disabled:opacity-60 disabled:cursor-not-allowed"
                          >
                            <option value="numerical" disabled={!col.allow_numerical}>
                              numerical
                            </option>
                            <option value="categorical" disabled={!col.allow_categorical}>
                              categorical
                            </option>
                          </select>

                          {!col.allow_numerical && col.type !== "numerical" && (
                            <div className="text-xs text-rose-600 font-bold text-center max-w-[200px] leading-relaxed">
                              {col.numerical_reason}
                            </div>
                          )}

                          {!col.allow_categorical && col.type !== "categorical" && (
                            <div className="text-xs text-rose-600 font-bold text-center max-w-[200px] leading-relaxed">
                              {col.categorical_reason}
                            </div>
                          )}

                          {col.type_warning && (
                            <div className="text-xs text-amber-700 font-bold text-center max-w-[220px] leading-relaxed">
                              {col.type_warning}
                            </div>
                          )}
                        </div>
                      </td>

                      <td className="px-7 py-5">
                        <span
                          className={`text-sm font-black px-4 py-2 rounded-xl border ${
                            col.null_count > 0
                              ? "bg-rose-50 text-rose-700 border-rose-200"
                              : "bg-emerald-50 text-emerald-700 border-emerald-200"
                          }`}
                        >
                          {col.null_count}
                        </span>
                      </td>

                      <td className="px-7 py-5 text-left">
                        <select
                          value={selectedMethods[col.name] || "None"}
                          onChange={(e) =>
                            setSelectedMethods({ ...selectedMethods, [col.name]: e.target.value })
                          }
                          className="h-12 w-full appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                        >
                          {(col.type === "numerical" ? numericalMethods : categoricalMethods).map((m) => (
                            <option key={m}>{m}</option>
                          ))}
                        </select>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

          </div>
        )}

        {/* STEP 4 */}
        {step === 4 && (
          <div className="space-y-6 animate-in fade-in duration-500">
              <div data-tour="feature-section" className="bg-white p-7 rounded-3xl shadow-sm border border-slate-200">
              <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-6">
                <div>
                  <h2 className="text-2xl font-black text-slate-800 uppercase tracking-tighter">
                    Target, Features & Training Setup
                  </h2>
                  <p className="text-slate-500 text-[15px] mt-1 leading-relaxed max-w-2xl">
                    Choose the prediction target, evaluation method, model family, balancing strategy, and optional feature selection before optimization and training.
                  </p>
                </div>

                <div className="flex gap-3 items-center flex-wrap justify-start lg:justify-end">
                  <button
                    onClick={() => setStep(3)}
                    className="flex items-center gap-2 bg-white border border-slate-200 px-6 py-2.5 rounded-xl font-black text-[17px] text-slate-700 hover:bg-slate-50 hover:border-slate-300 shadow-sm transition-all hover:-translate-y-0.5 active:scale-95"
                  >
                    <ArrowLeft className="w-5 h-5" /> Back 
                  </button>

                  <button
                    onClick={handleGoToOptimizationStep}
                    disabled={!selectedTarget || selectedModels.length === 0 || isRunningAutoKGeneral || isRunningAutoKPerModel}
                    className={`flex items-center gap-2 px-6 py-2.5 rounded-xl font-black text-[17px] shadow-lg transition-all text-white hover:-translate-y-0.5 active:scale-95
                      ${(!selectedTarget || selectedModels.length === 0 || isRunningAutoKGeneral || isRunningAutoKPerModel)
                        ? "bg-emerald-600/40 cursor-not-allowed shadow-none hover:translate-y-0"
                        : "bg-emerald-600 hover:bg-emerald-700 shadow-emerald-200"
                      }`}
                  > 
                    Optimization & Training <ArrowRight className="w-5 h-5" />
                  </button>
                </div>
              </div>
              {/* Evaluation Settings */}
              <div className="mt-6 bg-white p-6 rounded-2xl border border-slate-200 shadow-sm">
                <h3 className="text-lg font-black text-slate-800 mb-1">Evaluation Settings</h3>
                <p className="text-sm text-slate-500 mb-5 leading-relaxed">
                  Decide how model performance should be measured during training.
                </p>

                <div className="mb-4">
                  <label className="block text-sm font-black uppercase text-slate-500 mb-2">Evaluation Method</label>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    <label className={`flex items-center gap-3 rounded-2xl border p-4 cursor-pointer transition-all ${
                      evaluationMode === "split" ? "bg-indigo-50 border-indigo-300 ring-2 ring-indigo-100" : "bg-slate-50 border-slate-200 hover:bg-white hover:border-indigo-200"
                    }`}>
                      <input
                        type="radio"
                        name="evaluationMode"
                        value="split"
                        checked={evaluationMode === "split"}
                        onChange={(e) => setEvaluationMode(e.target.value)}
                      />
                      <span className="font-bold text-slate-700">Train/Test Split</span>
                    </label>

                    <label className={`flex items-center gap-3 rounded-2xl border p-4 cursor-pointer transition-all ${
                      evaluationMode === "kfold" ? "bg-indigo-50 border-indigo-300 ring-2 ring-indigo-100" : "bg-slate-50 border-slate-200 hover:bg-white hover:border-indigo-200"
                    }`}>
                      <input
                        type="radio"
                        name="evaluationMode"
                        value="kfold"
                        checked={evaluationMode === "kfold"}
                        onChange={(e) => setEvaluationMode(e.target.value)}
                      />
                      <span className="font-bold text-slate-700">K-Fold Cross Validation</span>
                    </label>

                    <label className={`flex items-center gap-3 rounded-2xl border p-4 cursor-pointer transition-all ${
                      evaluationMode === "split_kfold" ? "bg-indigo-50 border-indigo-300 ring-2 ring-indigo-100" : "bg-slate-50 border-slate-200 hover:bg-white hover:border-indigo-200"
                    }`}>
                      <input
                        type="radio"
                        name="evaluationMode"
                        value="split_kfold"
                        checked={evaluationMode === "split_kfold"}
                        onChange={(e) => setEvaluationMode(e.target.value)}
                      />
                      <span className="font-bold text-slate-700">Train/Test Split + K-Fold</span>
                    </label>
                  </div>
                </div>
                    
                {(evaluationMode === "split" || evaluationMode === "split_kfold") && (
                  <div className="mb-3">
                    <label className="block text-sm font-black uppercase text-slate-500 mb-2">Test Size</label>
                    <input
                      type="number"
                      min="0.1"
                      max="0.9"
                      step="0.1"
                      value={testSize}
                      onChange={(e) => setTestSize(e.target.value)}
                      className="h-12 w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                    />
                    <p className="text-xs text-slate-500 mt-1">
                      Example: 0.2 means 20% test data and 80% training data.
                    </p>
                  </div>
                )}

                {(evaluationMode === "kfold" || evaluationMode === "split_kfold") && (
                  <div className="mb-3">
                    <label className="block text-sm font-black uppercase text-slate-500 mb-2">K Value</label>
                    <input
                      type="number"
                      min="2"
                      max="10"
                      value={kFolds}
                      onChange={(e) => setKFolds(e.target.value)}
                      className="h-12 w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                    />
                    <p className="text-xs text-slate-500 mt-1">
                      Number of folds used for cross-validation.
                    </p>
                  </div>
                )}
              </div>
              <div className="mt-6 bg-white p-6 rounded-2xl border border-slate-200 shadow-sm">
                <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3 mb-4">
                  <div>
                    <h3 className="text-lg font-black text-slate-800">Model Selection</h3>
                    <p className="text-sm text-slate-500 mt-1">
                      Choose one model, multiple models, one full group, or all models.
                    </p>
                  </div>

                  <label className="flex items-center gap-2 font-black text-sm text-slate-700 bg-slate-50 border border-slate-200 rounded-xl px-4 py-2.5 cursor-pointer hover:bg-white hover:border-indigo-200 transition-all">
                    <input
                      type="checkbox"
                      checked={selectedModels.length === ALL_MODELS.length}
                      onChange={toggleAllModels}
                    />
                    Select All Models
                  </label>
                </div>

                <div data-tour="model-selection" className="space-y-4">
                  {Object.entries(MODEL_GROUPS).map(([groupName, groupModels]) => (
                    <div key={groupName} className="bg-slate-50/80 rounded-2xl border border-slate-200 p-4 transition-all hover:bg-white hover:border-indigo-200 hover:shadow-sm">
                      <div className="flex items-center justify-between mb-3">
                        <h4 className="font-black text-slate-800">{groupName}</h4>

                        <label className="flex items-center gap-2 text-sm font-bold text-slate-600 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={isGroupFullySelected(groupModels)}
                            onChange={() => toggleGroup(groupModels)}
                          />
                          Select Group
                        </label>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                        {groupModels.map((model) => (
                        <label
                          key={model}
                          className="flex items-center gap-2 p-3 rounded-xl bg-white border border-slate-100 hover:bg-indigo-50/60 hover:border-indigo-100 transition-all cursor-pointer"
                        >
                            <input
                              type="checkbox"
                              checked={selectedModels.includes(model)}
                              onChange={() => toggleModel(model)}
                            />
                            <span className="font-bold text-slate-700">{model}</span>
                          </label>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
                <div data-tour="balancing-section" className="mt-6 bg-white p-6 rounded-2xl border border-slate-200 shadow-sm">
                <div className="mb-5">
                  <h3 className="text-lg font-black text-slate-800">Target & Class Balancing <HelpTooltip text="If your classes are imbalanced (e.g. 90% negative, 10% positive), balancing helps the model learn the minority class. SMOTE creates synthetic samples; undersampling removes majority samples." /></h3>
                  <p className="text-sm text-slate-500 mt-1 leading-relaxed">
                    Select the target column, inspect class distribution, and optionally rebalance labels before training.
                  </p>
                  <div className="mt-3 rounded-2xl border border-indigo-100 bg-indigo-50/60 px-4 py-3 text-xs font-bold text-slate-600 leading-relaxed">
                    <div>
                      Target must be categorical, contain 2-15 unique labels, and{" "}
                      <span className="font-black text-slate-900">
                        without missing values
                      </span>.
                    </div>
                    <div>Balancing is applied only to training data to help avoid data leakage.</div>
                  </div>
                </div>
                <div className="flex flex-col xl:flex-row gap-5 items-end">
                <div className="flex-1 w-full">
                  <div className="text-sm font-black text-slate-500 uppercase mb-2">Target</div>
                  <select data-tour="target-selector"
                    value={selectedTarget}
                    onChange={(e) => setSelectedTarget(e.target.value)}
                    className="h-12 w-full appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-5 py-3 text-[15px] font-black text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                  >
                    <option value="">Select Target Column</option>
                  {targetCandidates.map((c) => (
                    <option key={c.name} value={c.name}>
                        {c.display_name || c.name}
                    </option>
                  ))}
                </select>
                  {targetCandidates.length === 0 && (
                    <div className="text-xs text-rose-600 font-bold mt-2">
                      No suitable target columns found. Target columns must be categorical with 2-15 unique labels.
                    </div>
                  )}
                </div>

                <div className="flex gap-3 items-end flex-wrap w-full xl:w-auto">
                  <div>
                    <div className="text-sm font-black text-slate-500 uppercase mb-2">Balancing Method</div>
                    <select
                      value={balanceMethod}
                      onChange={(e) => setBalanceMethod(e.target.value)}
                      className="h-12 min-w-[220px] appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                    >
                      {balancingMethods.map((m) => (
                        <option key={m.value} value={m.value}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <div className="text-sm font-black text-slate-500 uppercase mb-2">Strategy</div>
                    <select
                      value={balanceStrategy}
                      onChange={(e) => setBalanceStrategy(e.target.value)}
                      className="h-12 min-w-[170px] appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                    >
                      <option value="auto">auto</option>
                      <option value="minority">minority</option>
                      <option value="not_majority">not_majority</option>
                      <option value="all">all</option>
                    </select>
                  </div>

                  <div>
                    <button data-tour="apply-balance"
                      onClick={handleApplyBalancing}
                      disabled={!selectedTarget || isBalancing || isTargetPerfectlyBalanced}
                      className={`h-12 px-6 py-3 rounded-xl font-black shadow-lg transition-all text-white hover:-translate-y-0.5 active:scale-95
                        ${(!selectedTarget || isBalancing || isTargetPerfectlyBalanced)
                          ? "bg-indigo-600/40 cursor-not-allowed shadow-none hover:translate-y-0"
                          : "bg-indigo-600 hover:bg-indigo-700 shadow-indigo-100"
                        }`}
                    >
                      {isBalancing ? "Applying..." : "Apply Balancing"}
                    </button>
                    {isTargetPerfectlyBalanced && (
                      <div className="mt-2 text-xs font-bold text-emerald-700">
                        Target already balanced.
                      </div>
                    )}
                  </div>
                </div>
                </div>
              </div>

              <div className="mt-6 grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div data-tour="target-distribution" className="rounded-3xl border border-slate-200 p-6 bg-white shadow-sm">
                  <div className="flex items-center justify-between mb-4">
                    <h4 className="font-black text-slate-800 uppercase text-sm tracking-widest">
                      Before Balancing
                    </h4>
                    <div className="text-right">
                      <div className="text-[10px] font-black text-slate-400 uppercase">Status</div>
                      <div className="text-sm font-black text-slate-700">
                        {isCheckingLabels ? "Analyzing..." : labelStats ? "Ready" : "Select Target"}
                      </div>
                    </div>
                  </div>

                  {labelStats ? (
                    <>
                      <div className="flex items-center justify-between mb-4">
                        <span
                          className={`text-[10px] font-black px-3 py-1 rounded-full border
                          ${labelStats.is_balanced
                              ? "bg-green-50 text-green-600 border-green-200"
                              : "bg-amber-50 text-amber-700 border-amber-200"
                            }`}
                        >
                          {labelStats.is_balanced ? "BALANCED" : "IMBALANCED"} • IR{" "}
                          {formatNum(labelStats.imbalance_ratio, 2)}
                        </span>
                        <span className="text-[10px] font-black text-slate-400 uppercase">
                          classes: {labelStats.n_classes ?? "?"}
                        </span>
                      </div>

                      <div className="space-y-3">
                        {buildBars(labelStats).map((l) => (
                          <div key={l.label} className="bg-white rounded-2xl border border-slate-200 p-4">
                            <div className="flex justify-between items-center mb-2">
                              <span className="font-black text-slate-700 text-sm">{l.label}</span>
                              <span className="text-xs font-bold text-slate-500">
                                {l.count} • {formatPercent(l.ratio)}
                              </span>
                            </div>
                            <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                              <div className="h-full bg-blue-600" style={{ width: `${l.widthPct}%` }} />
                            </div>
                          </div>
                        ))}
                      </div>
                    </>
                  ) : (
                    <div className="bg-white rounded-2xl border border-slate-200 p-6 text-slate-500 font-bold">
                      Select a target to display distribution.
                    </div>
                  )}
                </div>

                <div className="rounded-3xl border border-slate-200 p-6 bg-white shadow-sm">
                  <div className="flex items-center justify-between mb-4">
                    <h4 className="font-black text-slate-800 uppercase text-sm tracking-widest">
                      After Balancing
                    </h4>
                    {balancingApplied && (
                      <span className="text-[10px] font-black px-3 py-1 rounded-full border bg-emerald-50 text-emerald-700 border-emerald-200">
                        APPLIED
                      </span>
                    )}
                  </div>

                  {balancedStats ? (
                    <div className="space-y-3">
                      {buildBars(balancedStats).map((l) => (
                        <div key={l.label} className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                          <div className="flex justify-between items-center mb-2">
                            <span className="font-black text-slate-700 text-sm">{l.label}</span>
                            <span className="text-xs font-bold text-slate-500">
                              {l.count} • {formatPercent(l.ratio)}
                            </span>
                          </div>
                          <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                            <div className="h-full bg-emerald-600" style={{ width: `${l.widthPct}%` }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="bg-slate-50 rounded-2xl border border-slate-200 p-6 text-slate-500 font-bold">
                      Apply balancing to see updated distribution (optional).
                    </div>
                  )}

                  <p className="text-xs text-slate-400 mt-4 leading-relaxed">
                    SMOTE/ADASYN require <span className="font-black">imbalanced-learn</span>. If missing, use Random over/under sampling.
                  </p>
                </div>
              </div>
              {/* ============================================ */}
              {/* FEATURE SELECTION — NEW DESIGN              */}
              {/* ============================================ */}
              <div className="mt-6 bg-white p-6 rounded-2xl border border-slate-200 shadow-sm">
                <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-3 mb-5">
                  <div>
                    <h3 className="text-lg font-black text-slate-800">Feature Selection</h3>
                    <p className="text-sm text-slate-500 mt-1 leading-relaxed">
                      Optionally rank features and choose the most useful inputs before model training.
                    </p>
                  </div>

                {/* ENABLE TOGGLE */}
                  <label data-tour="feature-selection-toggle" className="flex items-center gap-2 bg-slate-50 border border-slate-200 rounded-xl px-4 py-2.5 font-black text-sm text-slate-700 cursor-pointer hover:bg-white hover:border-indigo-200 transition-all">
                  <input
                    type="checkbox"
                    checked={useFeatureSelection}
                    onChange={() => setUseFeatureSelection(!useFeatureSelection)}
                  />
                  Enable Feature Selection
                </label>
                </div>

                {useFeatureSelection && (
                  <>
                    {/* ============================================ */}
                    {/* STEP A: METHOD + ANALYZE                    */}
                    {/* ============================================ */}
                  <div className="bg-slate-50/80 rounded-2xl border border-slate-200 p-5 mb-5">
                      <div className="flex items-center gap-2 mb-3">
                        <div className="bg-indigo-100 text-indigo-700 w-7 h-7 rounded-full flex items-center justify-center font-black text-sm">1</div>
                        <h4 className="text-base font-black text-slate-800 uppercase tracking-tight">
                            Choose Ranking Method <HelpTooltip text="ANOVA F-score is fastest and works well for linear relationships. Mutual Information captures non-linear patterns. Random Forest importance uses tree voting — most reliable but slowest." />
                        </h4>
                      </div>

                      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                        <div>
                          <label className="block text-xs font-black uppercase text-slate-500 mb-2">Method</label>
                          <select data-tour="feature-ranking-method"
                            value={featureMethod}
                            onChange={(e) => {
                              setFeatureMethod(e.target.value);
                              resetFeatureSelectionResults();
                            }}
                            className="h-12 w-full appearance-none cursor-pointer bg-white border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:border-indigo-300 focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                          >
                            <option value="anova">ANOVA</option>
                            <option value="chi2">Chi-Square</option>
                            <option value="mutual_info">Mutual Information</option>
                            <option value="kruskal">Kruskal-Wallis</option>
                            <option value="mrmr">MRMR</option>
                          </select>
                        </div>

                        <div>
                          <label className="block text-xs font-black uppercase text-slate-500 mb-2">Display Top</label>
                          <input
                            type="number"
                            min="5"
                            max="100"
                            value={featureDisplayLimit}
                            onChange={(e) => setFeatureDisplayLimit(e.target.value)}
                            className="h-12 w-full bg-white border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:border-indigo-300 focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                          />
                        </div>

                        <div className="flex items-end">
                          <button
                            data-tour="analyze-features-btn"
                            onClick={handleAnalyzeFeatures}
                            disabled={isAnalyzingFeatures || !selectedTarget}
                          className={`w-full px-5 py-3 rounded-xl font-black text-white shadow-lg transition-all hover:-translate-y-0.5 active:scale-95 ${
                            isAnalyzingFeatures || !selectedTarget
                              ? "bg-indigo-400 cursor-not-allowed shadow-none hover:translate-y-0"
                              : "bg-indigo-600 hover:bg-indigo-700 shadow-indigo-100"
                          }`}
                          >
                            {isAnalyzingFeatures ? "Analyzing..." : "Analyze Features"}
                          </button>
                        </div>
                      </div>

                      {!selectedTarget && (
                        <p className="text-sm text-rose-600 mt-2">
                          Please select a target column first.
                        </p>
                      )}
                    </div>

                    {/* ============================================ */}
                    {/* STEP B: RANKING DISPLAY                     */}
                    {/* ============================================ */}
                    {featureAnalysis && (
                    <div data-tour="feature-results" className="bg-white rounded-2xl border border-slate-200 p-5 mb-5 shadow-sm">
                        <div className="flex items-center gap-2 mb-4">
                          <div className="bg-violet-100 text-violet-700 w-7 h-7 rounded-full flex items-center justify-center font-black text-sm">2</div>
                          <h4 className="text-base font-black text-slate-800 uppercase tracking-tight">
                            Feature Importance
                          </h4>
                          <span className="text-[12px] font-black px-2 py-1 rounded-full bg-violet-100 text-violet-700">
                            {featureAnalysis.ranked_features?.length || 0} features
                          </span>
                        </div>

                        <div className="space-y-3 max-h-80 overflow-y-auto">
                          {featureAnalysis.chart_data.map((f) => {
                            const maxScore = featureAnalysis.chart_data[0]?.score || 1;
                            const width = maxScore > 0 ? (f.score / maxScore) * 100 : 0;

                            return (
                              <div key={f.name}>
                                <div className="flex justify-between items-center mb-1">
                                  <span className="text-sm font-medium text-slate-700 truncate">
                                    #{f.rank} {f.display_name || f.name}
                                  </span>
                                  <span className="text-xs text-slate-500">
                                    {f.score.toFixed(4)}
                                  </span>
                                </div>
                                <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                                  <div className="h-full bg-violet-600" style={{ width: `${width}%` }} />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {/* ============================================ */}
                    {/* STEP C: STRATEGY                            */}
                    {/* ============================================ */}
                    {featureAnalysis && (
                    <div data-tour="feature-selection-strategy" className="bg-white rounded-2xl border border-slate-200 p-5 mb-5 shadow-sm">
                      <div className="flex items-center gap-2 mb-3">
                        <div className="bg-violet-100 text-violet-700 w-7 h-7 rounded-full flex items-center justify-center font-black text-sm">3</div>
                          <h4 className="text-base font-black text-slate-800 uppercase tracking-tight">
                            Selection Strategy
                          </h4>
                        </div>

                        <p className="text-sm text-slate-500 mb-4">
                          Choose whether to use the same features for all models, or different features per model.
                        </p>

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          <label
                            className={`flex items-start gap-3 p-4 rounded-2xl border-2 cursor-pointer transition-all ${
                              featureStrategy === "general"
                              ? "bg-indigo-50 border-indigo-400 ring-2 ring-indigo-100"
                              : "bg-white border-slate-200 hover:bg-slate-50 hover:border-indigo-200"
                            }`}
                          >
                            <input
                              type="radio"
                              name="featureStrategy"
                              value="general"
                              checked={featureStrategy === "general"}
                              onChange={(e) => {
                                setFeatureStrategy(e.target.value);
                                setAutoKPerModelResult(null);
                                setSelectedFeaturesPerModel({});
                              }}
                              className="mt-1"
                            />
                            <div className="flex-1">
                              <div className="font-black text-slate-800 text-sm mb-1">
                                General (Same for All)
                              </div>
                              <div className="text-xs text-slate-600">
                                All selected models train on the same set of features.
                                Simpler and faster.
                              </div>
                            </div>
                          </label>

                          <label
                            className={`flex items-start gap-3 p-4 rounded-2xl border-2 cursor-pointer transition-all ${
                              featureStrategy === "advanced"
                              ? "bg-indigo-50 border-indigo-400 ring-2 ring-indigo-100"
                              : "bg-white border-slate-200 hover:bg-slate-50 hover:border-indigo-200"
                            }`}
                          >
                            <input
                              type="radio"
                              name="featureStrategy"
                              value="advanced"
                              checked={featureStrategy === "advanced"}
                              onChange={(e) => {
                                setFeatureStrategy(e.target.value);
                                setAutoKGeneralResult(null);
                                setSelectedFeatureNames([]);
                              }}
                              className="mt-1"
                            />
                            <div className="flex-1">
                              <div className="font-black text-slate-800 text-sm mb-1">
                                Advanced (Per-Model)
                              </div>
                              <div className="text-xs text-slate-600">
                                Each model gets its optimal feature set.
                                More accurate but slower.
                              </div>
                            </div>
                          </label>
                        </div>
                      </div>
                    )}

                    {/* ============================================ */}
                    {/* STEP D: MODE (Auto / Manual)                */}
                    {/* ============================================ */}
                    {featureAnalysis && (
                    <div data-tour="feature-selection-mode" className="bg-white rounded-2xl border border-slate-200 p-5 mb-5">
                      <div className="flex items-center gap-2 mb-3">
                        <div className="bg-violet-100 text-violet-700 w-7 h-7 rounded-full flex items-center justify-center font-black text-sm">4</div>
                          <h4 className="text-base font-black text-slate-800 uppercase tracking-tight">
                            Selection Mode
                          </h4>
                        </div>

                        <div className="flex flex-wrap gap-4 mb-5">
                          <label className="flex items-center gap-2">
                            <input
                              type="radio"
                              name="featureMode"
                              value="auto"
                              checked={featureMode === "auto"}
                              onChange={(e) => setFeatureMode(e.target.value)}
                            />
                            <span className="font-bold text-slate-700">Auto (Recommended)</span>
                          </label>

                          <label className="flex items-center gap-2">
                            <input
                              type="radio"
                              name="featureMode"
                              value="manual"
                              checked={featureMode === "manual"}
                              onChange={(e) => setFeatureMode(e.target.value)}
                            />
                            <span className="font-bold text-slate-700">Manual Selection</span>
                          </label>
                        </div>

                        {/* ============================================ */}
                        {/* AUTO MODE — METRIC SELECTION                */}
                        {/* ============================================ */}
                        {featureMode === "auto" && (
                          <div className="bg-slate-50/80 rounded-2xl border border-slate-200 p-4 mb-4">
                            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                              <div>
                                <label className="block text-xs font-black uppercase text-slate-500 mb-2">
                                  Optimization Metric
                                </label>
                                <select
                                  value={autoKMetric}
                                  onChange={(e) => setAutoKMetric(e.target.value)}
                                  className="h-12 w-full appearance-none cursor-pointer bg-white border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:border-indigo-300 focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                                >
                                  <option value="f1">F1 Score</option>
                                  <option value="accuracy">Accuracy</option>
                                  <option value="precision">Precision</option>
                                  <option value="recall">Recall</option>
                                  <option value="auc">AUC</option>
                                </select>
                                <p className="text-[10px] text-slate-500 mt-1">
                                  The metric used to determine optimal K.
                                </p>
                              </div>

                              {featureStrategy === "advanced" && (
                                <div>
                                  <label className="block text-xs font-black uppercase text-slate-500 mb-2">
                                    Speed Strategy
                                  </label>
                                  <select
                                    value={useHybridSpeed ? "hybrid" : "accurate"}
                                    onChange={(e) => setUseHybridSpeed(e.target.value === "hybrid")}
                                    className="h-12 w-full appearance-none cursor-pointer bg-white border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:border-indigo-300 focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                                  >
                                    <option value="hybrid">Fast (Hybrid)</option>
                                    <option value="accurate">Accurate (Slower)</option>
                                  </select>
                                  <p className="text-[10px] text-slate-500 mt-1">
                                    {useHybridSpeed
                                      ? "Slow models tested via Random Forest proxy."
                                      : "Each model tested with itself (more accurate but slower)."}
                                  </p>
                                </div>
                              )}
                            </div>

                            {/* RUN AUTO-K BUTTON */}
                            <div className="mt-4 space-y-3">
                              <div className="flex gap-3 flex-wrap items-center">
                                {featureStrategy === "general" ? (
                                  <button
                                    onClick={handleRunAutoKGeneral}
                                    disabled={isRunningAutoKGeneral}
                                    className={`w-full md:w-auto px-6 py-3 rounded-xl font-black text-white shadow-lg transition-all hover:-translate-y-0.5 active:scale-95 ${
                                      isRunningAutoKGeneral
                                        ? "bg-indigo-400 cursor-not-allowed shadow-none hover:translate-y-0"
                                        : "bg-indigo-600 hover:bg-indigo-700 shadow-indigo-100"
                                      }`}
                                  >
                                    {isRunningAutoKGeneral ? "RUNNING AUTO-K..." : "RUN AUTO-K (GENERAL)"}
                                  </button>
                                ) : (
                                  <button
                                    onClick={handleRunAutoKPerModel}
                                    disabled={isRunningAutoKPerModel || selectedModels.length === 0}
                                    className={`w-full md:w-auto px-6 py-3 rounded-xl font-black text-white shadow-lg transition-all hover:-translate-y-0.5 active:scale-95 ${
                                      isRunningAutoKPerModel || selectedModels.length === 0
                                        ? "bg-indigo-400 cursor-not-allowed shadow-none hover:translate-y-0"
                                        : "bg-indigo-600 hover:bg-indigo-700 shadow-indigo-100"
                                      }`}
                                  >
                                    {isRunningAutoKPerModel
                                      ? "RUNNING AUTO-K PER-MODEL..."
                                      : `RUN AUTO-K PER-MODEL (${selectedModels.length} models)`}
                                  </button>
                                )}
                                {(isRunningAutoKGeneral || isRunningAutoKPerModel) && (
                                  <button
                                    type="button"
                                    onClick={() => { autoKAbortController?.abort(); }}
                                    className="px-5 py-3 rounded-xl font-black text-white bg-rose-500 hover:bg-rose-600 shadow-lg transition-all hover:-translate-y-0.5 active:scale-95"
                                  >
                                    Stop
                                  </button>
                                )}
                              </div>
                              {(isRunningAutoKGeneral || isRunningAutoKPerModel) && (
                                <p className="text-xs text-slate-500">
                                  Auto-K can take several minutes depending on dataset size and number of features.
                                </p>
                              )}
                            </div>
                          </div>
                        )}

                        {/* ============================================ */}
                        {/* MANUAL MODE — TRIGGER PICKER(S)             */}
                        {/* ============================================ */}
                        {featureMode === "manual" && (
                          <div className="bg-slate-50/80 rounded-2xl border border-slate-200 p-4 mb-4">
                            {featureStrategy === "general" ? (
                              <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
                                <div>
                                  <div className="font-bold text-slate-800 mb-1">
                                    Manual Feature Selection (General)
                                  </div>
                                  <div className="text-sm text-slate-600">
                                    {selectedFeatureNames.length > 0
                                      ? `${selectedFeatureNames.length} features selected for all models.`
                                      : "No features selected yet."}
                                  </div>
                                </div>
                                <button
                                  onClick={() => handleOpenManualPicker("")}
                                  className="px-5 py-2.5 rounded-xl font-black text-white bg-indigo-600 hover:bg-indigo-700 shadow-lg shadow-indigo-100 transition-all hover:-translate-y-0.5 active:scale-95 whitespace-nowrap"
                                >
                                  SELECT FEATURES
                                </button>
                              </div>
                            ) : (
                              <>
                                <div className="font-bold text-slate-800 mb-3">
                                  Manual Feature Selection (Per-Model)
                                </div>
                                <p className="text-sm text-slate-500 mb-4">
                                  Select features for each model individually. Use "Apply to Others" to copy a selection across models.
                                </p>

                                <div className="space-y-2">
                                  {selectedModels.map((modelName) => {
                                    const selectedCount = (selectedFeaturesPerModel[modelName] || []).length;
                                    return (
                                      <div
                                        key={modelName}
                                      className="flex items-center justify-between gap-3 bg-white border border-slate-200 rounded-2xl p-4 hover:border-indigo-200 hover:shadow-sm transition-all"
                                      >
                                        <div className="flex items-center gap-3">
                                          <span className="font-bold text-slate-800">{modelName}</span>
                                          <span
                                            className={`text-[10px] font-black px-2 py-1 rounded-full ${
                                              selectedCount > 0
                                                ? "bg-emerald-100 text-emerald-700"
                                                : "bg-amber-100 text-amber-700"
                                            }`}
                                          >
                                            {selectedCount > 0
                                              ? `${selectedCount} features`
                                              : "Not configured"}
                                          </span>
                                        </div>

                                        <button
                                          onClick={() => handleOpenManualPicker(modelName)}
                                        className="px-4 py-2 rounded-xl font-black text-sm text-white bg-indigo-600 hover:bg-indigo-700 shadow-sm transition-all hover:-translate-y-0.5 active:scale-95 whitespace-nowrap"
                                        >
                                          {selectedCount > 0 ? "EDIT" : "SELECT"}
                                        </button>
                                      </div>
                                    );
                                  })}
                                </div>
                              </>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    {/* ============================================ */}
                    {/* STEP E: RESULTS DISPLAY                     */}
                    {/* ============================================ */}

                    {/* General Auto-K Results */}
                    {featureMode === "auto" && featureStrategy === "general" && autoKGeneralResult && (
                      <div className="bg-white rounded-2xl border-2 border-emerald-300 p-5 mb-5">
                        <div className="flex items-center justify-between gap-3 mb-4 flex-wrap">
                          <div className="flex items-center gap-2">
                            <div className="bg-emerald-600 text-white w-7 h-7 rounded-full flex items-center justify-center">
                              <CheckCircle2 className="w-4 h-4" />
                            </div>
                            <h4 className="text-base font-black text-slate-800 uppercase tracking-tight">
                              Auto-K Results (General)
                            </h4>
                          </div>

                          <button
                            onClick={() => handleOpenManualPicker("")}
                            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-amber-100 hover:bg-amber-200 text-amber-800 border border-amber-300 font-black text-sm transition-all"
                          >
                             EDIT FEATURES
                          </button>
                        </div>

                        {/* Summary */}
                        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-5">
                          <div className="bg-emerald-50 rounded-xl border border-emerald-200 p-4">
                            <div className="text-[10px] font-black uppercase text-emerald-600 mb-1">
                              Recommended K
                            </div>
                            <div className="text-2xl font-black text-emerald-700">
                              {autoKGeneralResult.optimal?.recommended_k || "N/A"}
                            </div>
                          </div>

                          <div className="bg-slate-50 rounded-xl border border-slate-200 p-4">
                            <div className="text-[10px] font-black uppercase text-slate-500 mb-1">
                              Best Score ({autoKMetric.toUpperCase()})
                            </div>
                            <div className="text-2xl font-black text-slate-700">
                              {formatNum(autoKGeneralResult.optimal?.best_score, 4)}
                            </div>
                          </div>

                          <div className="bg-slate-50 rounded-xl border border-slate-200 p-4">
                            <div className="text-[10px] font-black uppercase text-slate-500 mb-1">
                              Total Features Tested
                            </div>
                            <div className="text-2xl font-black text-slate-700">
                              {autoKGeneralResult.total_features || 0}
                            </div>
                          </div>
                        </div>

                        {/* Reasoning */}
                        {autoKGeneralResult.optimal?.reasoning && (
                          <div className="bg-emerald-50 border border-emerald-200 rounded-xl p-3 mb-5 text-sm text-emerald-800">
                            💡 {autoKGeneralResult.optimal.reasoning}
                          </div>
                        )}

                        {/* Saturation Curve */}
                        {autoKGeneralResult.k_curve && autoKGeneralResult.k_curve.length > 0 && (
                          <div className="mb-5">
                            <h5 className="text-sm font-black uppercase text-slate-700 mb-3 tracking-wide">
                              Saturation Curve
                            </h5>
                            <div className="bg-slate-50 rounded-xl border border-slate-200 p-4">
                              <div className="space-y-2">
                                {autoKGeneralResult.k_curve.map((point) => {
                                  const maxScore = Math.max(
                                    ...autoKGeneralResult.k_curve.map((p) => p.score_mean)
                                  );
                                  const width = maxScore > 0 ? (point.score_mean / maxScore) * 100 : 0;
                                  const isOptimal = point.k === autoKGeneralResult.optimal?.recommended_k;

                                  return (
                                    <div key={point.k}>
                                      <div className="flex justify-between items-center mb-1">
                                        <span className={`text-xs font-bold ${isOptimal ? "text-emerald-700" : "text-slate-700"}`}>
                                          K = {point.k} {isOptimal && "⭐"}
                                        </span>
                                        <span className="text-xs text-slate-500">
                                          {formatNum(point.score_mean, 4)} ± {formatNum(point.score_std, 3)}
                                        </span>
                                      </div>
                                      <div className="w-full h-2 bg-white rounded-full overflow-hidden border border-slate-200">
                                        <div
                                          className={`h-full ${isOptimal ? "bg-emerald-600" : "bg-slate-400"}`}
                                          style={{ width: `${width}%` }}
                                        />
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            </div>
                          </div>
                        )}

                        {/* Selected Features (with edit indicator) */}
                        {autoKGeneralResult.recommended_features && (
                          <div>
                            <div className="flex items-center justify-between mb-3 flex-wrap gap-2">
                              <h5 className="text-sm font-black uppercase text-slate-700 tracking-wide">
                                Selected Features ({selectedFeatureNames.length})
                              </h5>

                              {selectedFeatureNames.length !== autoKGeneralResult.recommended_features.length && (
                                <span className="text-[10px] font-black px-2 py-1 rounded-full bg-violet-100 text-violet-700">
                                  EDITED FROM AUTO-K
                                  (was {autoKGeneralResult.recommended_features.length})
                                </span>
                              )}
                            </div>

                            <div className="flex flex-wrap gap-2">
                              {selectedFeatureNames.map((name) => {
                                // Find feature info
                                const featInfo = autoKGeneralResult.feature_ranking?.find((f) => f.name === name) ||
                                                autoKGeneralResult.recommended_features?.find((f) => f.name === name);

                                return (
                                  <span
                                    key={name}
                                    className="text-xs font-bold px-3 py-1.5 rounded-lg bg-emerald-100 text-emerald-700 border border-emerald-200"
                                  >
                                    {featInfo?.rank ? `#${featInfo.rank} ` : ""}
                                    {featInfo?.display_name || name}
                                  </span>
                                );
                              })}
                            </div>
                          </div>
                        )}
                      </div>
                    )}

                    {/* Per-Model Auto-K Results */}
                    {featureMode === "auto" && featureStrategy === "advanced" && autoKPerModelResult && (
                      <div className="bg-white rounded-2xl border-2 border-violet-300 p-5 mb-5">
                        <div className="flex items-center gap-2 mb-4">
                          <div className="bg-violet-600 text-white w-7 h-7 rounded-full flex items-center justify-center">
                            <CheckCircle2 className="w-4 h-4" />
                          </div>
                          <h4 className="text-base font-black text-slate-800 uppercase tracking-tight">
                            Auto-K Results (Per-Model)
                          </h4>
                          <span className="text-[12px] font-black px-2 py-1 rounded-full bg-violet-100 text-violet-700">
                            {autoKPerModelResult.elapsed_seconds?.toFixed(1)}s
                          </span>
                        </div>

                        {/* Models Table */}
                        <div className="space-y-3">
                          {Object.entries(autoKPerModelResult.per_model_results || {}).map(
                            ([modelName, info]) => (
                              <div
                                key={modelName}
                                className="bg-slate-50 rounded-xl border border-slate-200 p-4"
                              >
                                <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3 mb-3">
                                  <div className="flex items-center gap-3 flex-wrap">
                                    <span className="font-black text-slate-800">{modelName}</span>

                                    <span className="text-[12px] font-black px-2 py-1 rounded-full bg-violet-100 text-violet-700">
                                      Best K = {(selectedFeaturesPerModel[modelName] || info.selected_features || []).length}
                                    </span>

                                    <span className="text-[12px] font-black px-2 py-1 rounded-full bg-slate-200 text-slate-700">
                                      {autoKMetric.toUpperCase()} = {formatNum(info.optimal?.best_score, 4)}
                                    </span>

                                    {info.used_proxy && (
                                      <span className="text-[12px] font-black px-2 py-1 rounded-full bg-amber-100 text-amber-700">
                                         via {info.tested_with}
                                      </span>
                                    )}

                                    {!info.used_proxy && (
                                      <span className="text-[12px] font-black px-2 py-1 rounded-full bg-emerald-100 text-emerald-700">
                                        ✓ tested directly
                                      </span>
                                    )}

                                    {/* Show "edited" badge if user modified the auto-K selection */}
                                    {selectedFeaturesPerModel[modelName] &&
                                      info.selected_features &&
                                      selectedFeaturesPerModel[modelName].length !== info.selected_features.length && (
                                        <span className="text-[12px] font-black px-2 py-1 rounded-full bg-violet-100 text-violet-700">
                                           Edited
                                        </span>
                                      )}
                                  </div>

                                  {/* EDIT BUTTON FOR THIS MODEL */}
                                  <button
                                    onClick={() => handleOpenManualPicker(modelName)}
                                    className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-amber-100 hover:bg-amber-200 text-amber-800 border border-amber-300 font-black text-[13px] transition-all whitespace-nowrap"
                                  >
                                     EDIT
                                  </button>
                                </div>

                                {/* Selected features (use updated selection if user edited) */}
                                <div className="flex flex-wrap gap-1.5">
                                  {(selectedFeaturesPerModel[modelName] && selectedFeaturesPerModel[modelName].length > 0
                                    ? selectedFeaturesPerModel[modelName].map((name, idx) => {
                                        // Find display_name from feature_ranking
                                        const featInfo = autoKPerModelResult.feature_ranking?.find((f) => f.name === name);
                                        return {
                                          name,
                                          display_name: featInfo?.display_name || name,
                                          rank: featInfo?.rank || idx + 1,
                                        };
                                      })
                                    : info.selected_features || []
                                  ).map((f) => (
                                    <span
                                      key={f.name}
                                      className="text-[13px] font-bold px-3 py-1.5 rounded bg-white text-slate-600 border border-slate-200"
                                    >
                                      #{f.rank} {f.display_name || f.name}
                                    </span>
                                  ))}
                                </div>
                              </div>
                            )
                          )}
                        </div>

                        {/* Errors */}
                        {autoKPerModelResult.errors &&
                          Object.keys(autoKPerModelResult.errors).length > 0 && (
                            <div className="mt-4 bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-700">
                              <div className="font-black mb-1">Errors:</div>
                              {Object.entries(autoKPerModelResult.errors).map(([model, err]) => (
                                <div key={model}>
                                  <span className="font-bold">{model}:</span> {err}
                                </div>
                              ))}
                            </div>
                          )}
                      </div>
                    )}

                    {/* Manual Selection Summary */}
                    {featureMode === "manual" && featureStrategy === "general" && selectedFeatureNames.length > 0 && (
                      <div className="bg-emerald-50 border border-emerald-200 rounded-2xl p-4">
                        <div className="font-black text-emerald-700 mb-2">
                          ✓ {selectedFeatureNames.length} features selected for all models
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {selectedFeatureNames.slice(0, 20).map((name) => (
                            <span
                              key={name}
                              className="text-[12px] font-bold px-2 py-1 rounded bg-white text-slate-600 border border-slate-200"
                            >
                              {name}
                            </span>
                          ))}
                          {selectedFeatureNames.length > 20 && (
                            <span className="text-[12px] font-bold px-2 py-1 rounded bg-slate-100 text-slate-500">
                              +{selectedFeatureNames.length - 20} more
                            </span>
                          )}
                        </div>
                      </div>
                    )}

                    {featureMode === "manual" &&
                      featureStrategy === "advanced" &&
                      Object.keys(selectedFeaturesPerModel).length > 0 && (
                        <div className="bg-violet-50 border border-violet-200 rounded-2xl p-4">
                          <div className="font-black text-violet-700 mb-2">
                            ✓ Configured {Object.keys(selectedFeaturesPerModel).length} of {selectedModels.length} models
                          </div>
                        </div>
                      )}
                  </>
                )}
              </div>
              
            </div>
          </div>
        )}
        {/* STEP 5 */}
        {step === 5 && (
          
          <div className="space-y-6 animate-in fade-in duration-500">
              <div data-tour="training-section" className="bg-white p-7 rounded-3xl shadow-sm border border-slate-200">
              <div className="flex items-start justify-between gap-6 flex-wrap">
                <div>
                  <h2 className="text-2xl font-black text-slate-800 uppercase tracking-tighter">
                    Optimization / Final Training
                  </h2>
                  <p className="text-slate-500 text-[15px] mt-1 leading-relaxed max-w-2xl">
                    Review your setup, optionally run parameter optimization, or continue directly to final training.
                  </p>
                  
                </div>

                <div className="flex gap-3 items-center flex-wrap">
                  <button
                    onClick={() => setStep(4)}
                    className="flex items-center gap-2 bg-white border border-slate-200 px-6 py-2.5 rounded-xl font-black text-[17px] text-slate-700 hover:bg-slate-50 hover:border-slate-300 shadow-sm transition-all hover:-translate-y-0.5 active:scale-95"
                  >
                    <ArrowLeft className="w-5 h-5" /> Back
                  </button>

                  <button
                    onClick={handleStartTraining}
                    disabled={isTraining}
                    className="flex items-center gap-2 px-6 py-2.5 rounded-xl bg-emerald-600 text-white font-black text-[17px] hover:bg-emerald-700 shadow-lg shadow-emerald-100 transition-all hover:-translate-y-0.5 active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed disabled:shadow-none disabled:hover:translate-y-0"
                  >
                    {isTraining
                      ? "Training..."
                      : hasOptimizedModels
                    ? "Start Training (Optimized)"
                    : "Start Training"}
                    <ArrowRight className="w-5 h-5" />
                  </button>
                </div>
              </div>

              <div className="mt-6 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                <div className="bg-slate-50/80 rounded-2xl border border-slate-200 p-4 shadow-sm">
                  <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Target</div>
                  <div className="font-bold text-slate-700">{selectedTarget || "N/A"}</div>
                </div>

                <div className="bg-slate-50/80 rounded-2xl border border-slate-200 p-4 shadow-sm">
                  <div data-tour="training-mode" className="text-[12px] font-black uppercase text-slate-400 mb-1">Evaluation Mode</div>
                  <div className="font-bold text-slate-700">{evaluationMode}</div>
                </div>

                <div className="bg-slate-50/80 rounded-2xl border border-slate-200 p-4 shadow-sm">
                  <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Selected Models</div>
                  <div className="font-bold text-slate-700">{selectedModels.length}</div>
                </div>

                {(evaluationMode === "split" || evaluationMode === "split_kfold") && (
                  <div className="bg-slate-50/80 rounded-2xl border border-slate-200 p-4 shadow-sm">
                    <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Test Size</div>
                    <div className="font-bold text-slate-700">{testSize}</div>
                  </div>
                )}

                {(evaluationMode === "kfold" || evaluationMode === "split_kfold") && (
                  <div className="bg-slate-50/80 rounded-2xl border border-slate-200 p-4 shadow-sm">
                    <div className="text-[12px] font-black uppercase text-slate-400 mb-1">K-Folds</div>
                    <div className="font-bold text-slate-700">{kFolds}</div>
                  </div>
                )}

                <div className="bg-slate-50/80 rounded-2xl border border-slate-200 p-4 shadow-sm">
                  <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Feature Selection</div>
                  <div className="font-bold text-slate-700">
                    {useFeatureSelection ? (
                      featureStrategy === "general" ? (
                        `${selectedFeatureNames.length} features (General)`
                      ) : (
                        `Per-Model (${Object.keys(selectedFeaturesPerModel).length}/${selectedModels.length} configured)`
                      )
                    ) : (
                      "All features"
                    )}
                  </div>
                </div>

                <div className="bg-slate-50/80 rounded-2xl border border-slate-200 p-4 shadow-sm">
                  <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Balancing</div>
                  <div className="font-bold text-slate-700">
                    {balancedStats ? `${balanceMethod} applied` : "Not applied"}
                  </div>
                </div>
              </div>
              {/* ============================================ */}
              {/* PER-MODEL FEATURES CONFIGURATION CARD       */}
              {/* ============================================ */}
              {useFeatureSelection && featureStrategy === "advanced" && (
                <div className="mt-4 bg-indigo-50/70 border border-indigo-200 rounded-2xl p-4 shadow-sm ring-1 ring-indigo-100/70">
                  <div className="flex items-center justify-between gap-2 mb-3 flex-wrap">
                    <div className="flex items-center gap-2">
                      <Sparkles className="w-4 h-4 text-indigo-600" />
                      <h4 className="text-xs font-black uppercase text-indigo-700 tracking-tight">
                        Per-Model Features Configuration
                      </h4>
                    </div>

                    <button
                      onClick={() => setStep(4)}
                      className="text-[13px] font-black px-3 py-1.5 rounded-lg bg-white hover:bg-indigo-50 text-indigo-700 border border-indigo-200 transition-all"
                    >
                      EDIT IN STEP 4
                    </button>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                    {selectedModels.map((modelName) => {
                      const features = selectedFeaturesPerModel[modelName] || [];
                      const count = features.length;
                      const isOptimized = optimizationResults.some(
                        (o) => o.model_name === modelName
                      );

                      return (
                    <div
                      key={modelName}
                      className="flex items-center justify-between bg-white rounded-xl p-3 text-sm border border-indigo-100 shadow-sm"
                    >
                          <div className="flex items-center gap-2 flex-1 min-w-0">
                            <span className="font-bold text-slate-700 truncate">
                              {modelName}
                            </span>
                            {isOptimized && (
                              <span className="text-[9px] font-black px-1.5 py-0.5 rounded-full bg-indigo-100 text-indigo-700 whitespace-nowrap">
                                ✓ OPT
                              </span>
                            )}
                          </div>

                          <span
                            className={`text-[12px] font-black px-2.5 py-1 rounded-full whitespace-nowrap ${
                              count > 0
                                ? "bg-emerald-100 text-emerald-700"
                                : "bg-rose-100 text-rose-700"
                            }`}
                          >
                            {count > 0 ? `${count} features` : "Not configured"}
                          </span>
                        </div>
                      );
                    })}
                  </div>

                  {/* Warning if some models are not configured */}
                  {selectedModels.some(
                    (m) => !selectedFeaturesPerModel[m] || selectedFeaturesPerModel[m].length === 0
                  ) && (
                    <div className="mt-3 bg-amber-50 border border-amber-200 rounded-xl p-3 text-[12px] font-bold text-amber-800">
                      ⚠ Some models are not configured. They will use all features unless you configure them in Step 4.
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="bg-white p-6 rounded-2xl border border-slate-200 shadow-sm">
              <h3 className="text-lg font-black text-slate-800 mb-1">Parameter Optimization</h3>

              <p className="text-sm text-slate-500 mb-5 leading-relaxed">
                Optimization will use the selected target, evaluation mode, selected models, chosen features, and balancing configuration.
              </p>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-4">
                <div>
                  <label className="block text-sm font-black uppercase text-slate-500 mb-2">Search Method</label>
                  <select
                    value={optimizationMethod}
                    onChange={(e) => setOptimizationMethod(e.target.value)}
                    className="h-12 w-full appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                  >
                    <option value="grid">Grid Search</option>
                    <option value="random">Random Search</option>
                  </select>
                </div>

                <div>
                  <label className="block text-sm font-black uppercase text-slate-500 mb-2">Evaluation Metric</label>
                  <select
                    value={optimizationMetric}
                    onChange={(e) => setOptimizationMetric(e.target.value)}
                    className="h-12 w-full appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100"
                  >
                    <option value="accuracy">Accuracy</option>
                    <option value="precision">Precision</option>
                    <option value="recall">Recall</option>
                    <option value="f1">F1 Score</option>
                    <option value="roc_auc">ROC-AUC</option>
                  </select>
                </div>

                
              </div>

              

              
              <div className="space-y-4">
                <h4 className="font-black text-slate-800">Optimization Control</h4>

                <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-[1.25fr_1fr_0.7fr_1.7fr] gap-4 items-end">
                  <div>
                    <label className="block text-sm font-black uppercase text-slate-500 mb-2">Model to Optimize</label>
                    <select
                      value={optimizationSelectedModel}
                      onChange={(e) => setOptimizationSelectedModel(e.target.value)}
                      disabled={isOptimizing}
                      className="h-12 w-full appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100 disabled:bg-slate-100 disabled:cursor-not-allowed"
                    >
                      <option value="">Select model</option>
                      {selectedModels.map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="block text-sm font-black uppercase text-slate-500 mb-2">Optimization Depth</label>
                    <select
                      value={optimizationLevel}
                      onChange={(e) => setOptimizationLevel(e.target.value)}
                      disabled={isOptimizing}
                      className="h-12 w-full appearance-none cursor-pointer bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100 disabled:bg-slate-100 disabled:cursor-not-allowed"
                    >
                      <option value="fast">Fast</option>
                      <option value="balanced">Balanced</option>
                      <option value="deep">Deep</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-sm font-black uppercase text-slate-500 mb-2">Trials</label>
                    <input
                      type="number"
                      min="1"
                      value={numTrials}
                      onChange={(e) => setNumTrials(e.target.value)}
                      disabled={isOptimizing}
                      className="h-12 w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-[15px] font-bold text-slate-700 shadow-sm outline-none transition-all hover:bg-white hover:border-indigo-300 focus:bg-white focus:border-indigo-400 focus:ring-4 focus:ring-indigo-100 disabled:bg-slate-100 disabled:cursor-not-allowed"
                    />
                  </div>

                <div className="flex gap-2 min-w-0">

                    <button
                      onClick={() => handleRunOptimization(optimizationSelectedModel)}
                      disabled={!optimizationSelectedModel || isOptimizing}
                      className={`h-12 min-w-[190px] px-5 py-3 rounded-xl font-black text-white shadow-lg transition-all hover:-translate-y-0.5 active:scale-95 whitespace-nowrap ${
                        (!optimizationSelectedModel || isOptimizing)
                          ? "bg-indigo-400 cursor-not-allowed shadow-none hover:translate-y-0"
                          : "bg-indigo-600 hover:bg-indigo-700 shadow-indigo-100"
                      }`}
                    >
                      {isOptimizing ? "Optimizing..." : "Run Optimization"}
                    </button>

                    <button
                      onClick={handleStopOptimization}
                      disabled={!isOptimizing}
                      className={`h-12 min-w-[78px] px-5 py-3 rounded-xl font-black text-white transition-all hover:-translate-y-0.5 active:scale-95 whitespace-nowrap ${
                        !isOptimizing
                          ? "bg-rose-300 cursor-not-allowed hover:translate-y-0"
                          : "bg-rose-600 hover:bg-rose-700 shadow-lg shadow-rose-100"
                      }`}
                    >
                      STOP
                    </button>
                  </div>
                </div>

                <div className="bg-white rounded-2xl border border-slate-200 p-4">
                  <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
                    <div>
                      <div className="text-[10px] font-black uppercase text-slate-400 mb-1">Progress</div>
                      <div className="font-bold text-slate-700">
                        {optimizationProgressText || "No optimization running."}
                      </div>
                    </div>

                    <div className="text-sm font-bold text-slate-700">
                      Elapsed: {optimizationElapsedSec}s
                    </div>
                  </div>

                  <div className="mt-4 w-full h-3 bg-slate-100 rounded-full overflow-hidden border border-slate-200">
                    <div
                      className={`h-full transition-all duration-300 ${
                        isOptimizing ? "bg-indigo-600 animate-pulse" : "bg-emerald-500"
                      }`}
                      style={{
                        width: isOptimizing
                          ? `${Math.min(95, 10 + optimizationElapsedSec * 3)}%`
                          : optimizationProgressText
                          ? "100%"
                          : "0%",
                      }}
                    />
                  </div>
                </div>

                <div className="space-y-4">
                  <h4 className="font-semibold text-slate-800">Saved Optimization Results</h4>

                  {optimizationResults.length === 0 && (
                    <div className="bg-white rounded-2xl border border-slate-200 p-4 text-sm text-slate-500">
                      No optimization results yet.
                    </div>
                  )}

                  {optimizationResults.map((item) => (
                    <div
                      key={item.model_name}
                      className="bg-white rounded-2xl border border-slate-200 p-4"
                    >
                      <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-4">
                        <div className="flex-1">
                          <div className="flex items-center gap-3 mb-2 flex-wrap">
                            <span className="font-black text-slate-800">{item.model_name}</span>

                            <span className="text-[12px] font-black px-2 py-1 rounded-full bg-emerald-100 text-emerald-700">
                              OPTIMIZED
                            </span>

                            {optimizationMeta?.recommended_model === item.model_name && (
                              <span title="Recommended model" className="text-indigo-600 text-lg leading-none">
                              
                            </span>
                            )}
                          </div>

                          <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-sm">
                            <div className="bg-slate-50 rounded-xl p-3 border">
                              <div className="text-[10px] font-black uppercase text-slate-400 mb-1">Default Score</div>
                              <div className="font-bold text-slate-700">{formatNum(item.default_score, 4)}</div>
                            </div>

                            <div className="bg-slate-50 rounded-xl p-3 border">
                              <div className="text-[10px] font-black uppercase text-slate-400 mb-1">Best Score</div>
                              <div className="font-bold text-emerald-700">{formatNum(item.best_score, 4)}</div>
                            </div>

                            <div className="bg-slate-50 rounded-xl p-3 border">
                              <div className="text-[10px] font-black uppercase text-slate-400 mb-1">Improvement</div>
                              <div className="font-bold text-indigo-700">{formatNum(item.improvement, 4)}</div>
                            </div>

                            <div className="bg-slate-50 rounded-xl p-3 border">
                              <div className="text-[10px] font-black uppercase text-slate-400 mb-1">Time</div>
                              <div className="font-bold text-slate-700">{formatNum(item.time_sec, 2)} sec</div>
                            </div>
                          </div>

                          <div className="mt-4">
                            <div className="text-xs font-black uppercase text-slate-400 mb-2">Best Parameters</div>
                            <pre className="bg-slate-50 border border-slate-200 rounded-xl p-3 text-xs overflow-auto text-slate-700">
                {JSON.stringify(item.best_params || {}, null, 2)}
                            </pre>
                          </div>
                        </div>

                        <div className="lg:w-72 space-y-2">
                          <label className="flex items-center gap-2">
                            <input
                              type="radio"
                              name={`final-mode-${item.model_name}`}
                              checked={item.final_training_mode === "optimized"}
                              onChange={() => handleChangeFinalTrainingMode(item.model_name, "optimized")}
                            />
                            Use optimized parameters
                          </label>

                          <label className="flex items-center gap-2">
                            <input
                              type="radio"
                              name={`final-mode-${item.model_name}`}
                              checked={item.final_training_mode === "default"}
                              onChange={() => handleChangeFinalTrainingMode(item.model_name, "default")}
                            />
                            Use default parameters
                          </label>

                          <label className="flex items-center gap-2">
                            <input
                              type="radio"
                              name={`final-mode-${item.model_name}`}
                              checked={item.final_training_mode === "excluded"}
                              onChange={() => handleChangeFinalTrainingMode(item.model_name, "excluded")}
                            />
                            Exclude from training
                          </label>
                        </div>
                      </div>
                    </div>
                  ))}

                  
                </div>
              </div>
              
            </div>
          </div>
        )}
        {/* STEP 6 */}
        {step === 6 && resultsSubView === "results" && (
            <div data-tour="results-section" className="space-y-10 pb-20 animate-in fade-in duration-700">
            <div className="bg-gradient-to-br from-slate-950 via-indigo-950 to-slate-900 text-white p-10 rounded-3xl shadow-2xl relative overflow-hidden">
              <div className="relative z-10 max-w-5xl">
                <div className="inline-flex items-center gap-2 rounded-full bg-white/10 border border-white/15 px-3 py-1 text-[11px] font-black uppercase tracking-widest text-indigo-100 mb-4">
                  <Activity className="w-3.5 h-3.5 text-emerald-300" />
                  Training evaluation
                </div>
                <h2 className="text-3xl font-black mb-3 uppercase tracking-tighter">
                  Model Performance Results
                </h2>
                <p className="text-sm text-slate-200 leading-relaxed max-w-3xl">
                  Models are ranked from the completed {resultsEvaluationDescription}. Use the ranking metric below to compare performance without changing the trained results.
                </p>
                <div className="mt-5 flex flex-wrap gap-2 text-xs font-bold">
                  <span className="rounded-full bg-white/10 border border-white/15 px-3 py-1.5 text-slate-100">
                    {trainMeta.used_balanced_data
                      ? `Balanced data: ${trainMeta.balancing_info || "applied"}`
                      : "Original data"}
                  </span>
                  {trainMeta.n_classes ? (
                    <span className="rounded-full bg-white/10 border border-white/15 px-3 py-1.5 text-slate-100">
                      {trainMeta.n_classes} classes
                    </span>
                  ) : null}
                  <span className="rounded-full bg-white/10 border border-white/15 px-3 py-1.5 text-slate-100 capitalize">
                    {trainedEvaluationMode === "split_kfold" ? "split + k-fold" : trainedEvaluationMode}
                  </span>
                </div>

                {resultsAveragingNote && (
                  <div className="mt-4 rounded-2xl border border-violet-300/30 bg-violet-400/10 px-4 py-3 text-sm font-bold text-violet-50">
                    {resultsAveragingNote}
                  </div>
                )}

                <div className="mt-6 flex flex-wrap gap-3">
                    <button
                      onClick={() => setStep(5)}
                      className="inline-flex items-center gap-2 bg-white text-slate-800 border border-white px-6 py-2.5 rounded-xl font-black text-[17px] hover:bg-slate-100 focus:outline-none focus:ring-2 focus:ring-white/40 transition-all shadow"
                    >
                      <ArrowLeft className="w-5 h-5" /> BACK
                    </button>

                  {trainingResults.length > 0 && (
                    <>
                    <button
                      onClick={handleOpenPrediction}
                      disabled={isLoadingPredictionSchema}
                      className={`inline-flex items-center gap-2 px-6 py-2.5 rounded-xl font-black text-[17px] transition-all shadow text-white ${
                        isLoadingPredictionSchema
                          ? "bg-emerald-400 cursor-not-allowed"
                          : "bg-emerald-600 hover:bg-emerald-700 focus:outline-none focus:ring-2 focus:ring-emerald-200"
                      }`}
                    >
             
                      {isLoadingPredictionSchema ? "Loading Prediction..." : "Test New Data"}
                    </button>

                    <button data-tour="results-continue"
                      onClick={handleOpenXai}
                      disabled={isLoadingXaiSetup}
                      className={`inline-flex items-center gap-2 px-6 py-2.5 rounded-xl font-black text-[17px] transition-all shadow text-white ${
                        isLoadingXaiSetup
                          ? "bg-violet-400 cursor-not-allowed"
                          : "bg-violet-600 hover:bg-violet-700 focus:outline-none focus:ring-2 focus:ring-violet-200 shadow-violet-900/20"
                      }`}
                    >
              
                      {isLoadingXaiSetup ? "Loading XAI..." : "XAI Page"} <ArrowRight className="w-5 h-5" />
                    </button>
                    </>
                  )}
                </div>
              </div>

              <div className="absolute top-0 right-0 p-8 opacity-10">
                <Activity size={120} />
              </div>
            </div>

            <div className="bg-white rounded-3xl shadow-sm border border-slate-200 p-6">
              <div className="flex items-center justify-between gap-4 flex-wrap">
               <div>
                  <h3 className="text-lg font-black text-slate-800 uppercase tracking-tight flex items-center gap-2">
                    
                  Model Results Ranking
                </h3>
                <p className="text-sm text-slate-500 mt-1">
                    The selected metric controls how models are ranked in this Results view.
                </p>
              </div>

                <div className="min-w-[220px]">
                  <label className="block text-xs font-black text-slate-500 uppercase mb-2">
                    Sort by
                  </label>
                  <select
                    value={resultsSortMetric}
                    onChange={(e) => setResultsSortMetric(e.target.value)}
                    className="w-full border border-slate-200 rounded-2xl px-4 py-3 font-bold text-slate-700 bg-white shadow-sm hover:border-violet-300 focus:outline-none focus:ring-2 focus:ring-violet-100 focus:border-violet-400 transition-all"
                  >
                    <option value="f1">F1 Score</option>
                    <option value="recall">Recall</option>
                    <option value="precision">Precision</option>
                    <option value="accuracy">Accuracy</option>
                    <option value="auc">AUC</option>
                  </select>
                </div>
              </div>

              {bestBySelectedMetric && (
                  <div data-tour="best-model" className="mt-5 rounded-2xl bg-gradient-to-r from-violet-50 to-cyan-50 border border-violet-100 px-5 py-4">
                  <div className="flex items-center justify-between gap-4 flex-wrap">
                    <div>
                      <div className="text-[10px] font-black uppercase tracking-widest text-violet-500 mb-1">
                        Top ranked model
                      </div>
                      <p className="text-sm font-black text-slate-800">
                        {bestBySelectedMetric.model_name}
                      </p>
                    </div>
                    <span className="inline-flex items-center rounded-full bg-white border border-violet-100 px-3 py-1.5 text-xs font-black text-violet-700 shadow-sm">
                      {resultMetricLabels[resultsSortMetric]}: {formatDash(bestBySelectedMetric[resultsSortMetric], 4)}
                    </span>
                  </div>
              </div>
              )}
            </div>

           <div className="bg-white rounded-3xl shadow-sm border border-slate-200 overflow-hidden">
              <div className="p-6 border-b border-slate-200 bg-slate-50 flex items-center justify-between gap-4 flex-wrap">
                <div>
                  <h3 className="font-black text-slate-800 uppercase tracking-tight">Performance Metrics</h3>
                  <p className="text-sm text-slate-500 mt-1">
                    Accuracy, precision, recall, F1, and AUC are shown exactly as returned by training.
                  </p>
                </div>

                {trainingResults.length > 0 && (
                  <button
                    onClick={handleDownloadResultsReport}
                    className="inline-flex items-center gap-2 bg-slate-800 text-white px-6 py-2.5 rounded-xl font-black text-[17px] hover:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-200 transition-all shadow"
                  >
                    <Download className="w-5 h-5" /> DOWNLOAD RESULTS
                  </button>
                )}
              </div>
              <div className="overflow-x-auto">
              <table data-tour="metrics-table" className="w-full min-w-[900px] text-left border-collapse">
               <thead className="bg-slate-50 border-b border-slate-200 text-center">
                  <tr className="text-xs font-black uppercase text-slate-600 tracking-[0.18em]">
                    <th className="px-8 py-5 text-left">Model</th>
                    <th className="px-8 py-5">Accuracy</th>
                    <th className="px-8 py-5 text-blue-600">Precision{isMulticlassResults ? " (macro)" : ""}</th>
                    <th className="px-8 py-5 text-green-600">Recall{isMulticlassResults ? " (macro)" : ""}</th>
                    <th className="px-8 py-5 text-purple-600">F1{isMulticlassResults ? " (macro)" : ""}</th>
                    <th className="px-8 py-5 text-amber-600">AUC</th>
                    <th className="px-8 py-5">Export</th>
                  </tr>
                </thead>

                <tbody className="divide-y text-center">
                  {sortedTrainingResults.map((res, i) => (
                    <tr key={i} className={`hover:bg-violet-50/40 transition-all ${i === 0 ? "bg-violet-50/50" : ""}`}>
                      <td className="px-8 py-5 text-left font-black text-slate-700">
                        <div className="flex flex-col">
                          <div className="flex items-center gap-2">
                            {res.model_name}
                            {i === 0 && (
                              <span className="rounded-full bg-violet-100 text-violet-700 px-2 py-0.5 text-[9px] font-black uppercase tracking-wide">
                                Best
                              </span>
                            )}
                          </div>

                          {res.optimized && (
                            <span className="mt-1 inline-block text-[10px] font-semibold px-2 py-1 rounded-full bg-slate-100 text-slate-500 border border-slate-200 w-fit">
                              optimized params
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-8 py-5 font-bold text-slate-500">{formatPercent(res.accuracy)}</td>
                      <td className="px-8 py-5 font-bold text-blue-500">{formatPercent(res.precision)}</td>
                      <td className="px-8 py-5 font-bold text-green-500">{formatPercent(res.recall)}</td>
                      <td className="px-8 py-5 font-black text-purple-600 bg-purple-50/30">{formatPercent(res.f1)}</td>
                      <td className="px-8 py-5 font-black text-amber-600 bg-amber-50/30">{formatNum(res.auc, 4)}</td>
                      <td className="px-8 py-5">
                      <button
                        onClick={() => handleDownloadModel(res.model_name)}
                        className="inline-flex items-center gap-2 bg-slate-800 text-white px-4 py-2 rounded-xl font-black hover:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-200 transition-all shadow"
                      >
                          <Download className="w-4 h-4" /> SAVE
                        </button>
                      </td>
                    </tr>
                  ))}

                  {trainingResults.length === 0 && (
                    <tr>
                      <td colSpan={7} className="px-8 py-10 text-center text-slate-400 font-bold">
                        No results received from server.
                      </td>
                    </tr>
                )}
              </tbody>
            </table>
            </div>
          </div>

            {/* Error metrics (binary only) */}
            {isBinaryResults && (
            <div className="bg-white rounded-3xl shadow-sm border border-slate-200 overflow-hidden">
              <div className="p-6 border-b border-slate-200 bg-slate-50/70 flex items-center justify-between gap-4 flex-wrap">
               <div>
                  <h3 className="font-black text-slate-800 uppercase tracking-tight flex items-center gap-2">
                    
                    Probability Error Metrics (binary only)
                  </h3>
                  <span className="text-xs font-bold text-slate-500">
                    MAE/MSE/RMSE/MaxError computed only when binary proba exists
                  </span>
                </div>

                <button
                  onClick={handleDownloadErrorsReport}
                  className="inline-flex items-center gap-2 bg-slate-800 text-white px-4 py-2 rounded-xl font-black hover:bg-slate-900 transition-all shadow"
                >
                  <Download className="w-4 h-4" /> DOWNLOAD ERROR TABLE
                </button>
              </div>

              <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] text-left border-collapse">
                <thead className="bg-slate-100/80 border-b border-slate-200 text-center">
                  <tr className="text-xs font-black uppercase text-slate-600 tracking-[0.18em]">
                    <th className="px-8 py-5 text-left">Model</th>
                    <th className="px-8 py-5">MAE</th>
                    <th className="px-8 py-5">MSE</th>
                    <th className="px-8 py-5">RMSE</th>
                    <th className="px-8 py-5">Max Error</th>
                  </tr>
                </thead>

                <tbody className="divide-y divide-slate-200 text-center bg-white">
                  {sortedTrainingResults.map((res, i) => {
                    const e = res?.errors;
                    return (
                      <tr key={i} className="hover:bg-slate-50 transition-all">
                        <td className="px-8 py-5 text-left font-black text-slate-700">
                          <div className="flex flex-col">
                            <div>{res.model_name}</div>

                            {res.optimized && (
                              <span className="mt-1 inline-block text-[12px] font-semibold px-2 py-1 rounded-full bg-slate-100 text-slate-500 border border-slate-200 w-fit">
                                optimized params
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="px-8 py-5 font-bold text-slate-600">{e ? formatDash(e.mae, 6) : "—"}</td>
                        <td className="px-8 py-5 font-bold text-slate-600">{e ? formatDash(e.mse, 6) : "—"}</td>
                        <td className="px-8 py-5 font-bold text-slate-600">{e ? formatDash(e.rmse, 6) : "—"}</td>
                      <td className="px-8 py-5 font-bold text-slate-600">{e ? formatDash(e.max_error, 6) : "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            </div>
          </div>
          )}

            {/* Confusion Matrix Cards (Top 6) */}
            {sortedTrainingResults?.some((res) => res?.cm_matrix) &&  (
              <div className="bg-white rounded-3xl shadow-sm border border-slate-200 p-6 space-y-6" data-tour="confusion-matrix">
                <div className="flex items-center justify-between gap-4 flex-wrap">
                  <div>
                    <h3 className="text-xl font-black text-slate-800 uppercase tracking-tight flex items-center gap-2">
                       Confusion Matrices
                    </h3>
                    <p className="text-sm text-slate-500 mt-1 max-w-2xl">
                      The confusion matrix shows how many samples were correctly and incorrectly classified for each class.
                    </p>
                  </div>

                  {shouldShowConfusionPreview && (
                    <button
                      onClick={handleDownloadConfusionMatrices}
                      className="inline-flex items-center gap-2 bg-slate-800 text-white px-4 py-2 rounded-xl font-black hover:bg-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-200 transition-all shadow"
                    >
                      <Download className="w-4 h-4" /> DOWNLOAD CONFUSION MATRICES
                    </button>
                  )}
                </div>

                {shouldShowConfusionPreview ? (
                  <div
                    ref={confusionSectionRef}
                    className={`${confusionGridClass} overflow-visible`}
                  >
                    {sortedTrainingResults.slice(0, 6).map((res, i) => (
                      <div
                        key={i}
                        className="bg-slate-50/60 p-6 rounded-2xl border border-slate-200 shadow-sm hover:shadow-md transition-all overflow-visible"
                      >
                        <div className="flex justify-between items-start mb-6 border-b border-slate-200 pb-3">
  
                          <div className="flex flex-col">
                            <span className="text-[12px] font-black text-blue-600 uppercase tracking-widest">
                              {res.model_name}
                            </span>

                            {res.optimized && (
                              <span className="mt-1 inline-block text-[12px] font-semibold px-2 py-1 rounded-full bg-slate-100 text-slate-500 border border-slate-200 w-fit">
                                optimized params
                              </span>
                            )}
                          </div>

                          <span className="text-[12px] bg-slate-100 px-2 py-1 rounded font-bold">
                            RANK #{i + 1}
                          </span>

                        </div>

                        {isBinaryResults && res?.cm ? (
                          <div className="grid grid-cols-2 gap-3">
                            <div className="bg-emerald-50 p-4 rounded-2xl border border-emerald-100 flex flex-col items-center">
                              <span className="text-[8px] font-black text-emerald-600 uppercase mb-1">
                                True Positive
                              </span>
                              <span className="text-xl font-black text-emerald-700">{res.cm.tp}</span>
                            </div>

                            <div className="bg-rose-50 p-4 rounded-2xl border border-rose-100 flex flex-col items-center">
                              <span className="text-[8px] font-black text-rose-600 uppercase mb-1">
                                False Negative
                              </span>
                              <span className="text-xl font-black text-rose-700">{res.cm.fn}</span>
                            </div>

                            <div className="bg-amber-50 p-4 rounded-2xl border border-amber-100 flex flex-col items-center">
                              <span className="text-[8px] font-black text-amber-600 uppercase mb-1">
                                False Positive
                              </span>
                              <span className="text-xl font-black text-amber-700">{res.cm.fp}</span>
                            </div>

                            <div className="bg-blue-50 p-4 rounded-2xl border border-blue-100 flex flex-col items-center">
                              <span className="text-[8px] font-black text-blue-600 uppercase mb-1">
                                True Negative
                              </span>
                              <span className="text-xl font-black text-blue-700">{res.cm.tn}</span>
                            </div>
                          </div>
                        ) : res?.cm_matrix ? (
                          <ConfusionMatrixTable
                            cm={res.cm_matrix}
                            labels={res.cm_labels || []}
                          />
                        ) : (
                          <div className="bg-slate-50 border border-slate-200 rounded-2xl p-5 text-sm text-slate-600 font-bold">
                            No confusion matrix available.
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="rounded-2xl border border-slate-200 bg-slate-50 px-5 py-6 text-sm font-bold text-slate-600">
                    Confusion matrix preview is hidden for targets with more than 5 classes to keep the UI readable.
                  </div>
                )}
              </div>
            )}

            {/* Diagnostics and navigation */}
            <div className="bg-white rounded-3xl shadow-sm border border-slate-200 p-8">
              <div className="flex items-center justify-between mb-5 flex-wrap gap-4">
                <div>
                  <h3 className="text-xl font-black text-slate-800 uppercase tracking-tight">
                    Diagnostics
                  </h3>
                  <p className="text-sm text-slate-500 mt-1">
                    Review model generalization gaps before saving or explaining the selected model.
                  </p>
                </div>

              </div>

              <div className="mt-6 space-y-4">
                    <div className="bg-slate-50 rounded-2xl border border-slate-200 p-5">
                      <div className="flex items-center justify-between gap-4 flex-wrap">
                       <div>
                          <h3 className="text-lg font-black text-slate-800 uppercase tracking-tight">
                            Overfitting Gap Ranking
                          </h3>
                          <p className="text-sm text-slate-500 mt-1">
                            Models are sorted from the smallest gap to the largest gap.
                          </p>
                        </div>

                        <div className="min-w-[220px]">
                          <label className="block text-xs font-black text-slate-500 uppercase mb-2">
                            Gap metric
                          </label>
                          <select
                            value={overfittingGapMetric}
                            onChange={(e) => setOverfittingGapMetric(e.target.value)}
                            className="w-full border border-slate-200 rounded-2xl px-4 py-3 font-bold text-slate-700 bg-white shadow-sm hover:border-emerald-300 focus:outline-none focus:ring-2 focus:ring-emerald-100 focus:border-emerald-400 transition-all"
                          >
                            <option value="f1">F1 Score</option>
                            <option value="recall">Recall</option>
                            <option value="precision">Precision</option>
                            <option value="accuracy">Accuracy</option>
                            <option value="auc">AUC</option>
                          </select>
                        </div>
                        <button
                          type="button"
                          onClick={handleDownloadOverfittingResults}
                          disabled={isDownloadingOverfitting || !trainingResults?.length}
                          className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-slate-900 text-white font-black hover:bg-slate-800 shadow-lg transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          <Download className="w-4 h-4" />
                          {isDownloadingOverfitting ? "Preparing..." : "Download Overfitting Results"}
                        </button>
                      </div>
                    </div>

                    <OverfittingOverviewCard
                      results={sortedTrainingResults}
                      gapMetric={overfittingGapMetric}
                    />
                  </div>
            </div>
          </div>
        )}
        
        {/* STEP 7 */}
      {step === 7 && (
          <div className="space-y-8 animate-in fade-in duration-700 pb-20">
            {/* HEADER */}
              <div data-tour="xai-section" className="bg-gradient-to-br from-slate-950 via-indigo-950 to-slate-900 text-white p-10 rounded-3xl shadow-2xl relative overflow-hidden">
              <div className="relative z-10 flex items-start justify-between gap-6 flex-wrap">
               <div className="max-w-3xl">
                  <div className="inline-flex items-center gap-2 rounded-full bg-white/10 border border-white/15 px-3 py-1 text-[11px] font-black uppercase tracking-widest text-violet-100 mb-4">
                    <Sparkles className="w-3.5 h-3.5 text-violet-300" />
                    Explainability workspace
                  </div>
                  <h2 className="text-3xl font-black mb-3 uppercase tracking-tighter flex items-center gap-2">
                   
                    Explainable AI (XAI)
                  </h2>
                  <p className="text-slate-200 text-sm leading-relaxed">
                    Run PIA, SHAP, LIME, and DiCE independently against the trained models to understand global feature behavior and individual prediction changes.
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-3">
                  <button
                    onClick={() => setStep(6)}
                    className="flex items-center gap-2 bg-white text-slate-800 border border-white px-6 py-2.5 rounded-xl font-black text-[17px] hover:bg-slate-100 shadow-sm transition-all"
                  >
                    <ArrowLeft className="w-5 h-5" /> Back 
                  </button>
                  <button
                    onClick={() => { setStep(9); handleFetchWorkflowHistory(); }}
                    className="flex items-center gap-2 bg-violet-600 text-white px-6 py-2.5 rounded-xl font-black text-[17px] hover:bg-violet-700 transition-all shadow-sm shadow-violet-900/20"
                  >
                    Workflow Review <ArrowRight className="w-5 h-5" />
                  </button>
                </div>
              </div>

              <div className="relative z-10 mt-7 grid grid-cols-1 md:grid-cols-4 gap-4 text-sm">
                <div className="bg-white/10 rounded-2xl border border-white/15 p-4">
                  <div className="text-[12px] font-black uppercase text-slate-300 mb-1">Target</div>
                  <div className="font-bold text-white">{xaiSetup?.target || "N/A"}</div>
                </div>

                <div className="bg-white/10 rounded-2xl border border-white/15 p-4">
                  <div className="text-[12px] font-black uppercase text-slate-300 mb-1">Evaluation Mode</div>
                  <div className="font-bold text-white">{xaiSetup?.evaluation_mode || "N/A"}</div>
                </div>

                <div className="bg-white/10 rounded-2xl border border-white/15 p-4">
                  <div className="text-[12px] font-black uppercase text-slate-300 mb-1">Trained Models</div>
                  <div className="font-bold text-white">{eligibleXaiModels.length}</div>
                </div>

                <div className="bg-white/10 rounded-2xl border border-white/15 p-4">
                  <div className="text-[12px] font-black uppercase text-slate-300 mb-1">SHAP Models</div>
                  <div className="font-bold text-white">{shapEligibleModels.length}</div>
                </div>
              </div>

              <div className="relative z-10 mt-5 bg-white/10 border border-white/15 text-white rounded-3xl p-5">
               <div className="flex items-center gap-2 mb-2">
         
                  <h3 className="font-black uppercase tracking-wide">XAI guide</h3>
               </div>
               <p className="text-sm text-slate-200 leading-relaxed">
                  Use PIA for broad feature importance, SHAP/LIME for class-specific explanations, and DiCE for actionable counterfactuals.
               </p>
              </div>
              <div className="absolute top-0 right-0 p-8 opacity-10">
                <Brain size={130} />
              </div>
            </div>

            {/* XAI Methods - Stacked Vertically */}
            <div className="space-y-6">
              {/* PIA CARD */}
                <div data-tour="pia-section" className="bg-white rounded-3xl shadow-sm border border-slate-200 overflow-hidden">
                <div className="bg-gradient-to-br from-emerald-50 to-emerald-100/40 border-b border-emerald-100 p-6">
                  <div className="flex items-start justify-between gap-3 flex-wrap">
                    <div className="flex items-center gap-3">
                      <div className="bg-emerald-600 w-11 h-11 rounded-2xl flex items-center justify-center shadow-md shadow-emerald-200">
                        <BarChart3 className="text-white w-5 h-5" />
                      </div>
                      <div>
                        <h3 className="text-xl font-black text-slate-800">
                          PIA — Permutation Importance
                        </h3>
                        <p className="text-xs text-slate-500 mt-0.5">
                          Measures how much performance drops when each feature is shuffled.
                        </p>
                      </div>
                    </div>

                    <span className="text-[12px] font-black px-3 py-1.5 rounded-full bg-white text-emerald-700 border border-emerald-200">
                      {eligibleXaiModels.length} model{eligibleXaiModels.length !== 1 ? "s" : ""} available
                    </span>
                  </div>
                </div>

                <div className="p-6 space-y-6">
                  <div className="grid grid-cols-1 md:grid-cols-[1fr_120px_120px_auto] gap-4">
                    <div>
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">Model</label>
                      <select
                        value={piaModel}
                        onChange={(e) => setPiaModel(e.target.value)}
                        className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-emerald-500 outline-none"
                      >
                        <option value="">Select model</option>
                        {eligibleXaiModels.map((m) => (
                          <option key={m} value={m}>{m}</option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">Top N</label>
                      <input
                        type="number"
                        min="1"
                        value={piaTopN}
                        onChange={(e) => setPiaTopN(Math.max(1, parseInt(e.target.value || "25")))}
                        className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-emerald-500 outline-none"
                      />
                    </div>

                    <div>
                        <label className="block text-xs font-black uppercase text-slate-500 mb-2">Repeats <HelpTooltip text="Number of times each feature is permuted. More repeats give more stable importance scores but take longer. 30 is a good default." /></label>
                      <input
                        type="number"
                        min="1"
                        max="200"
                        value={piaRepeats}
                        onChange={(e) => setPiaRepeats(Math.max(1, Math.min(200, parseInt(e.target.value || "30"))))}
                        className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-emerald-500 outline-none"
                      />
                    </div>

                    <div className="flex items-end">
                      <button
                        onClick={handleRunPia}
                        disabled={!piaModel || isRunningPia}
                        className={`px-6 py-3 rounded-2xl font-black text-white shadow-lg transition-all whitespace-nowrap ${
                          !piaModel || isRunningPia
                            ? "bg-emerald-400 cursor-not-allowed shadow-none"
                            : "bg-emerald-600 hover:bg-emerald-700 shadow-emerald-200"
                        }`}
                      >
                        {isRunningPia ? "RUNNING..." : "RUN PIA"}
                      </button>
                    </div>
                  </div>

                  {piaResults?.result ? (
                    <div className="space-y-6">

                      <div>
                        <h4 className="text-sm font-black uppercase text-slate-700 mb-3 tracking-wide">
                          Feature Importance Ranking
                        </h4>
                        <ImportanceBars
                          rows={piaResults.result.rows || []}
                          color="bg-emerald-600"
                        />
                      </div>

                      <div className="space-y-4">
                        <h4 className="text-sm font-black uppercase text-slate-700 tracking-wide">
                          Visualizations
                        </h4>

                        <XaiImageCard
                          title="Global Bar Plot"
                          description="Top features ranked by performance drop."
                          imageUrl={piaResults.result.plots?.bar_plot}
                          downloadUrl={piaResults.result.downloads?.bar_plot}
                          accent="emerald"
                        />

                        <XaiImageCard
                          title="Distribution Box Plot"
                          description="Stability across permutation repeats."
                          imageUrl={piaResults.result.plots?.box_plot}
                          downloadUrl={piaResults.result.downloads?.box_plot}
                          accent="emerald"
                        />
                      </div>

                      {piaResults.result.downloads?.excel && (
                        <button
                          type="button"
                          onClick={() =>
                            triggerFileDownload(
                              piaResults.result.downloads.excel,
                              `pia_${piaModel || "model"}_results.xlsx`
                            )
                          }
                          className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-slate-900 text-white font-black hover:bg-slate-800 shadow-lg transition-all"
                        >
                          <Download className="w-4 h-4" />
                          Download PIA Results (Excel)
                        </button>
                      )}
                    </div>
                  ) : (
                    <div className="bg-slate-50 rounded-2xl border-2 border-dashed border-slate-200 p-8 text-center">
                      <BarChart3 className="w-10 h-10 text-slate-300 mx-auto mb-3" />
                      <div className="text-sm text-slate-500 font-bold">
                        Select a trained model and run PIA to see results.
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {/* SHAP CARD */}
                <div data-tour="shap-section" className="bg-white rounded-3xl shadow-sm border border-slate-200 overflow-hidden">
                <div className="bg-gradient-to-br from-violet-50 to-violet-100/40 border-b border-violet-100 p-6">
                  <div className="flex items-start justify-between gap-3 flex-wrap">
                    <div className="flex items-center gap-3">
                      <div className="bg-violet-600 w-11 h-11 rounded-2xl flex items-center justify-center shadow-md shadow-violet-200">
                        <Sparkles className="text-white w-5 h-5" />
                      </div>
                      <div>
                        <h3 className="text-xl font-black text-slate-800">
                          SHAP Global Analysis
                        </h3>
                        <p className="text-xs text-slate-500 mt-0.5">
                          Tree-based model explanations with impact direction.
                        </p>
                      </div>
                    </div>

                    <span className="text-[12px] font-black px-3 py-1.5 rounded-full bg-white text-violet-700 border border-violet-200">
                      {shapEligibleModels.length} SHAP-ready model{shapEligibleModels.length !== 1 ? "s" : ""}
                    </span>
                  </div>
                </div>

                <div className="p-6 space-y-6">
                  <div className="grid grid-cols-1 md:grid-cols-[1fr_120px_auto] gap-4">
                    <div>
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">Model</label>
                      <select
                        value={shapModel}
                        onChange={(e) => setShapModel(e.target.value)}
                        className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-violet-500 outline-none"
                      >
                        <option value="">Select SHAP-supported model</option>
                        {shapEligibleModels.map((m) => (
                          <option key={m} value={m}>{m}</option>
                        ))}
                      </select>

                      {eligibleXaiModels.length > 0 && shapEligibleModels.length === 0 && (
                        <p className="text-xs text-amber-600 mt-2 font-bold">
                          ⚠️ No trained tree-based model is available for SHAP.
                        </p>
                      )}
                    </div>

                    <div>
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">Top N</label>
                      <input
                        type="number"
                        min="1"
                        value={shapTopN}
                        onChange={(e) => setShapTopN(Math.max(1, parseInt(e.target.value || "25")))}
                        className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-violet-500 outline-none"
                      />
                    </div>

                    <div className="flex items-end">
                      <button
                        onClick={handleRunShap}
                        disabled={!shapModel || isRunningShap}
                        className={`px-6 py-3 rounded-2xl font-black text-white shadow-lg transition-all whitespace-nowrap ${
                          !shapModel || isRunningShap
                            ? "bg-violet-400 cursor-not-allowed shadow-none"
                            : "bg-violet-600 hover:bg-violet-700 shadow-violet-200"
                        }`}
                      >
                        {isRunningShap ? "RUNNING..." : "RUN SHAP"}
                      </button>
                    </div>
                  </div>

                  {(xaiClassNames.length > 1 || xaiSetup?.n_rows > 150) && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                      {xaiClassNames.length > 1 && (
                        <div>
                          <label className="block text-xs font-black uppercase text-slate-500 mb-2">Class to Explain</label>
                          <select
                            value={shapClassIndex}
                            onChange={(e) => setShapClassIndex(parseInt(e.target.value))}
                            className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-violet-500 outline-none"
                          >
                            {xaiClassNames.map((name, i) => (
                              <option key={i} value={i}>{i}</option>
                            ))}
                          </select>
                          <ClassMappingNote
                            classNames={xaiClassNames}
                            mappingInfo={xaiTargetMapping}
                            accent="violet"
                          />
                        </div>
                      )}
                      {xaiSetup?.n_rows > 150 && (
                        <div>
                            <label className="block text-xs font-black uppercase text-slate-500 mb-2">Sample Size <HelpTooltip text="Number of rows to use for SHAP computation. Smaller samples run faster but may be less accurate. For large datasets, 150-300 is recommended." /></label>
                          <input
                            type="number"
                            min="10"
                            max={xaiSetup.n_rows}
                            value={shapSampleSize}
                            onChange={(e) => setShapSampleSize(Math.max(10, Math.min(xaiSetup.n_rows, parseInt(e.target.value || "150"))))}
                            className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-violet-500 outline-none"
                          />
                          <p className="text-xs text-slate-500 mt-1">Rows to sample for SHAP. Max: {xaiSetup.n_rows}.</p>
                        </div>
                      )}
                    </div>
                  )}

                  {shapResults?.result ? (
                    <div className="space-y-6">
                    <div className="bg-violet-50 border border-violet-200 rounded-2xl p-4 text-sm text-violet-800">
                      <div className="font-bold">
                          Explained class: <span className="uppercase">
                            {shapResults.result.class_explained?.explained_class_index !== undefined
                              ? getClassOptionLabel(
                                  shapResults.result.class_explained.explained_class_index,
                                  xaiClassNames,
                                  xaiTargetMapping
                                )
                              : "N/A"}
                          </span>
                      </div>
                        {shapResults.result.total_features !== undefined && (
                          <div className="mt-1 text-xs text-violet-700">
                            Showing top {shapResults.result.displayed_features} of {shapResults.result.total_features} features.
                          </div>
                        )}
                      </div>

                      <div>
                        <h4 className="text-sm font-black uppercase text-slate-700 mb-3 tracking-wide">
                          Global Feature Importance
                        </h4>
                        <ImportanceBars
                          rows={shapResults.result.global_importance || []}
                          color="bg-violet-600"
                        />
                      </div>

                      <div className="space-y-4">
                        <h4 className="text-sm font-black uppercase text-slate-700 tracking-wide">
                          Visualizations
                        </h4>

                        <XaiImageCard
                          title="Global Bar Plot"
                          description="Mean absolute SHAP impact across samples."
                          imageUrl={shapResults.result.plots?.bar_plot}
                          downloadUrl={shapResults.result.downloads?.bar_plot}
                          accent="violet"
                        />

                        <XaiImageCard
                          title="Beeswarm Plot"
                          description="Direction and strength of feature impact."
                          imageUrl={shapResults.result.plots?.beeswarm_plot}
                          downloadUrl={shapResults.result.downloads?.beeswarm_plot}
                          accent="violet"
                        />
                      </div>

                      {shapResults.result.downloads?.excel && (
                        <button
                          type="button"
                          onClick={() =>
                            triggerFileDownload(
                              shapResults.result.downloads.excel,
                              `shap_${shapModel || "model"}_results.xlsx`
                            )
                          }
                          className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-slate-900 text-white font-black hover:bg-slate-800 shadow-lg transition-all"
                        >
                          <Download className="w-4 h-4" />
                          Download SHAP Results (Excel)
                        </button>
                      )}
                    </div>
                  ) : (
                    <div className="bg-slate-50 rounded-2xl border-2 border-dashed border-slate-200 p-8 text-center">
                      <Sparkles className="w-10 h-10 text-slate-300 mx-auto mb-3" />
                      <div className="text-sm text-slate-500 font-bold">
                        Select a SHAP-supported model and run SHAP to see results.
                      </div>
                    </div>
                  )}
                </div>
              </div>
              {/* ============================================ */}
              {/* LIME — GLOBAL + LOCAL IN ONE CARD          */}
              {/* ============================================ */}
                <div data-tour="lime-section" className="bg-white rounded-3xl shadow-sm border border-slate-200 overflow-hidden">
                {/* HEADER */}
                <div className="bg-gradient-to-br from-emerald-50 to-emerald-100/40 border-b border-emerald-100 p-6">
                  <div className="flex items-start justify-between gap-3 flex-wrap">
                    <div className="flex items-center gap-3">
                      <div className="bg-emerald-600 w-11 h-11 rounded-2xl flex items-center justify-center shadow-md shadow-emerald-200">
                        <BarChart3 className="text-white w-5 h-5" />
                      </div>
                      <div>
                        <h3 className="text-xl font-black text-slate-800">
                          LIME — Local Interpretable Model-Agnostic Explanations
                        </h3>
                        <p className="text-xs text-slate-500 mt-0.5">
                          Run global feature importance across many samples, or explain a single sample locally.
                        </p>
                      </div>
                    </div>

                    <span className="text-[12px] font-black px-3 py-1.5 rounded-full bg-white text-emerald-700 border border-emerald-200">
                      {(xaiSetup?.available_models || []).length} model{(xaiSetup?.available_models || []).length !== 1 ? "s" : ""} available
                    </span>
                  </div>

                  {/* MODEL SELECTOR — shared between global and local */}
                  <div className="mt-5">
                    <label className="block text-xs font-black uppercase text-slate-500 mb-2">
                      Model (used for both Global and Local)
                    </label>
                    <select
                      value={limeModel}
                      onChange={(e) => {
                        setLimeModel(e.target.value);
                        setLimeGlobalResult(null);
                        setLimeLocalResult(null);
                        setLimeSelectedSampleIndex(null);
                        setLimeSelectedSampleData(null);
                      }}
                      className="w-full md:w-1/2 bg-white border border-emerald-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-emerald-500 outline-none"
                    >
                      <option value="">Select model</option>
                      {(xaiSetup?.available_models || []).map((m) => (
                        <option key={m} value={m}>{m}</option>
                      ))}
                    </select>
                  </div>
                </div>

                {/* ============================================ */}
                {/* GLOBAL SECTION                              */}
                {/* ============================================ */}
                <div className="p-6 border-b border-slate-100">
                  <div className="flex items-center gap-2 mb-4">
                    
                    <h4 className="text-lg font-black text-slate-800 uppercase tracking-tight">
                      Global LIME
                    </h4>
                    <span className="text-[10px] font-black px-2.5 py-1 rounded-full bg-emerald-100 text-emerald-700">
                      Many samples
                    </span>
                  </div>

                  <p className="text-sm text-slate-500 mb-5">
                    Aggregates LIME contributions across many samples to produce a global feature importance ranking.
                    Computed on the full dataset (training + evaluation).
                  </p>

                  <div className="grid grid-cols-1 md:grid-cols-[1fr_140px_140px_auto] gap-4 mb-6">
                    <div>
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">
                        Samples to explain
                      </label>
                      <input
                        type="number"
                        min="10"
                        max="2000"
                        value={limeGlobalNSamples}
                        onChange={(e) => setLimeGlobalNSamples(e.target.value)}
                        className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-emerald-500 outline-none"
                      />
                      <p className="text-[10px] text-slate-400 mt-1">Default 300. Higher = more stable but slower.</p>
                    </div>

                    <div>
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">
                        Top features
                      </label>
                      <input
                        type="number"
                        min="5"
                        max="50"
                        value={limeGlobalTopN}
                        onChange={(e) => setLimeGlobalTopN(e.target.value)}
                        className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-emerald-500 outline-none"
                      />
                    </div>

                    <div className="hidden md:block" />

                    <div className="flex items-end">
                      <button
                        onClick={handleRunLimeGlobal}
                        disabled={!limeModel || isRunningLimeGlobal}
                        className={`px-6 py-3 rounded-2xl font-black text-white shadow-lg transition-all whitespace-nowrap ${
                          !limeModel || isRunningLimeGlobal
                            ? "bg-emerald-400 cursor-not-allowed shadow-none"
                            : "bg-emerald-600 hover:bg-emerald-700 shadow-emerald-200"
                        }`}
                      >
                        {isRunningLimeGlobal ? "RUNNING..." : "RUN GLOBAL LIME"}
                      </button>
                    </div>
                  </div>

                  {xaiClassNames.length > 1 && (
                    <div className="mb-4">
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">Class to Explain</label>
                      <select
                        value={limeGlobalClassIndex}
                        onChange={(e) => setLimeGlobalClassIndex(parseInt(e.target.value))}
                        className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-emerald-500 outline-none"
                      >
                        {xaiClassNames.map((name, i) => (
                          <option key={i} value={i}>{i}</option>
                        ))}
                      </select>
                      <ClassMappingNote
                        classNames={xaiClassNames}
                        mappingInfo={xaiTargetMapping}
                        accent="emerald"
                      />
                    </div>
                  )}

                  {limeGlobalResult?.result ? (
                    <div className="space-y-6">
                    <div className="bg-emerald-50 border border-emerald-200 rounded-2xl p-4 text-sm text-emerald-800">
                      <div className="font-bold">
                          Explained class: <span className="uppercase">
                            {limeGlobalResult.result.class_explained?.explained_class_index !== undefined
                              ? getClassOptionLabel(
                                  limeGlobalResult.result.class_explained.explained_class_index,
                                  xaiClassNames,
                                  xaiTargetMapping
                                )
                              : "N/A"}
                          </span>
                      </div>
                        <div className="mt-1 text-xs text-emerald-700">
                          Aggregated across {limeGlobalResult.result.n_samples_explained} samples — showing top {limeGlobalResult.result.displayed_features} of {limeGlobalResult.result.total_features} features.
                        </div>
                      </div>

                      <div>
                        <h5 className="text-sm font-black uppercase text-slate-700 mb-3 tracking-wide">
                          Global Feature Importance
                        </h5>
                        <ImportanceBars
                          rows={limeGlobalResult.result.global_importance || []}
                          color="bg-emerald-600"
                        />
                      </div>

                      <XaiImageCard
                        title="Global Bar Plot"
                        description="Mean absolute LIME contribution across samples."
                        imageUrl={limeGlobalResult.result.plots?.bar_plot}
                        downloadUrl={limeGlobalResult.result.downloads?.bar_plot}
                        accent="emerald"
                      />

                      {limeGlobalResult.result.downloads?.excel && (
                        <button
                          type="button"
                          onClick={() =>
                            triggerFileDownload(
                              limeGlobalResult.result.downloads.excel,
                              `lime_global_${limeModel || "model"}_results.xlsx`
                            )
                          }
                          className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-slate-900 text-white font-black hover:bg-slate-800 shadow-lg transition-all"
                        >
                          <Download className="w-4 h-4" />
                          Download Global LIME (Excel)
                        </button>
                      )}
                    </div>
                  ) : (
                    <div className="bg-slate-50 rounded-2xl border-2 border-dashed border-slate-200 p-8 text-center">
                      <BarChart3 className="w-10 h-10 text-slate-300 mx-auto mb-3" />
                      <div className="text-sm text-slate-500 font-bold">
                        Select a model and run Global LIME to see aggregated feature importance.
                      </div>
                    </div>
                  )}
                </div>

                {/* ============================================ */}
                {/* LOCAL SECTION                               */}
                {/* ============================================ */}
                <div className="p-6">
                  <div className="flex items-center gap-2 mb-4">
            
                    <h4 className="text-lg font-black text-slate-800 uppercase tracking-tight">
                      Local LIME
                    </h4>
                    <span className="text-[10px] font-black px-2.5 py-1 rounded-full bg-emerald-100 text-emerald-700">
                      Single sample
                    </span>
                  </div>

                  <p className="text-sm text-slate-500 mb-5">
                    Pick a sample from the evaluation set to see exactly which features pushed the prediction toward the chosen class for that case.
                  </p>

                  {/* SAMPLE PICKER TRIGGER */}
                  <div className="bg-slate-50 border border-slate-200 rounded-2xl p-4 mb-5">
                    <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
                      <div className="flex-1">
                        <div className="text-[12px] font-black uppercase text-slate-500 mb-1">
                          Selected Sample
                        </div>

                        {limeSelectedSampleData ? (
                          <div className="flex flex-wrap items-center gap-3">
                            <span className="font-black text-slate-800">
                              Sample #{limeSelectedSampleData.sample_index}
                            </span>

                            <span className={`text-[12px] font-black px-2.5 py-1 rounded-full ${
                              limeSelectedSampleData.is_correct
                                ? "bg-emerald-100 text-emerald-700"
                                : "bg-rose-100 text-rose-700"
                            }`}>
                              {limeSelectedSampleData.is_correct ? "✓ CORRECT" : "✗ MISCLASSIFIED"}
                            </span>

                            {limeSelectedSampleData.predicted_class !== null && (
                              <span className="text-xs font-bold text-slate-600">
                                Predicted: <span className="text-slate-800">{limeSelectedSampleData.predicted_class}</span>
                              </span>
                            )}

                            {limeSelectedSampleData.actual_class !== null && (
                              <span className="text-xs font-bold text-slate-600">
                                Actual: <span className="text-slate-800">{limeSelectedSampleData.actual_class}</span>
                              </span>
                            )}

                            {limeSelectedSampleData.predicted_proba !== null && (
                              <span className="text-xs font-bold text-slate-600">
                                Confidence: <span className="text-slate-800">{formatPercent(limeSelectedSampleData.predicted_proba)}</span>
                              </span>
                            )}
                          </div>
                        ) : (
                          <div className="text-sm text-slate-500 italic">No sample selected yet.</div>
                        )}
                      </div>

                      <button
                        onClick={handleOpenSamplePicker}
                        disabled={!limeModel}
                        className={`inline-flex items-center gap-2 px-5 py-2.5 rounded-2xl font-black text-white shadow transition-all whitespace-nowrap ${
                          !limeModel
                            ? "bg-slate-400 cursor-not-allowed"
                            : "bg-slate-800 hover:bg-slate-900"
                        }`}
                      >
                        <Eye className="w-4 h-4" />
                        {limeSelectedSampleData ? "CHANGE SAMPLE" : "BROWSE SAMPLES"}
                      </button>
                    </div>
                  </div>

                  {/* TOP N + RUN BUTTON */}
                  <div className="grid grid-cols-1 md:grid-cols-[140px_1fr_auto] gap-4 mb-6">
                    <div>
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">
                        Top features
                      </label>
                      <input
                        type="number"
                        min="5"
                        max="50"
                        value={limeLocalTopN}
                        onChange={(e) => setLimeLocalTopN(e.target.value)}
                        className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-emerald-500 outline-none"
                      />
                    </div>

                    <div className="hidden md:block" />

                    <div className="flex items-end">
                      <button
                        onClick={handleRunLimeLocal}
                        disabled={!limeModel || limeSelectedSampleIndex === null || isRunningLimeLocal}
                        className={`px-6 py-3 rounded-2xl font-black text-white shadow-lg transition-all whitespace-nowrap ${
                          !limeModel || limeSelectedSampleIndex === null || isRunningLimeLocal
                            ? "bg-emerald-400 cursor-not-allowed shadow-none"
                            : "bg-emerald-600 hover:bg-emerald-700 shadow-emerald-200"
                        }`}
                      >
                        {isRunningLimeLocal ? "RUNNING..." : "RUN LOCAL LIME"}
                      </button>
                    </div>
                  </div>

                  {/* LOCAL RESULTS */}
                  {limeLocalResult?.result ? (
                    <div className="space-y-6">
                      {/* SUMMARY CARDS */}
                      <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
                        <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                          <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Sample</div>
                          <div className="font-black text-slate-800">#{limeLocalResult.result.sample_index}</div>
                        </div>

                        <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                          <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Predicted</div>
                          <div className="font-black text-slate-800">{limeLocalResult.result.predicted_class_name}</div>
                        </div>

                        <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                          <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Explaining</div>
                          <div className="font-black text-emerald-700">{limeLocalResult.result.explained_class_name}</div>
                        </div>

                        <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                          <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Local Fidelity (R²)</div>
                          <div className="font-black text-slate-800">
                            {limeLocalResult.result.local_r2 !== null ? formatNum(limeLocalResult.result.local_r2, 3) : "N/A"}
                          </div>
                        </div>
                      </div>

                      {/* HOW TO READ */}
                      <div className="bg-blue-50 border border-blue-200 rounded-2xl p-4 text-sm text-slate-700">
                        <div className="font-black text-slate-800 mb-1">How to read this</div>
                        <ul className="space-y-1 text-xs">
                          <li>• <span className="text-emerald-700 font-bold">Blue/green features</span> push the prediction <b>toward</b> "{limeLocalResult.result.explained_class_name}".</li>
                          <li>• <span className="text-rose-700 font-bold">Red features</span> push it <b>away</b> from "{limeLocalResult.result.explained_class_name}".</li>
                          <li>• Local R² shows how reliable LIME's local approximation is (higher = more trustworthy).</li>
                        </ul>
                      </div>

                      {/* BAR CHART FROM BACKEND */}
                      <XaiImageCard
                        title="Local Explanation Plot"
                        description={`Per-feature contribution for sample #${limeLocalResult.result.sample_index}.`}
                        imageUrl={limeLocalResult.result.plots?.bar_plot}
                        downloadUrl={limeLocalResult.result.downloads?.bar_plot}
                        accent="emerald"
                      />
                      {/* EXCEL DOWNLOAD */}
                      {limeLocalResult.result.downloads?.excel && (
                        <button
                          type="button"
                          onClick={() =>
                            triggerFileDownload(
                              limeLocalResult.result.downloads.excel,
                              `lime_local_${limeModel || "model"}_sample_${limeSelectedSampleIndex ?? ""}_results.xlsx`
                            )
                          }
                          className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-slate-900 text-white font-black hover:bg-slate-800 shadow-lg transition-all"
                        >
                          <Download className="w-4 h-4" />
                          Download Local LIME (Excel)
                        </button>
                      )}
                      {/* CONTRIBUTIONS LIST */}
                      <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                        <h5 className="text-sm font-black uppercase text-slate-700 mb-4 tracking-wide">
                          Feature Contributions
                        </h5>

                        <div className="space-y-3">
                          {(limeLocalResult.result.contributions || []).map((item, idx) => {
                            const maxAbs = Math.max(
                              ...(limeLocalResult.result.contributions || []).map(x => Math.abs(x.weight)),
                              0.0001
                            );
                            const width = (Math.abs(item.weight) / maxAbs) * 100;
                            const positive = item.weight >= 0;

                            return (
                              <div key={idx}>
                                <div className="flex justify-between items-start gap-4 text-sm mb-1">
                                  <div className="flex-1 min-w-0">
                                    <div className="font-bold text-slate-800 truncate">
                                      {item.display_feature || item.feature}
                                      {item.value !== null && item.value !== undefined && (
                                        <span className="text-slate-500 font-normal"> = {String(item.value)}</span>
                                      )}
                                    </div>
                                    <div className="text-[11px] text-slate-500 mt-0.5 truncate">
                                      Rule: {item.rule}
                                    </div>
                                    <div className={`text-xs font-bold mt-1 ${positive ? "text-emerald-600" : "text-rose-600"}`}>
                                      {positive
                                        ? `Pushes toward "${limeLocalResult.result.explained_class_name}"`
                                        : `Pushes away from "${limeLocalResult.result.explained_class_name}"`}
                                    </div>
                                  </div>

                                  <span className={`whitespace-nowrap font-black ${positive ? "text-emerald-700" : "text-rose-700"}`}>
                                    {positive ? "+" : ""}{formatNum(item.weight, 4)}
                                  </span>
                                </div>

                                <div className="w-full h-2 bg-white rounded-full overflow-hidden border border-slate-200">
                                  <div
                                    className={`h-full ${positive ? "bg-emerald-500" : "bg-rose-500"}`}
                                    style={{ width: `${width}%` }}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="bg-slate-50 rounded-2xl border-2 border-dashed border-slate-200 p-8 text-center">
                      <BarChart3 className="w-10 h-10 text-slate-300 mx-auto mb-3" />
                      <div className="text-sm text-slate-500 font-bold">
                        {limeSelectedSampleIndex === null
                          ? "Browse samples and pick one to explain locally."
                          : "Run Local LIME to see feature contributions for the selected sample."}
                      </div>
                    </div>
                  )}
                </div>
              </div>
              {/* ============================================ */}
              {/* LIME SAMPLE PICKER MODAL                    */}
              {/* ============================================ */}
              {samplePickerOpen && (
                <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
                  <div className="bg-white rounded-2xl w-full max-w-7xl max-h-[92vh] overflow-hidden flex flex-col shadow-2xl animate-in zoom-in duration-300">
                    {/* HEADER */}
                    <div className="p-6 border-b bg-slate-50 flex justify-between items-center gap-4 flex-wrap">
                      <div>
                        <h3 className="text-xl font-black flex items-center gap-2 text-slate-800">
                          <Table className="text-emerald-600" /> Pick a Sample for LIME
                        </h3>
                        <p className="text-xs text-slate-500 mt-1">
                          Showing samples the model predicted correctly first. Misclassified samples are highlighted in red.
                        </p>
                      </div>

                      <button
                        onClick={handleCloseSamplePicker}
                        className="p-2 hover:bg-red-50 text-red-500 rounded-full transition-colors"
                      >
                        <X />
                      </button>
                    </div>

                    {/* CONTROLS */}
                    {!isLoadingSamplePicker && samplePickerData && (
                      <div className="p-4 border-b bg-white flex flex-wrap items-center gap-4">
                        <div className="flex-1 min-w-[200px]">
                          <input
                            type="text"
                            value={samplePickerSearch}
                            onChange={(e) => setSamplePickerSearch(e.target.value)}
                            placeholder="Search by index, value, or class..."
                            className="w-full bg-slate-50 border border-slate-200 rounded-xl px-4 py-2.5 text-sm focus:ring-2 ring-emerald-500 outline-none"
                          />
                        </div>

                        <label className="flex items-center gap-2 text-sm font-bold text-slate-700">
                          <input
                            type="checkbox"
                            checked={samplePickerShowAll}
                            onChange={(e) => setSamplePickerShowAll(e.target.checked)}
                          />
                          Show all samples (correct + misclassified)
                        </label>

                        <div className="flex items-center gap-2 text-xs">
                          <span className="px-2.5 py-1 rounded-full bg-emerald-100 text-emerald-700 font-black">
                            ✓ {samplePickerProcessedRows.correct.length} correct
                          </span>
                          <span className="px-2.5 py-1 rounded-full bg-rose-100 text-rose-700 font-black">
                            ✗ {samplePickerProcessedRows.wrong.length} wrong
                          </span>
                        </div>
                      </div>
                    )}

                    {/* TABLE */}
                    <div className="overflow-auto flex-1 p-4 bg-white">
                      {isLoadingSamplePicker ? (
                        <div className="flex items-center justify-center h-64">
                          <RefreshCw className="w-8 h-8 text-emerald-500 animate-spin" />
                          <span className="ml-3 font-bold text-slate-600">Loading samples...</span>
                        </div>
                      ) : samplePickerVisibleRows.length === 0 ? (
                        <div className="text-center py-20 text-slate-400 font-bold">
                          No samples match your search.
                        </div>
                      ) : (
                        <table className="w-full text-[11px] border-collapse">
                          <thead className="sticky top-0 z-10">
                            <tr className="bg-slate-200">
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap">#</th>
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap">Status</th>
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap">Predicted</th>
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap">Actual</th>
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap">Confidence</th>
                              {(samplePickerData?.columns || []).map((col) => (
                                <th
                                  key={col.name}
                                  className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap"
                                >
                                  {col.display_name || col.name}
                                </th>
                              ))}
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap sticky right-0 bg-slate-200">Action</th>
                            </tr>
                          </thead>
                          <tbody>
                            {samplePickerVisibleRows.map((row) => {
                              const isWrong = row.is_correct === false;
                              const isSelected = limeSelectedSampleIndex === row.sample_index;

                              return (
                                <tr
                                  key={row.sample_index}
                                  className={`transition-colors cursor-pointer ${
                                    isSelected
                                      ? "bg-emerald-100 hover:bg-emerald-200"
                                      : isWrong
                                      ? "bg-rose-50 hover:bg-rose-100"
                                      : "bg-emerald-50/40 hover:bg-emerald-100/60"
                                  }`}
                                  onClick={() => handlePickSample(row)}
                                >
                                  <td className="p-2 border border-slate-200 font-black text-slate-700 text-center whitespace-nowrap">
                                    {row.sample_index}
                                  </td>
                                  <td className="p-2 border border-slate-200 text-center whitespace-nowrap">
                                    {row.is_correct === true && (
                                      <span className="text-[12px] font-black px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-700">✓ Correct</span>
                                    )}
                                    {row.is_correct === false && (
                                      <span className="text-[12px] font-black px-2 py-0.5 rounded-full bg-rose-100 text-rose-700">✗ Wrong</span>
                                    )}
                                    {row.is_correct === null && (
                                      <span className="text-[12px] font-black px-2 py-0.5 rounded-full bg-slate-100 text-slate-700">—</span>
                                    )}
                                  </td>
                                  <td className="p-2 border border-slate-200 font-bold text-slate-700 text-center whitespace-nowrap">
                                    {row.predicted_class ?? "—"}
                                  </td>
                                  <td className="p-2 border border-slate-200 font-bold text-slate-700 text-center whitespace-nowrap">
                                    {row.actual_class ?? "—"}
                                  </td>
                                  <td className="p-2 border border-slate-200 text-slate-700 text-center whitespace-nowrap">
                                    {row.predicted_proba !== null
                                      ? formatPercent(row.predicted_proba)
                                      : "—"}
                                  </td>
                                  {(samplePickerData?.columns || []).map((col) => (
                                    <td
                                      key={col.name}
                                      className="p-2 border border-slate-200 text-slate-600 whitespace-nowrap text-center"
                                    >
                                      {row.values?.[col.name] !== null && row.values?.[col.name] !== undefined
                                        ? String(row.values[col.name])
                                        : "—"}
                                    </td>
                                  ))}
                                  <td className="p-2 border border-slate-200 sticky right-0 bg-inherit">
                                    <button
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        handlePickSample(row);
                                      }}
                                      className={`px-3 py-1.5 rounded-lg font-black text-[12px] transition-all whitespace-nowrap ${
                                        isSelected
                                          ? "bg-emerald-700 text-white"
                                          : "bg-emerald-600 text-white hover:bg-emerald-700"
                                      }`}
                                    >
                                      {isSelected ? "✓ SELECTED" : "SELECT"}
                                    </button>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      )}
                    </div>

                    {/* FOOTER */}
                    <div className="p-4 border-t bg-slate-50 flex items-center justify-between gap-4 flex-wrap">
                      <div className="text-xs text-slate-600 font-bold">
                        Showing {samplePickerVisibleRows.length} of {samplePickerData?.total_samples ?? 0} samples
                      </div>

                      <button
                        onClick={handleCloseSamplePicker}
                        className="px-5 py-2 rounded-xl bg-slate-800 text-white font-black hover:bg-slate-900 transition-all"
                      >
                        CLOSE
                      </button>
                    </div>
                  </div>
                </div>
              )}
              {/* ============================================ */}
              {/* DiCE — COUNTERFACTUAL EXPLANATIONS         */}
              {/* ============================================ */}
                <div data-tour="dice-section" className="bg-white rounded-3xl shadow-sm border border-slate-200 overflow-hidden">
                {/* HEADER */}
                <div className="bg-gradient-to-br from-violet-50 to-violet-100/40 border-b border-violet-100 p-6">
                  <div className="flex items-start justify-between gap-3 flex-wrap">
                    <div className="flex items-center gap-3">
                      <div className="bg-violet-600 w-11 h-11 rounded-2xl flex items-center justify-center shadow-md shadow-violet-200">
                        <Sparkles className="text-white w-5 h-5" />
                      </div>
                      <div>
                        <h3 className="text-xl font-black text-slate-800">
                          DiCE — Counterfactual Explanations
                        </h3>
                        <p className="text-xs text-slate-500 mt-0.5">
                          Find the smallest changes that would flip a failing prediction into success.
                        </p>
                      </div>
                    </div>

                    <span className="text-[10px] font-black px-3 py-1.5 rounded-full bg-white text-violet-700 border border-violet-200">
                      Genetic Counterfactual Search
                    </span>
                  </div>

                  {/* MODEL SELECTOR + TARGET CLASS */}
                  <div className="mt-5 grid grid-cols-1 md:grid-cols-[1fr_220px] gap-4">
                    <div>
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">
                        Model
                      </label>
                      <select data-tour="dice-model-selector"
                        value={diceModel}
                        onChange={(e) => {
                          const newModel = e.target.value;
                          setDiceModel(newModel);
                          setDiceActionableFeatures([]);
                          setDiceFeatureBounds([]);
                          setDiceManualBounds({});
                          setDiceSelectedSampleIndex(null);
                          setDiceSelectedSampleData(null);
                          setDiceResult(null);
                          if (newModel) handleLoadDiceFeatureSuggestions(newModel);
                        }}
                        className="w-full bg-white border border-violet-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-violet-500 outline-none"
                      >
                        <option value="">Select model</option>
                        {(xaiSetup?.available_models || []).map((m) => (
                          <option key={m} value={m}>{m}</option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">
                        Target Class
                      </label>
                      <select data-tour="dice-target-class"
                        value={diceTargetClassIndex}
                        onChange={(e) => setDiceTargetClassIndex(parseInt(e.target.value))}
                      disabled={diceClassNames.length === 0}
                      className="w-full bg-white border border-violet-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-violet-500 outline-none disabled:bg-slate-100 disabled:cursor-not-allowed"
                    >
                      {diceClassNames.map((name, idx) => (
                        <option key={idx} value={idx}>
                            {idx}
                        </option>
                      ))}
                    </select>
                      <ClassMappingNote
                        classNames={diceClassNames}
                        mappingInfo={xaiTargetMapping}
                        accent="violet"
                      />
                    </div>
                  </div>

              </div>

                {/* ============================================ */}
                {/* STEP 1: ACTIONABLE FEATURES                 */}
                {/* ============================================ */}
                <div data-tour="dice-actionable-features" className="p-6 border-b border-slate-100">
                  <div className="flex items-center gap-2 mb-3">
                    <div className="bg-violet-100 text-violet-700 w-7 h-7 rounded-full flex items-center justify-center font-black text-sm">1</div>
                    <h4 className="text-lg font-black text-slate-800 uppercase tracking-tight">
                        Pick Actionable Features <HelpTooltip text="Only the features checked here will be modified in counterfactuals. Select features that can realistically change — skip fixed attributes like age or demographic information." />
                    </h4>
                    <span className="text-[12px] font-black px-2.5 py-1 rounded-full bg-violet-100 text-violet-700">
                      {diceActionableFeatures.length} selected
                    </span>
                  </div>

                  <p className="text-sm text-slate-500 mb-4">
                    Choose only the features that can <span className="font-bold">realistically be changed</span> for this prediction.
                    DiCE will never modify any feature outside this list.
                  </p>

                  {isLoadingDiceFeatures ? (
                    <div className="flex items-center justify-center py-12">
                      <RefreshCw className="w-6 h-6 text-violet-500 animate-spin" />
                      <span className="ml-3 font-bold text-slate-600">Loading feature ranking...</span>
                    </div>
                  ) : diceFeatureSuggestions.length === 0 ? (
                    <div className="bg-slate-50 rounded-2xl border-2 border-dashed border-slate-200 p-8 text-center">
                      <div className="text-sm text-slate-500 font-bold">
                        {diceModel ? "No features loaded yet." : "Select a model first to see ranked features."}
                      </div>
                    </div>
                  ) : (
                    <>
                      {/* Quick actions */}
                      <div className="flex flex-wrap gap-2 mb-4">
                        <button
                          onClick={selectAllDiceFeatures}
                          className="text-xs font-bold px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 transition-all"
                        >
                          Select All
                        </button>
                        <button
                          onClick={() => selectTopXDiceFeatures(5)}
                          className="text-xs font-bold px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 transition-all"
                        >
                          Top 5
                        </button>
                        <button
                          onClick={() => selectTopXDiceFeatures(10)}
                          className="text-xs font-bold px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 transition-all"
                        >
                          Top 10
                        </button>
                        <button
                          onClick={clearAllDiceFeatures}
                          className="text-xs font-bold px-3 py-1.5 rounded-lg bg-rose-100 hover:bg-rose-200 text-rose-700 transition-all"
                        >
                          Clear All
                        </button>
                      </div>

                      {/* Feature list */}
                      <div className="bg-slate-50 rounded-2xl border border-slate-200 p-3 max-h-80 overflow-y-auto">
                        <div className="space-y-1">
                          {diceFeatureSuggestions.map((feat) => {
                            const checked = diceActionableFeatures.includes(feat.name);
                            return (
                              <label
                                key={feat.name}
                                className={`flex items-center justify-between gap-3 p-3 rounded-xl border cursor-pointer transition-all ${
                                  checked
                                    ? "bg-violet-50 border-violet-300"
                                    : "bg-white border-slate-200 hover:bg-slate-50"
                                }`}
                              >
                                <div className="flex items-center gap-3 flex-1 min-w-0">
                                  <input
                                    type="checkbox"
                                    checked={checked}
                                    onChange={() => toggleDiceActionableFeature(feat.name)}
                                    className="w-4 h-4"
                                  />
                                  {feat.importance_rank && (
                                    <span className="text-[12px] font-black px-2 py-0.5 rounded-full bg-violet-100 text-violet-700 whitespace-nowrap">
                                      #{feat.importance_rank}
                                    </span>
                                  )}
                                  <span className="font-bold text-slate-800 truncate">
                                    {feat.display_name || feat.name}
                                  </span>
                                </div>
                                <span className={`text-[12px] font-black px-2 py-0.5 rounded-full whitespace-nowrap ${
                                  feat.type === "numeric"
                                    ? "bg-blue-100 text-blue-700"
                                    : "bg-amber-100 text-amber-700"
                                }`}>
                                  {feat.type}
                                </span>
                              </label>
                            );
                          })}
                        </div>
                      </div>
                    </>
                  )}
                </div>

                {/* ============================================ */}
                {/* STEP 2: BOUNDS CONFIGURATION                */}
                {/* ============================================ */}
                <div className="p-6 border-b border-slate-100">
                  <div className="flex items-center gap-2 mb-3">
                    <div className="bg-violet-100 text-violet-700 w-7 h-7 rounded-full flex items-center justify-center font-black text-sm">2</div>
                    <h4 className="text-lg font-black text-slate-800 uppercase tracking-tight">
                      Configure Bounds
                    </h4>
                  </div>

                  <p className="text-sm text-slate-500 mb-4">
                    {diceBoundsMode === "auto"
                      ? "Auto Bounds: the system automatically chooses safe ranges based on the training data."
                      : "Manual Bounds: you can set any range you need. The safe training range is shown as reference only."}
                  </p>

                  <div data-tour="dice-bounds-mode" className="flex flex-wrap items-center gap-4 mb-4">
                    <div className="bg-slate-50 border border-slate-200 rounded-2xl p-3 flex gap-4">
                      <label className="flex items-center gap-2 text-sm font-medium text-slate-700">
                        <input
                          type="radio"
                          name="diceBoundsMode"
                          value="auto"
                          checked={diceBoundsMode === "auto"}
                          onChange={(e) => setDiceBoundsMode(e.target.value)}
                        />
                        Auto Bounds
                      </label>

                      <label className="flex items-center gap-2 text-sm font-medium text-slate-700">
                        <input
                          type="radio"
                          name="diceBoundsMode"
                          value="manual"
                          checked={diceBoundsMode === "manual"}
                          onChange={(e) => setDiceBoundsMode(e.target.value)}
                        />
                        Manual Bounds
                      </label>
                    </div>

                    <button
                      onClick={handleLoadDiceBounds}
                      disabled={!diceModel || diceActionableFeatures.length === 0 || isLoadingDiceBounds}
                      className={`px-5 py-2.5 rounded-2xl font-black text-white shadow transition-all ${
                        !diceModel || diceActionableFeatures.length === 0 || isLoadingDiceBounds
                          ? "bg-slate-400 cursor-not-allowed"
                          : "bg-slate-800 hover:bg-slate-900"
                      }`}
                    >
                      {isLoadingDiceBounds ? "LOADING..." : "VIEW & EDIT BOUNDS"}
                    </button>

                    {diceFeatureBounds.length > 0 && (
                      <span className="text-xs font-bold text-emerald-700">
                        ✓ Bounds loaded for {diceFeatureBounds.length} feature{diceFeatureBounds.length !== 1 ? "s" : ""}
                      </span>
                    )}
                  </div>
                </div>

                {/* ============================================ */}
                {/* STEP 3: PICK FAILING SAMPLE                 */}
                {/* ============================================ */}
                <div className="p-6 border-b border-slate-100">
                  <div className="flex items-center gap-2 mb-3">
                    <div className="bg-violet-100 text-violet-700 w-7 h-7 rounded-full flex items-center justify-center font-black text-sm">3</div>
                    <h4 className="text-lg font-black text-slate-800 uppercase tracking-tight">
                      Pick a Sample to Convert
                    </h4>
                  </div>

                  <p className="text-sm text-slate-500 mb-4">
                    Showing samples NOT predicted as <span className="font-bold">"{diceClassNames.length ? getClassOptionLabel(diceTargetClassIndex, diceClassNames, xaiTargetMapping) : "Target Class"}"</span>.
                    Select one below to see what changes would convert it to your target class.
                  </p>

                  <div className="bg-slate-50 border border-slate-200 rounded-2xl p-4">
                    <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
                      <div className="flex-1">
                        <div className="text-[12px] font-black uppercase text-slate-500 mb-1">
                          Selected Sample
                        </div>

                        {diceSelectedSampleData ? (
                          <div className="flex flex-wrap items-center gap-3">
                            <span className="font-black text-slate-800">
                              Sample #{diceSelectedSampleData.sample_index}
                            </span>

                            <span className="text-[12px] font-black px-2.5 py-1 rounded-full bg-rose-100 text-rose-700">
                              Predicted: {diceSelectedSampleData.predicted_class}
                            </span>

                            {diceSelectedSampleData.actual_class !== null && (
                              <span className={`text-[12px] font-black px-2.5 py-1 rounded-full ${
                                diceSelectedSampleData.is_correct
                                  ? "bg-emerald-100 text-emerald-700"
                                  : "bg-amber-100 text-amber-700"
                              }`}>
                                Actual: {diceSelectedSampleData.actual_class}
                                {diceSelectedSampleData.is_correct ? " ✓" : " ✗"}
                              </span>
                            )}

                            {diceSelectedSampleData.predicted_proba !== null && (
                              <span className="text-xs font-bold text-slate-600">
                                Confidence: <span className="text-slate-800">{formatPercent(diceSelectedSampleData.predicted_proba)}</span>
                              </span>
                            )}
                          </div>
                        ) : (
                          <div className="text-sm text-slate-500 italic">No sample selected yet.</div>
                        )}
                      </div>

                      <button
                        onClick={handleOpenDicePicker}
                        disabled={!diceModel}
                        className={`inline-flex items-center gap-2 px-5 py-2.5 rounded-2xl font-black text-white shadow transition-all whitespace-nowrap ${
                          !diceModel
                            ? "bg-slate-400 cursor-not-allowed"
                            : "bg-slate-800 hover:bg-slate-900"
                        }`}
                      >
                        <Eye className="w-4 h-4" />
                        {diceSelectedSampleData ? "CHANGE SAMPLE" : "BROWSE SAMPLES"}
                      </button>
                    </div>
                  </div>

                  {diceSelectedSampleData && (
                    <div className="mt-3 p-3 rounded-2xl bg-violet-50 border border-violet-200 text-xs text-violet-800">
                      Sample <span className="font-black">#{diceSelectedSampleData.sample_index}</span> is currently predicted as{" "}
                      <span className="font-black">{diceSelectedSampleData.predicted_class}</span>.{" "}
                      System will try to convert it to{" "}
                      <span className="font-black">{diceClassNames.length ? getClassOptionLabel(diceTargetClassIndex, diceClassNames, xaiTargetMapping) : "Target Class"}</span>.
                    </div>
                  )}
                </div>

                {/* ============================================ */}
                {/* STEP 4: RUN CONFIG + RUN BUTTON             */}
                {/* ============================================ */}
                <div className="p-6 border-b border-slate-100">
                  <div className="flex items-center gap-2 mb-3">
                    <div className="bg-violet-100 text-violet-700 w-7 h-7 rounded-full flex items-center justify-center font-black text-sm">4</div>
                    <h4 className="text-lg font-black text-slate-800 uppercase tracking-tight">
                      Run Counterfactual Search
                    </h4>
                  </div>

                  {/* RANKING STRATEGY */}
                  <div className="mb-5">
                    <label className="block text-xs font-black uppercase text-slate-500 mb-2">
                      Ranking Strategy
                    </label>
                    <p className="text-sm text-slate-500 mb-3">
                      How should the best counterfactual be chosen?
                    </p>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      <label
                        className={`flex items-start gap-3 p-4 rounded-2xl border-2 cursor-pointer transition-all ${
                          diceRankingStrategy === "minimum_changes"
                            ? "bg-violet-50 border-violet-500"
                            : "bg-white border-slate-200 hover:bg-slate-50"
                        }`}
                      >
                        <input
                          type="radio"
                          name="diceRankingStrategy"
                          value="minimum_changes"
                          checked={diceRankingStrategy === "minimum_changes"}
                          onChange={(e) => setDiceRankingStrategy(e.target.value)}
                          className="mt-1"
                        />
                        <div className="flex-1">
                          <div className="font-black text-slate-800 text-sm mb-1">
                            🎯 Fewest Changes
                          </div>
                          <div className="text-xs text-slate-600">
                            Prefer counterfactuals that change the fewest features.
                            Best when minimal intervention is the priority.
                          </div>
                        </div>
                      </label>

                      <label
                        className={`flex items-start gap-3 p-4 rounded-2xl border-2 cursor-pointer transition-all ${
                          diceRankingStrategy === "maximum_confidence"
                            ? "bg-emerald-50 border-emerald-500"
                            : "bg-white border-slate-200 hover:bg-slate-50"
                        }`}
                      >
                        <input
                          type="radio"
                          name="diceRankingStrategy"
                          value="maximum_confidence"
                          checked={diceRankingStrategy === "maximum_confidence"}
                          onChange={(e) => setDiceRankingStrategy(e.target.value)}
                          className="mt-1"
                        />
                        <div className="flex-1">
                          <div className="font-black text-slate-800 text-sm mb-1">
                            🚀 Highest Target Probability
                          </div>
                          <div className="text-xs text-slate-600">
                            Prefer the highest probability of reaching the target class, even if more features need to change.
                            Best when certainty matters more than minimizing effort.
                          </div>
                        </div>
                      </label>
                    </div>
                  </div>

                  {/* COUNTS + RUN */}
                  <div className="grid grid-cols-1 md:grid-cols-[160px_1fr_auto] gap-4 items-end">
                    <div>
                      <label className="block text-xs font-black uppercase text-slate-500 mb-2">
                        # Counterfactuals
                      </label>
                      <input
                        type="number"
                        min="1"
                        max="20"
                        value={diceNumCounterfactuals}
                        onChange={(e) => setDiceNumCounterfactuals(e.target.value)}
                        className="w-full bg-slate-50 border border-slate-200 rounded-2xl px-4 py-3 text-sm font-bold focus:ring-2 ring-violet-500 outline-none"
                      />
                    </div>

                    <div className="hidden md:block" />

                    <button
                        data-tour="dice-run-button"
                      onClick={handleRunDice}
                      disabled={
                        !diceModel ||
                        diceActionableFeatures.length === 0 ||
                        diceSelectedSampleIndex === null ||
                        isRunningDice
                      }
                      className={`px-7 py-3 rounded-2xl font-black text-white shadow-lg transition-all whitespace-nowrap ${
                        !diceModel ||
                        diceActionableFeatures.length === 0 ||
                        diceSelectedSampleIndex === null ||
                        isRunningDice
                          ? "bg-violet-400 cursor-not-allowed shadow-none"
                          : "bg-violet-600 hover:bg-violet-700 shadow-violet-200"
                      }`}
                    >
                      {isRunningDice ? "SEARCHING..." : "RUN DiCE"}
                    </button>
                  </div>

                  <div className="mt-3 text-xs text-slate-500">
                    Uses a genetic algorithm to explore the feature space and find realistic paths to your target class.
                  </div>
                </div>

                {/* ============================================ */}
                {/* RESULTS SECTION                              */}
                {/* ============================================ */}
                <div className="p-6">
                  {diceResult?.message && !diceResult?.result && (
                    <div data-tour="dice-results" className="bg-amber-50 border border-amber-200 rounded-2xl p-5 text-sm text-amber-700">
                      <div className="font-black mb-1">No Counterfactuals Found</div>
                      <p>{diceResult.message}</p>
                    </div>
                  )}

                  {diceResult?.result?.counterfactuals?.length > 0 ? (
                    <div className="space-y-6">
                      {/* Summary cards */}
                      <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
                        <div className="bg-rose-50 rounded-2xl border border-rose-200 p-4">
                          <div className="text-[12px] font-black uppercase text-rose-600 mb-1">Original Prediction</div>
                          <div className="font-black text-rose-700">{diceResult.result.original_prediction}</div>
                        </div>

                        <div className="bg-emerald-50 rounded-2xl border border-emerald-200 p-4">
                          <div className="text-[12px] font-black uppercase text-emerald-600 mb-1">Target Class</div>
                          <div className="font-black text-emerald-700">{diceResult.result.target_class}</div>
                        </div>

                        <div className="bg-violet-50 rounded-2xl border border-violet-200 p-4">
                          <div className="text-[12px] font-black uppercase text-violet-600 mb-1">Solutions Found</div>
                          <div className="font-black text-violet-700">{diceResult.result.counterfactuals.length}</div>
                        </div>

                        <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                          <div className="text-[12px] font-black uppercase text-slate-500 mb-1">Algorithm</div>
                          <div className="font-black text-slate-700 text-xs">Genetic Counterfactual Search</div>
                        </div>
                      </div>

                      {/* Visualizations */}
                      <div className="grid grid-cols-1 gap-4">
                        <XaiImageCard
                          title="Best Recipe — Current vs Recommended Values"
                          description="Side-by-side comparison for the simplest counterfactual."
                          imageUrl={diceResult.result.plots?.recipe}
                          downloadUrl={diceResult.result.downloads?.recipe}
                          accent="emerald"
                        />

                        <XaiImageCard
                          title="Counterfactual Recipes Heatmap"
                          description="Direction of change across all options. Green = increase, Red = decrease (not good/bad judgment)."
                          imageUrl={diceResult.result.plots?.heatmap}
                          downloadUrl={diceResult.result.downloads?.heatmap}
                          accent="violet"
                        />
                      </div>

                      {/* Excel download */}
                      {diceResult.result.downloads?.excel && (
                        <button
                          type="button"
                          onClick={() =>
                            triggerFileDownload(
                              diceResult.result.downloads.excel,
                              `dice_${diceModel || "model"}_sample_${diceSelectedSampleIndex ?? ""}_results.xlsx`
                            )
                          }
                          className="inline-flex items-center gap-2 px-5 py-3 rounded-2xl bg-slate-900 text-white font-black hover:bg-slate-800 shadow-lg transition-all"
                        >
                          <Download className="w-4 h-4" />
                          Download DiCE Report (Excel)
                        </button>
                      )}

                      {/* Counterfactual options tabs */}
                      <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                        <h5 className="text-sm font-black uppercase text-slate-700 mb-4 tracking-wide">
                          All Counterfactual Options
                        </h5>

                        {/* Option tabs */}
                        <div className="flex flex-wrap gap-2 mb-4">
                          {diceResult.result.counterfactuals.map((cf, idx) => (
                            <button
                              key={idx}
                              onClick={() => setDiceSelectedOptionIdx(idx)}
                              className={`px-4 py-2 rounded-xl font-black text-sm transition-all ${
                                diceSelectedOptionIdx === idx
                                  ? "bg-violet-600 text-white shadow-lg shadow-violet-200"
                                  : "bg-white border border-slate-200 text-slate-700 hover:bg-slate-100"
                              }`}
                            >
                              {cf.option_id}
                              {idx === 0 && (
                                <span className="ml-2 text-[12px] px-1.5 py-0.5 rounded-full bg-emerald-400 text-white">
                                  BEST
                                </span>
                              )}
                            </button>
                          ))}
                        </div>

                        {/* Selected option details */}
                        {(() => {
                          const cf = diceResult.result.counterfactuals[diceSelectedOptionIdx];
                          if (!cf) return null;

                          return (
                            <div className="bg-white rounded-2xl border border-slate-200 p-5">
                              {/* Metrics */}
                              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-5">
                                <div className="bg-slate-50 rounded-xl p-3 border border-slate-200">
                                  <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Changes</div>
                                  <div className="text-lg font-black text-slate-800">{cf.num_changes}</div>
                                </div>

                                <div className="bg-slate-50 rounded-xl p-3 border border-slate-200">
                                  <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Confidence</div>
                                  <div className="text-lg font-black text-emerald-700">
                                    {formatPercent(cf.confidence)}
                                  </div>
                                </div>

                                <div className="bg-slate-50 rounded-xl p-3 border border-slate-200">
                                  <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Plausibility</div>
                                  <div className="text-lg font-black text-violet-700">
                                    {formatPercent(cf.plausibility)}
                                  </div>
                                </div>

                                <div className="bg-slate-50 rounded-xl p-3 border border-slate-200">
                                  <div className="text-[12px] font-black uppercase text-slate-400 mb-1">Magnitude</div>
                                  <div className="text-lg font-black text-slate-800">
                                    {formatNum(cf.magnitude, 3)}
                                  </div>
                                </div>
                              </div>

                              {/* Changes list */}
                              <h6 className="text-xs font-black uppercase text-slate-700 mb-3 tracking-wide">
                                Required Changes
                              </h6>

                              <div className="space-y-3">
                                {(cf.changes || []).map((ch, idx) => {
                                  const isIncrease = ch.direction === "increase";
                                  const isDecrease = ch.direction === "decrease";
                                  const arrow = isIncrease ? "↑" : isDecrease ? "↓" : "→";
                                  const colorClass = isIncrease
                                    ? "text-emerald-700 bg-emerald-50 border-emerald-200"
                                    : isDecrease
                                    ? "text-rose-700 bg-rose-50 border-rose-200"
                                    : "text-blue-700 bg-blue-50 border-blue-200";

                                  return (
                                    <div
                                      key={idx}
                                      className={`rounded-xl border p-4 ${colorClass}`}
                                    >
                                      <div className="flex items-center justify-between gap-3 mb-2">
                                        <div className="font-black truncate">
                                          {ch.display_name || ch.feature}
                                        </div>
                                        <div className="text-2xl font-black">{arrow}</div>
                                      </div>

                                      <div className="flex items-center gap-3 text-sm">
                                        <div className="flex-1">
                                          <div className="text-[12px] font-black uppercase opacity-60">Current</div>
                                          <div className="font-black">
                                            {ch.from_value !== null && ch.from_value !== undefined
                                              ? String(ch.from_value)
                                              : "—"}
                                          </div>
                                        </div>

                                        <ArrowRight className="w-5 h-5 opacity-40" />

                                        <div className="flex-1">
                                          <div className="text-[12px] font-black uppercase opacity-60">Recommended</div>
                                          <div className="font-black">
                                            {ch.to_value !== null && ch.to_value !== undefined
                                              ? String(ch.to_value)
                                              : "—"}
                                          </div>
                                        </div>

                                        {ch.delta !== null && ch.delta !== undefined && (
                                          <div className="flex-1 text-right">
                                            <div className="text-[12px] font-black uppercase opacity-60">Δ</div>
                                            <div className="font-black">
                                              {ch.delta > 0 ? "+" : ""}
                                              {formatNum(ch.delta, 3)}
                                            </div>
                                          </div>
                                        )}
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            </div>
                          );
                        })()}
                      </div>
                    </div>
                  ) : (
                    !diceResult?.message && (
                      <div className="text-sm text-slate-500 font-bold">
                        Configure all steps above and click{" "}
                        <span className="text-violet-700">RUN DiCE</span>
                        {" "}to see counterfactuals.
                      </div>
                    )
                  )}
                </div>
              </div>

              {/* ============================================ */}
              {/* DiCE BOUNDS EDITOR MODAL                    */}
              {/* ============================================ */}
              {diceBoundsModalOpen && (
                <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
                  <div className="bg-white rounded-2xl w-full max-w-4xl max-h-[92vh] overflow-hidden flex flex-col shadow-2xl animate-in zoom-in duration-300">
                    <div className="p-6 border-b bg-slate-50 flex justify-between items-center">
                      <div>
                        <h3 className="text-xl font-black flex items-center gap-2 text-slate-800">
                          <Sparkles className="text-violet-600" /> Feature Bounds
                        </h3>
                        <p className="text-xs text-slate-500 mt-1">
                          {diceBoundsMode === "auto"
                            ? "Auto bounds learned from successful cases. Switch to Manual mode to customize."
                            : "Edit the bounds for each feature. The safe training range is shown as reference only — your manual values are used as-is."}
                        </p>
                      </div>

                      <button
                        onClick={() => setDiceBoundsModalOpen(false)}
                        className="p-2 hover:bg-red-50 text-red-500 rounded-full transition-colors"
                      >
                        <X />
                      </button>
                    </div>

                    <div className="overflow-auto p-6 space-y-4">
                      {diceFeatureBounds.map((b) => {
                        if (b.error) {
                          return (
                            <div key={b.feature} className="bg-rose-50 border border-rose-200 rounded-2xl p-4">
                              <div className="font-black text-rose-700">{b.display_name || b.feature}</div>
                              <div className="text-xs text-rose-600 mt-1">{b.error}</div>
                            </div>
                          );
                        }

                        if (b.type === "numeric") {
                          const manual = diceManualBounds[b.feature] || {};
                          return (
                            <div key={b.feature} className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                              <div className="flex items-center justify-between mb-3">
                                <div className="font-black text-slate-800">{b.display_name || b.feature}</div>
                                <span className="text-[12px] font-black px-2 py-0.5 rounded-full bg-blue-100 text-blue-700">
                                  NUMERIC
                                </span>
                              </div>

                              {diceBoundsMode === "auto" ? (
                                <div className="text-xs text-slate-600 mb-3 bg-slate-100 rounded-xl px-3 py-2">
                                  Auto range:{" "}<span className="font-bold text-slate-800">{formatNum(b.auto_realistic_lower, 3)} – {formatNum(b.auto_realistic_upper, 3)}</span>
                                  {b.hard_lower != null && (
                                    <span className="ml-2 text-slate-400">(safe limit: {formatNum(b.hard_lower, 2)}–{formatNum(b.hard_upper, 2)})</span>
                                  )}
                                </div>
                              ) : (
                                <p className="text-xs text-slate-500 mb-3">
                                  Safe training range: {formatNum(b.hard_lower, 2)}–{formatNum(b.hard_upper, 2)} (reference only — your manual bounds are used as-is).
                                </p>
                              )}

                              {diceBoundsMode === "manual" && (
                                <div className="grid grid-cols-2 gap-3">
                                  <div>
                                    <label className="block text-xs font-black uppercase text-slate-500 mb-1">
                                      Lower Bound
                                    </label>
                                    <input
                                      type="number"
                                      step={b.is_int_like ? 1 : "any"}
                                      value={manual.lower ?? ""}
                                      onChange={(e) =>
                                        handleUpdateManualBound(
                                          b.feature,
                                          "lower",
                                          e.target.value === "" ? null : parseFloat(e.target.value)
                                        )
                                      }
                                      className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-bold focus:ring-2 ring-violet-500 outline-none"
                                    />
                                  </div>
                                  <div>
                                    <label className="block text-xs font-black uppercase text-slate-500 mb-1">
                                      Upper Bound
                                    </label>
                                    <input
                                      type="number"
                                      step={b.is_int_like ? 1 : "any"}
                                      value={manual.upper ?? ""}
                                      onChange={(e) =>
                                        handleUpdateManualBound(
                                          b.feature,
                                          "upper",
                                          e.target.value === "" ? null : parseFloat(e.target.value)
                                        )
                                      }
                                      className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-bold focus:ring-2 ring-violet-500 outline-none"
                                    />
                                  </div>
                                </div>
                              )}
                            </div>
                          );
                        }

                        // categorical
                        const allowed = diceManualBounds[b.feature]?.allowed_categories || b.auto_allowed_categories || [];
                        return (
                          <div key={b.feature} className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                            <div className="flex items-center justify-between mb-3">
                              <div className="font-black text-slate-800">{b.display_name || b.feature}</div>
                              <span className="text-[12px] font-black px-2 py-0.5 rounded-full bg-amber-100 text-amber-700">
                                CATEGORICAL
                              </span>
                            </div>

                            <div className="text-xs text-slate-600 mb-2">
                              {diceBoundsMode === "auto"
                                ? `Auto-selected ${allowed.length} categor${allowed.length === 1 ? "y" : "ies"} from successful cases.`
                                : "Toggle which categories DiCE is allowed to use."}
                            </div>

                            <div className="flex flex-wrap gap-2">
                              {(b.all_categories || []).map((cat) => {
                                const isAllowed = allowed.includes(cat);
                                return (
                                  <button
                                    key={cat}
                                    onClick={() =>
                                      diceBoundsMode === "manual" &&
                                      handleToggleAllowedCategory(b.feature, cat)
                                    }
                                    disabled={diceBoundsMode === "auto"}
                                    className={`text-xs font-bold px-3 py-1.5 rounded-lg transition-all ${
                                      isAllowed
                                        ? "bg-emerald-100 text-emerald-700 border border-emerald-300"
                                        : "bg-white text-slate-500 border border-slate-200"
                                    } ${
                                      diceBoundsMode === "auto"
                                        ? "cursor-not-allowed opacity-70"
                                        : "cursor-pointer hover:scale-105"
                                    }`}
                                  >
                                    {isAllowed && "✓ "}
                                    {cat}
                                  </button>
                                );
                              })}
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    <div className="p-4 border-t bg-slate-50 flex justify-end gap-3">
                      <button
                        onClick={() => setDiceBoundsModalOpen(false)}
                        className="px-5 py-2 rounded-xl bg-violet-600 text-white font-black hover:bg-violet-700 transition-all"
                      >
                        DONE
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* ============================================ */}
              {/* DiCE FAILING SAMPLES PICKER MODAL           */}
              {/* ============================================ */}
              {dicePickerOpen && (
                <div className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4">
                  <div className="bg-white rounded-2xl w-full max-w-7xl max-h-[92vh] overflow-hidden flex flex-col shadow-2xl animate-in zoom-in duration-300">
                    <div className="p-6 border-b bg-slate-50 flex justify-between items-center gap-4 flex-wrap">
                      <div>
                        <h3 className="text-xl font-black flex items-center gap-2 text-slate-800">
                          <Table className="text-violet-600" /> Pick a Sample to Convert
                        </h3>
                        <p className="text-xs text-slate-500 mt-1">
                          All samples below were predicted as <span className="font-bold">"{diceClassNames[diceFailureClassIndex] || "Failure"}"</span> by the model.
                        </p>
                      </div>

                      <button
                        onClick={handleCloseDicePicker}
                        className="p-2 hover:bg-red-50 text-red-500 rounded-full transition-colors"
                      >
                        <X />
                      </button>
                    </div>

                    {!isLoadingDicePicker && dicePickerData && (
                      <div className="p-4 border-b bg-white flex flex-wrap items-center gap-4">
                        <div className="flex-1 min-w-[200px]">
                          <input
                            type="text"
                            value={dicePickerSearch}
                            onChange={(e) => setDicePickerSearch(e.target.value)}
                            placeholder="Search by index, class, or value..."
                            className="w-full bg-slate-50 border border-slate-200 rounded-xl px-4 py-2.5 text-sm focus:ring-2 ring-violet-500 outline-none"
                          />
                        </div>

                        <div className="flex items-center gap-2 text-xs">
                          <span className="px-2.5 py-1 rounded-full bg-rose-100 text-rose-700 font-black">
                            {dicePickerData.total_failing_samples} failing samples
                          </span>
                          <span className="px-2.5 py-1 rounded-full bg-slate-100 text-slate-700 font-black">
                            of {dicePickerData.total_eval_samples} total
                          </span>
                        </div>
                      </div>
                    )}

                    <div className="overflow-auto flex-1 p-4 bg-white">
                      {isLoadingDicePicker ? (
                        <div className="flex items-center justify-center h-64">
                          <RefreshCw className="w-8 h-8 text-violet-500 animate-spin" />
                          <span className="ml-3 font-bold text-slate-600">Loading failing samples...</span>
                        </div>
                      ) : dicePickerVisibleRows.length === 0 ? (
                        <div className="text-center py-20 text-slate-400 font-bold">
                          {dicePickerData?.total_failing_samples === 0
                            ? "No failing samples found — the model predicted everything as success!"
                            : "No samples match your search."}
                        </div>
                      ) : (
                        <table className="w-full text-[11px] border-collapse">
                          <thead className="sticky top-0 z-10">
                            <tr className="bg-slate-200">
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap">#</th>
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap">Predicted</th>
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap">Actual</th>
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap">Correct</th>
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap">Confidence</th>
                              {(dicePickerData?.columns || []).map((col) => (
                                <th
                                  key={col.name}
                                  className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap"
                                >
                                  {col.display_name || col.name}
                                </th>
                              ))}
                              <th className="p-2 border border-slate-300 font-black text-slate-700 uppercase whitespace-nowrap sticky right-0 bg-slate-200">Action</th>
                            </tr>
                          </thead>
                          <tbody>
                            {dicePickerVisibleRows.map((row) => {
                              const isSelected = diceSelectedSampleIndex === row.sample_index;

                              return (
                                <tr
                                  key={row.sample_index}
                                  className={`transition-colors cursor-pointer ${
                                    isSelected
                                      ? "bg-violet-100 hover:bg-violet-200"
                                      : "bg-rose-50/40 hover:bg-rose-100/60"
                                  }`}
                                  onClick={() => handlePickDiceSample(row)}
                                >
                                  <td className="p-2 border border-slate-200 font-black text-slate-700 text-center whitespace-nowrap">
                                    {row.sample_index}
                                  </td>
                                  <td className="p-2 border border-slate-200 font-bold text-rose-700 text-center whitespace-nowrap">
                                    {row.predicted_class ?? "—"}
                                  </td>
                                  <td className="p-2 border border-slate-200 font-bold text-slate-700 text-center whitespace-nowrap">
                                    {row.actual_class ?? "—"}
                                  </td>
                                  <td className="p-2 border border-slate-200 text-center whitespace-nowrap">
                                    {row.is_correct === true && (
                                      <span className="text-[12px] font-black px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-700">✓</span>
                                    )}
                                    {row.is_correct === false && (
                                      <span className="text-[12px] font-black px-2 py-0.5 rounded-full bg-amber-100 text-amber-700">✗</span>
                                    )}
                                    {row.is_correct === null && (
                                      <span className="text-[12px] font-black px-2 py-0.5 rounded-full bg-slate-100 text-slate-700">—</span>
                                    )}
                                  </td>
                                  <td className="p-2 border border-slate-200 text-slate-700 text-center whitespace-nowrap">
                                    {row.predicted_proba !== null ? formatPercent(row.predicted_proba) : "—"}
                                  </td>
                                  {(dicePickerData?.columns || []).map((col) => (
                                    <td
                                      key={col.name}
                                      className="p-2 border border-slate-200 text-slate-600 whitespace-nowrap text-center"
                                    >
                                      {row.values?.[col.name] !== null && row.values?.[col.name] !== undefined
                                        ? String(row.values[col.name])
                                        : "—"}
                                    </td>
                                  ))}
                                  <td className="p-2 border border-slate-200 sticky right-0 bg-inherit">
                                    <button
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        handlePickDiceSample(row);
                                      }}
                                      className={`px-3 py-1.5 rounded-lg font-black text-[12px] transition-all whitespace-nowrap ${
                                        isSelected
                                          ? "bg-violet-700 text-white"
                                          : "bg-violet-600 text-white hover:bg-violet-700"
                                      }`}
                                    >
                                      {isSelected ? "✓ SELECTED" : "SELECT"}
                                    </button>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      )}
                    </div>

                    <div className="p-4 border-t bg-slate-50 flex items-center justify-between gap-4 flex-wrap">
                      <div className="text-xs text-slate-600 font-bold">
                        Showing {dicePickerVisibleRows.length} of {dicePickerData?.total_failing_samples ?? 0} failing samples
                      </div>

                      <button
                        onClick={handleCloseDicePicker}
                        className="px-5 py-2 rounded-xl bg-slate-800 text-white font-black hover:bg-slate-900 transition-all"
                      >
                        CLOSE
                      </button>
                    </div>
                  </div>
                </div>
              )}
              
              
            </div>
          </div>
        )}
        {/* STEP 8 */}
        {step === 6 && resultsSubView === "prediction" && (
            <div data-tour="prediction-section" className="space-y-8 animate-in fade-in duration-700 pb-20">
            {/* HEADER */}
            <div className="bg-slate-900 text-white p-10 rounded-3xl shadow-2xl relative overflow-hidden">
              <div className="relative z-10">
                <h2 className="text-3xl font-black mb-2 uppercase tracking-tighter flex items-center gap-3">
                  
                  Test New Data
                </h2>
                <p className="opacity-70 text-sm max-w-3xl">
                  Use trained models from this session to predict new samples. The same saved preprocessing,
                  feature selection, and trained model are used automatically.
                </p>

                <div className="mt-5 flex flex-wrap gap-3">
                  <button
                    onClick={() => {
                      setStep(6);
                      setResultsSubView("results");
                    }}
                    className="inline-flex items-center gap-2 bg-white text-slate-800 border border-white px-6 py-2.5 rounded-xl font-black text-[17px] hover:bg-slate-100 transition-all shadow"
                  >
                    <ArrowLeft className="w-5 h-5" /> Back Results
                  </button>
                </div>
              </div>

              <div className="absolute top-0 right-0 p-8 opacity-10">
                <BarChart3 size={130} />
              </div>
            </div>

            {/* MODEL + MODE */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="lg:col-span-1 bg-white rounded-3xl border border-slate-200 shadow-sm p-6">
                <h3 className="text-lg font-black text-slate-800 uppercase tracking-tight mb-4">
                  Prediction Setup
                </h3>

                <label className="block text-xs font-black text-slate-500 uppercase mb-2">
                  Trained Model
                </label>
                <select
                  value={predictionModel}
                  onChange={(e) => {
                    setPredictionModel(e.target.value);
                    setPredictionResult(null);
                    setPredictionErrorMessage("");
                  }}
                  className="w-full border border-slate-200 rounded-2xl px-4 py-3 font-bold text-slate-700 bg-white mb-5"
                >
                  {predictionModels.map((model) => (
                    <option key={model.model_name} value={model.model_name}>
                      {model.model_name}
                    </option>
                  ))}
                </select>

                <div data-tour="prediction-mode" className="grid grid-cols-2 gap-3 mb-5">
                  <button
                  onClick={() => {
                    setPredictionMode("manual");
                    setPredictionResult(null);
                    setPredictionErrorMessage("");
                  }}
                  className={`rounded-2xl px-4 py-3 font-black border transition-all ${
                    predictionMode === "manual"
                        ? "bg-violet-600 text-white border-violet-600 shadow"
                        : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                  }`}
                  >
                    Manual Input
                  </button>

                  <button
                  onClick={() => {
                    setPredictionMode("csv");
                    setPredictionResult(null);
                    setPredictionErrorMessage("");
                  }}
                  className={`rounded-2xl px-4 py-3 font-black border transition-all ${
                    predictionMode === "csv"
                        ? "bg-violet-600 text-white border-violet-600 shadow"
                        : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                  }`}
                >
                    Upload File
                  </button>
                </div>

                {selectedPredictionArtifact && (
                  <div className="space-y-3 text-sm">
                    <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                      <div className="text-[12px] font-black uppercase text-slate-400 mb-1">
                        Target
                      </div>
                      <div className="font-black text-slate-700">
                        {selectedPredictionArtifact.target}
                      </div>
                    </div>

                    <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                      <div className="text-[12px] font-black uppercase text-slate-400 mb-1">
                        Required Features
                      </div>
                      <div className="font-black text-slate-700">
                        {predictionFeatureSchema.length}
                      </div>
                    </div>

                    <div className="bg-slate-50 rounded-2xl border border-slate-200 p-4">
                      <div className="text-[12px] font-black uppercase text-slate-400 mb-1">
                        Classes
                      </div>
                      <div className="font-black text-slate-700">
                        {(selectedPredictionArtifact.class_names || []).join(", ") || "N/A"}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* INPUT AREA */}
              <div data-tour="prediction-input" className="lg:col-span-2 bg-white rounded-3xl border border-slate-200 shadow-sm p-6">
                <div className="flex items-center justify-between gap-4 flex-wrap mb-5">
                  <div>
                  <h3 className="text-lg font-black text-slate-800 uppercase tracking-tight">
                      {predictionMode === "manual" ? "Manual Sample Input" : "File Batch Prediction"}
                    </h3>
                    <p className="text-sm text-slate-500 mt-1">
                    {predictionMode === "manual"
                      ? "Enter values for one new sample."
                        : "Upload a CSV or Excel file with one or more rows using the same feature names."}
                    </p>
                  </div>

                  <button
                      data-tour="predict-button"
                    onClick={handleRunPrediction}
                    disabled={isPredicting || !predictionModel}
                  className={`inline-flex items-center gap-2 px-6 py-3 rounded-2xl font-black text-white shadow transition-all ${
                    isPredicting
                        ? "bg-violet-400 cursor-not-allowed"
                        : "bg-violet-600 hover:bg-violet-700"
                  }`}
                  >
                    
                    {isPredicting ? "PREDICTING..." : "RUN PREDICTION"}
                  </button>
                </div>

                {predictionMode === "manual" ? (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 max-h-[520px] overflow-y-auto pr-1">
                    {predictionFeatureSchema.map((feature) => (
                      <div
                        key={feature.name}
                        className="rounded-2xl border border-slate-200 bg-slate-50 p-4"
                      >
                        <label className="block text-[13px] font-black text-slate-800 uppercase tracking-wide mb-2">
                          {feature.display_name || feature.name}
                        </label>

                        {feature.type === "categorical" ? (
                          <select
                            value={manualPredictionInput[feature.name] ?? ""}
                            onChange={(e) => handleManualPredictionChange(feature.name, e.target.value)}
                            className="w-full border border-slate-200 rounded-xl px-3 py-2.5 font-bold text-slate-700 bg-white"
                          >
                            <option value="">Select category</option>
                            {(feature.unique_values || []).map((value) => (
                              <option key={String(value)} value={String(value)}>
                                {String(value)}
                              </option>
                            ))}
                          </select>
                        ) : (
                          <input
                            type="number"
                            step="any"
                            value={manualPredictionInput[feature.name] ?? ""}
                            onChange={(e) => handleManualPredictionChange(feature.name, e.target.value)}
                            placeholder={"Enter value"}
                            className="w-full border border-slate-200 rounded-xl px-3 py-2.5 font-bold text-slate-700 bg-white"
                          />
                        )}

                        <div className="mt-2 text-[11px] text-slate-400 font-bold">
                          Type: {feature.type}
                          {feature.type === "numerical" &&
                            feature.min !== null &&
                            feature.max !== null &&
                            ` • Range: ${formatNum(feature.min, 2)} to ${formatNum(feature.max, 2)}`}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="space-y-5">
                    <label className="block">
                      <div className="border-2 border-dashed border-violet-200 bg-violet-50/50 rounded-3xl p-8 text-center hover:bg-violet-50 transition-all cursor-pointer">
                        <Upload className="mx-auto text-violet-600 mb-3" size={42} />
                        <div className="font-black text-slate-800">
                          {predictionCsvFile ? predictionCsvFile.name : "Click to upload CSV or Excel"}
                        </div>
                        <div className="text-sm text-slate-500 mt-1">
                          Supported formats: CSV, XLS, XLSX, and XLSM. The target column will be removed automatically if it exists.
                        </div>
                      </div>

                      <input
                        type="file"
                        accept={predictionAcceptedFileTypes}
                        onChange={handlePredictionCsvChange}
                        className="hidden"
                      />
                    </label>


                    {predictionCsvRows.length > 0 && (
                      <div className="rounded-3xl border border-slate-200 overflow-hidden">
                        <div className="bg-slate-50 border-b border-slate-200 px-5 py-4 flex justify-between gap-4 flex-wrap">
                          <div>
                            <h4 className="font-black text-slate-800 uppercase tracking-tight">
                              Uploaded Data Preview
                            </h4>
                            <p className="text-xs text-slate-500 font-bold">
                              Showing first {Math.min(predictionCsvPreview.length, 10)} of {predictionCsvRows.length} row(s).
                            </p>
                          </div>
                        </div>

                        <div className="overflow-x-auto max-h-56 overflow-y-auto">
                          <table className="w-full text-left">
                            <thead className="sticky top-0 z-10 bg-white border-b border-slate-200">
                              <tr>
                                {Object.keys(predictionCsvPreview[0] || {}).map((col) => (
                                  <th key={col} className="px-4 py-3 text-[10px] font-black uppercase text-slate-500">
                                    {col}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y">
                              {predictionCsvPreview.map((row, idx) => (
                                <tr key={idx} className="hover:bg-slate-50">
                                  {Object.keys(row).map((col) => (
                                    <td key={col} className="px-4 py-3 text-sm font-bold text-slate-600">
                                      {row[col] === "" ? "—" : String(row[col])}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>

            {/* ERRORS */}
            {predictionErrorMessage && (
              <div data-tour="prediction-result" className="bg-white border border-rose-200 rounded-3xl p-6 shadow-sm">
                <h3 className="text-lg font-black text-rose-700 uppercase tracking-tight mb-2">
                  Prediction Needs Attention
                </h3>
                <p className="text-sm font-bold text-slate-700 leading-relaxed">
                  {predictionErrorMessage}
                </p>
              </div>
            )}

            {/* WARNINGS */}
          {(() => {
              const warningCards = getPredictionWarningCards(predictionResult?.warnings || []);
              return warningCards.length > 0 ? (
                <div data-tour="prediction-result" className="bg-amber-50 border border-amber-200 rounded-3xl p-6 shadow-sm">
                  <h3 className="text-lg font-black text-amber-800 uppercase tracking-tight mb-3">
                    Prediction Notes
                  </h3>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {warningCards.map((warning, idx) => (
                      <div
                        key={`${warning.title}-${idx}`}
                        className="bg-white/80 border border-amber-100 rounded-2xl px-4 py-3 text-sm shadow-sm"
                      >
                        <div className="text-[10px] font-black uppercase tracking-widest text-amber-700 mb-1">
                          {warning.title}
                        </div>
                        <div className="font-bold text-amber-900 leading-relaxed">
                          {warning.message}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : null;
            })()}

            {/* RESULTS */}
            {predictionResult?.predictions?.length > 0 && (
              <div className="bg-white rounded-3xl border border-slate-200 shadow-sm overflow-hidden">
                <div className="p-6 border-b bg-slate-50 flex items-center justify-between gap-4 flex-wrap">
                  <div>
                    <h3 className="text-lg font-black text-slate-800 uppercase tracking-tight flex items-center gap-2">
                      
                      Prediction Results
                    </h3>
                    <p className="text-sm text-slate-500 mt-1">
                      {predictionResult.n_rows} row(s) predicted using {predictionResult.model_name}.
                    </p>
                  </div>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead className="bg-white border-b border-slate-200 text-center">
                      <tr className="text-[12px] font-black uppercase text-slate-500 tracking-widest">
                        <th className="px-6 py-5 text-left">Row</th>
                        <th className="px-6 py-5">Prediction</th>
                        {predictionResult?.target_mapping && <th className="px-6 py-5">Encoded</th>}
                        <th className="px-6 py-5">Confidence</th>
                        <th className="px-6 py-5 text-left">Probabilities</th>
                      </tr>
                    </thead>

                    <tbody className="divide-y text-center">
                      {predictionResult.predictions.map((row) => (
                        <tr key={row.row_index} className="hover:bg-violet-50/30 transition-all">
                          <td className="px-6 py-5 text-left font-black text-slate-700">
                            #{row.row_index}
                          </td>

                          <td className="px-6 py-5">
                            <span className="inline-flex px-3 py-1.5 rounded-full bg-violet-100 text-violet-700 font-black text-sm">
                              {row.predicted_label}
                            </span>
                          </td>

                          {predictionResult?.target_mapping && (
                            <td className="px-6 py-5 font-bold text-slate-500">
                              {row.predicted_encoded}
                            </td>
                          )}

                          <td className="px-6 py-5 font-black text-emerald-600">
                            {row.confidence === null || row.confidence === undefined
                              ? "N/A"
                              : formatPercent(row.confidence)}
                          </td>

                          <td className="px-6 py-5 text-left">
                            <div className="flex flex-wrap gap-2">
                              {Object.entries(row.probabilities || {}).map(([label, value]) => (
                                <span
                                  key={label}
                                  className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-slate-100 text-slate-700 text-xs font-black"
                                >
                                  {label}: {formatPercent(value)}
                                </span>
                              ))}

                              {!row.probabilities && (
                                <span className="text-slate-400 font-bold text-sm">
                                  Probabilities not available
                                </span>
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}


        {/* STEP 9 — Workflow Review */}
        {step === 9 && (
          <div className="space-y-8 animate-in fade-in duration-700 pb-20">

            {/* HEADER */}
            <div className="bg-gradient-to-br from-slate-950 via-indigo-950 to-slate-900 text-white p-10 rounded-3xl shadow-2xl relative overflow-hidden">
              <div className="relative z-10">
                <div className="inline-flex items-center gap-2 rounded-full bg-white/10 border border-white/15 px-3 py-1 text-[11px] font-black uppercase tracking-widest text-indigo-100 mb-4">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-300" />
                  Final workflow
                </div>

                <div className="flex items-start justify-between gap-6 flex-wrap">
                  <div className="max-w-3xl">
                    <h2 className="text-3xl font-black mb-3 uppercase tracking-tighter flex items-center gap-3">
                      Workflow Review
                    </h2>
                    <p className="text-slate-200 text-sm leading-relaxed">
                      Review the session timeline and choose how the final PDF report ranks models and displays confusion matrices.
                    </p>
                  </div>

                  <div className="flex flex-wrap gap-3">
                    <button
                      onClick={() => setStep(7)}
                      className="inline-flex items-center gap-2 bg-white text-slate-800 border border-white px-6 py-2.5 rounded-xl font-black text-[17px] hover:bg-slate-100 transition-all shadow"
                    >
                      <ArrowLeft className="w-5 h-5" /> Back
                    </button>

                    <button
                      data-tour="export-report"
                      onClick={handleExportWorkflowReport}
                      disabled={loadingReport}
                      className={`inline-flex items-center gap-2 px-6 py-2.5 rounded-xl font-black text-[17px] text-white shadow transition-all ${
                        loadingReport
                          ? "bg-violet-400 cursor-not-allowed"
                          : "bg-violet-600 hover:bg-violet-700 focus:outline-none focus:ring-2 focus:ring-violet-200 shadow-violet-900/20"
                      }`}
                    >
                      <Download className="w-5 h-5" />
                      {loadingReport ? "Generating Pdf..." : "Download Full Report"}
                    </button>
                  </div>
                </div>

                <div className="mt-7 grid grid-cols-1 md:grid-cols-4 gap-4 text-sm">
                  <div className="bg-white/10 rounded-2xl border border-white/15 p-4">
                    <div className="text-[12px] font-black uppercase text-slate-300 mb-1">Dataset</div>
                    <div className="font-bold text-white truncate">{file ? file.name : "Processed dataset"}</div>
                  </div>
                  <div className="bg-white/10 rounded-2xl border border-white/15 p-4">
                    <div className="text-[12px] font-black uppercase text-slate-300 mb-1">Workflow Events</div>
                    <div className="font-bold text-white">{workflowHistory.length}</div>
                  </div>
                  <div className="bg-white/10 rounded-2xl border border-white/15 p-4">
                    <div className="text-[12px] font-black uppercase text-slate-300 mb-1">Best Model</div>
                    <div className="font-bold text-white truncate">{workflowBestModel?.model_name || "—"}</div>
                  </div>
                  <div className="bg-white/10 rounded-2xl border border-white/15 p-4">
                    <div className="text-[12px] font-black uppercase text-slate-300 mb-1">Report Status</div>
                    <div className="font-bold text-emerald-200">{trainingResults.length ? "Ready" : "Awaiting training"}</div>
                  </div>
                </div>
              </div>

              <div className="absolute top-0 right-0 p-8 opacity-10">
                <Activity size={130} />
              </div>
            </div>

            {/* REPORT EXPORT OPTIONS */}
            <div className="bg-white rounded-3xl border border-slate-200 shadow-sm p-7">
              <div className="flex items-start justify-between gap-6 flex-wrap mb-5">
                <div>
                  <h3 className="text-lg font-black text-slate-800 uppercase tracking-tight">
                    Report Export Options
                  </h3>
                  <p className="text-sm text-slate-500 mt-1">
                    These settings control the generated PDF report from this Workflow page.
                  </p>
                </div>
                <span className="text-[12px] font-black px-3 py-1.5 rounded-full bg-violet-50 text-violet-700 border border-violet-100">
                  Source of truth for report export
                </span>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-[1fr_220px] gap-4">
                <div>
                  <label className="block text-xs font-black text-slate-500 uppercase mb-2">
                    Report ranking metric
                  </label>
                  <select
                    value={workflowReportMetric}
                    onChange={(e) => setWorkflowReportMetric(e.target.value)}
                    className="w-full border border-slate-200 rounded-2xl px-4 py-3 font-bold text-slate-700 bg-slate-50 shadow-sm hover:border-violet-300 focus:outline-none focus:ring-2 focus:ring-violet-100 focus:border-violet-400 transition-all"
                  >
                    <option value="f1">F1</option>
                    <option value="accuracy">Accuracy</option>
                    <option value="precision">Precision</option>
                    <option value="recall">Recall</option>
                    <option value="auc">AUC-ROC</option>
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-black text-slate-500 uppercase mb-2">
                    Confusion matrices
                  </label>
                  <input
                    type="number"
                    min="1"
                    max="10"
                    value={workflowConfusionCount}
                    onChange={(e) => setWorkflowConfusionCount(Math.max(1, Math.min(10, parseInt(e.target.value || "3"))))}
                    className="w-full border border-slate-200 rounded-2xl px-4 py-3 font-bold text-slate-700 bg-slate-50 shadow-sm hover:border-violet-300 focus:outline-none focus:ring-2 focus:ring-violet-100 focus:border-violet-400 transition-all"
                  />
                  
                </div>
              </div>
            </div>

            {/* WORKFLOW TIMELINE */}
            <div className="bg-white rounded-3xl border border-slate-200 shadow-sm p-7">
              <div className="flex items-center justify-between mb-6 gap-4 flex-wrap">
                <div>
                  <h3 className="text-lg font-black text-slate-800 uppercase tracking-tight">Workflow Timeline</h3>
                  <p className="text-sm text-slate-500 mt-1">A concise audit trail of the main steps completed in this session.</p>
                </div>
                <button
                  onClick={handleFetchWorkflowHistory}
                  disabled={loadingWorkflowHistory}
                  className={`text-xs px-4 py-2 rounded-xl font-black border transition-all ${
                    loadingWorkflowHistory
                      ? "bg-slate-100 text-slate-300 border-slate-200 cursor-not-allowed"
                      : "bg-white text-violet-700 border-violet-200 hover:bg-violet-50"
                  }`}
                >
                  {loadingWorkflowHistory ? "Loading…" : "↺ Refresh"}
                </button>
              </div>

              {loadingWorkflowHistory && (
                <div className="flex items-center justify-center py-10 gap-3 text-slate-400">
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span className="text-sm font-bold">Loading timeline…</span>
                </div>
              )}

              {!loadingWorkflowHistory && workflowHistory.length === 0 && (
                <div className="text-center py-10 text-slate-400 font-bold text-sm">
                  No events recorded yet. Complete workflow steps to build the timeline.
                </div>
              )}

              {!loadingWorkflowHistory && workflowHistory.length > 0 && (
                <div className="relative pl-2">
                  <div className="absolute left-6 top-0 bottom-0 w-[2px] bg-violet-100 rounded-full" />
                  <div className="space-y-4">
                    {workflowHistory.map((evt, i) => {
                      const uploadColumnItems = getWorkflowUploadColumnItems(evt);

                      return (
                        <div key={i} className="flex gap-4 relative">
                          <div className="w-10 h-10 rounded-full bg-violet-100 border-4 border-white shadow-sm flex items-center justify-center shrink-0 z-10 mt-1">
                            <span className="text-[12px] font-black text-violet-700">{i + 1}</span>
                          </div>
                          <div className="flex-1 min-w-0 max-w-full overflow-hidden bg-slate-50 rounded-2xl border border-slate-200 p-5 hover:bg-white hover:shadow-sm transition-all">
                            <div className="flex items-start justify-between gap-2 flex-wrap mb-1">
                              <div className="flex-1 min-w-0 max-w-full overflow-hidden">
                                <div className="font-black text-slate-800 text-sm">
                                  {getWorkflowEventTitle(evt)}
                                </div>
                                <span className="inline-flex items-center px-2.5 py-0.5 rounded-full bg-violet-100 text-violet-700 text-[12px] font-black uppercase tracking-wide">
                                  {formatWorkflowStepLabel(evt.step)}
                                </span>
                              </div>
                              <span className="text-[12px] text-slate-400 font-bold whitespace-nowrap shrink-0">
                                {evt.timestamp ? new Date(evt.timestamp).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"}) : ""}
                              </span>
                            </div>
                            <p className="max-w-full overflow-hidden whitespace-normal break-words [overflow-wrap:anywhere] text-xs text-slate-500 font-medium leading-relaxed mt-2">{evt.summary}</p>
                            <div className="mt-3 flex flex-wrap gap-2 min-w-0 max-w-full overflow-hidden whitespace-normal">
                              {getWorkflowEventDetails(evt).map((line, idx) => {
                                const showUploadColumns = uploadColumnItems.length > 0 && String(line).startsWith("Shape:");

                                return showUploadColumns ? (
                                  <div key={idx} className="block min-w-0 max-w-full overflow-hidden whitespace-normal rounded-xl bg-white border border-slate-200 px-3 py-2 text-[11px] font-bold leading-relaxed text-slate-600">
                                    <div className="font-black text-slate-800">{line}</div>
                                    <div className="mt-2 flex flex-wrap gap-2 max-w-full overflow-hidden">
                                      {uploadColumnItems.map((col, colIdx) => (
                                        <span
                                          key={`${col}-${colIdx}`}
                                          className="inline-flex max-w-full items-center rounded-full border border-slate-200 bg-white px-2.5 py-0.5 text-[12px] font-semibold text-slate-600 shadow-none whitespace-normal break-words [overflow-wrap:anywhere]"
                                        >
                                          {col}
                                        </span>
                                      ))}
                                    </div>
                                  </div>
                                ) : (
                                  <span key={idx} className="block min-w-0 max-w-full overflow-hidden whitespace-normal break-words [overflow-wrap:anywhere] rounded-xl bg-white border border-slate-200 px-3 py-1 text-[11px] font-bold leading-relaxed text-slate-600">
                                    {line}
                                  </span>
                                );
                              })}
                            </div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>

          </div>
        )}
      </main>

      {/* Guidelines Modal */}
      {guidelinesOpen && (
        <GuidelinesModal
          onClose={() => setGuidelinesOpen(false)}
          onStartFullDemo={handleLoadDemo}
          demoLoading={demoLoading}
        />
      )}

      {/* Toast notifications */}
      <div className="fixed bottom-6 right-6 z-[100] flex flex-col gap-2 pointer-events-none">
        {toasts.map((t) => (
          <div
            key={t.id}
            className={`flex items-center gap-3 px-4 py-3 rounded-2xl shadow-xl text-sm font-bold pointer-events-auto animate-in slide-in-from-bottom-2 fade-in duration-300 ${
              t.type === "error" ? "bg-red-600 text-white" : "bg-slate-900 text-white"
            }`}
          >
            {t.type === "error" ? (
              <X className="w-4 h-4 shrink-0" />
            ) : (
              <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-400" />
            )}
            {t.message}
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;
