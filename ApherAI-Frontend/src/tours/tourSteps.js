// ─────────────────────────────────────────────────────────────────────────────
// ApherAI Product Tour Steps
// Each export is an array of Driver.js step objects.
// Elements prefixed with [data-tour="..."] are the stable selectors.
// Steps whose element is absent are silently skipped by filterExistingSteps().
// ─────────────────────────────────────────────────────────────────────────────

export const uploadValidationTour = [
  {
    popover: {
      title: "Welcome to ApherAI",
      description:
        "ApherAI is a full end-to-end machine-learning platform. This tour walks you through uploading a dataset and understanding what the validation step found. Use the arrows or keyboard ← → to move between steps.",
      side: "over",
      align: "center",
    },
  },
  {
    element: '[data-tour="upload-area"]',
    popover: {
      title: "Upload Your Dataset",
      description:
        "Drag and drop a CSV or Excel file here, or click to browse. ApherAI accepts .csv, .xlsx, and .xls formats. The demo dataset is already loaded — 100 synthetic loan applications with 9 features and a binary target (loan_approved).",
      side: "bottom",
      align: "center",
    },
  },
  {
    element: '[data-tour="upload-button"]',
    popover: {
      title: "Analyze Dataset",
      description:
        "Once a file is selected, click Analyze Dataset. ApherAI's ingestion pipeline detects column types, normalises missing tokens (empty strings, 'N/A', 'None', '-'), and validates every feature for readiness.",
      side: "top",
      align: "center",
    },
  },
  {
    element: '[data-tour="validation-legend"]',
    popover: {
      title: "Three-Color Validation System",
      description:
        "Red — Blocking: critical issues (non-numeric values in a numeric column, encoding conflicts) that must be fixed or the column removed before you can continue. Blue — Suggestions: usable as-is but with optional improvements (outliers, missing values, encoding). Green — Clean: passed all checks, ready for modeling.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="validation-green-column"]',
    popover: {
      title: "Green Columns — Clean",
      description:
        "Green columns passed every automated check. They have the correct detected type, no invalid values, and no structural issues. No action is required — they flow directly into the next step without modification.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="validation-blue-column"]',
    popover: {
      title: "Blue Columns — Optional Improvements",
      description:
        "Blue columns are usable but have optional improvement opportunities. Examples: statistical outliers detected by the IQR method, or a categorical column that could be encoded to numeric for better model compatibility. You can continue without fixing them.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="validation-red-column"]',
    popover: {
      title: "Red Columns — Must Fix",
      description:
        "Red columns have blocking issues. For the demo dataset, employment_type is red because it contains categorical text (Full-time, Part-time, Self-employed, Unemployed) that needs to be converted to numeric before modeling. You must either convert or remove all red columns before the Continue button unlocks.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="validation-column-stats"]',
    popover: {
      title: "Column Statistics",
      description:
        "Each column card shows: Missing (null or empty values), Valid (usable values), Invalid (values that don't match the detected type), and Unique (distinct value count). Click any column card to open the action panel with available fixes.",
      side: "right",
      align: "start",
    },
  },
  {
    element: '[data-tour="validation-summary"]',
    popover: {
      title: "Validation Summary Strip",
      description:
        "This strip gives an at-a-glance count of green, blue, and red columns plus the overall status. 'Blocked' means at least one red column exists. 'Ready with suggestions' means only optional blue issues remain. 'All clear' means the dataset needs no changes.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="convert-to-numeric-action"]',
    popover: {
      title: "Convert Categorical to Numeric",
      description:
        "Click Convert to Numeric to open the encoding dialog. Choose between Auto mapping (each unique value gets a sequential number: 0, 1, 2…) or Binary mapping (mark which categories mean 1 — all others become 0). The exact mapping is shown as a preview before you confirm, so you know what the model will see.",
      side: "right",
      align: "center",
    },
  },
  {
    element: '[data-tour="validation-outlier-actions"]',
    popover: {
      title: "Handle Outliers",
      description:
        "ApherAI uses the IQR (Interquartile Range) method to detect statistical outliers — values more than 1.5× IQR beyond Q1 or Q3. You can: Mark as Missing (impute later), Replace with Mean or Median, Replace with a Custom Constant, or Keep As-Is. For the demo dataset, income has 3 high-income outliers in the 290k–310k range.",
      side: "right",
      align: "center",
    },
  },
  {
    element: '[data-tour="validation-continue"]',
    popover: {
      title: "Continue When Ready",
      description:
        "This button unlocks once all blocking (red) issues are resolved. Click it to proceed to the data-cleaning and imputation step. Blue issues can be left unresolved — they are optional.",
      side: "left",
      align: "center",
    },
  },
];

export const imputationTour = [
  {
    element: '[data-tour="imputation-section"]',
    popover: {
      title: "Missing Value Handling",
      description:
        "Imputation replaces missing values so every row can participate in model training. Machine learning models cannot train on rows that contain NaN — imputation fills those gaps using statistical estimates. For the demo dataset, years_employed is empty for Unemployed workers.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="imputation-global"]',
    popover: {
      title: "Global Imputation Defaults",
      description:
        "Apply one strategy to ALL numerical columns and one strategy to ALL categorical columns at once. Numerical strategies: Mean (fast, good for symmetric data), Median (better for skewed data or when outliers are present), Constant (fill with a fixed value), KNN (uses similar rows — most accurate but slower). Categorical: Mode fills with the most common category value.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="imputation-per-column"]',
    popover: {
      title: "Per-Column Imputation",
      description:
        "The table shows every column with its detected type, missing count, and strategy dropdown. Override individual columns when the global default is not appropriate — for example, keep Mean globally but switch years_employed to Median because it is skewed by the zero values for unemployed workers. The type dropdown lets you change numerical to categorical (or vice versa) — a column needs 15 or fewer unique values to be considered categorical.",
      side: "top",
      align: "start",
    },
  },
  {
    element: '[data-tour="imputation-preview"]',
    popover: {
      title: "Preview Cleaned Data",
      description:
        "Click Preview to open a full table showing the dataset after imputation is applied. This lets you verify that missing values were filled as expected before proceeding. The preview uses original display column names, not internal safe names.",
      side: "bottom",
      align: "center",
    },
  },
  {
    element: '[data-tour="download-cleaned-data"]',
    popover: {
      title: "Download Cleaned Data",
      description:
        "After applying imputation, a Download Data button appears here. It exports the cleaned dataset as a CSV file — useful for auditing what changed, sharing the preprocessed data, or using it in external tools.",
      side: "bottom",
      align: "center",
    },
  },
  {
    element: '[data-tour="imputation-continue"]',
    popover: {
      title: "Continue to Features",
      description:
        "Once imputation strategies look correct, click here to proceed to feature ranking, target selection, and class balancing. You can return at any time using the step indicator at the top of the page.",
      side: "left",
      align: "center",
    },
  },
];

export const featureSelectionTour = [
  {
    element: '[data-tour="feature-section"]',
    popover: {
      title: "Feature Selection, Target & Balancing",
      description:
        "This step has three jobs: (1) select the target column — what you want to predict, (2) configure class balancing to handle imbalanced datasets, and (3) rank features by predictive power and optionally remove weak ones. All three directly affect model training quality.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="target-selector"]',
    popover: {
      title: "Select Target Column",
      description:
        "Choose the column the model will predict. ApherAI only lists columns with 15 or fewer unique values and no missing values as candidates — this is the rule that distinguishes classification targets from continuous features. For the demo dataset, select loan_approved (0 = rejected, 1 = approved). The target is automatically excluded from input features.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="target-distribution"]',
    popover: {
      title: "Target Class Distribution",
      description:
        "This chart shows how many samples belong to each class. A balanced dataset (roughly equal counts) is ideal. The demo dataset has approximately 60% approvals and 40% rejections — slightly imbalanced. The Imbalance Ratio (IR) is shown: IR above 2 usually warrants balancing to prevent the model from ignoring the minority class.",
      side: "top",
      align: "start",
    },
  },
  {
    element: '[data-tour="balancing-section"]',
    popover: {
      title: "Class Balancing",
      description:
        "When one class has far more samples, the model tends to predict the majority class and ignore the minority. Balancing fixes this. SMOTE creates synthetic minority samples by interpolating between existing ones. ADASYN focuses synthesis on harder borderline cases. Random Oversampling duplicates minority rows. Random Undersampling removes majority rows. Use None if the dataset is already balanced (IR close to 1).",
      side: "top",
      align: "start",
    },
  },
  {
    element: '[data-tour="apply-balance"]',
    popover: {
      title: "Apply Balancing",
      description:
        "Click to apply the selected balancing method. The After Balancing chart updates to show the new class distribution. Balancing is optional — you can skip it and train on the original distribution if the imbalance ratio is acceptable.",
      side: "top",
      align: "center",
    },
  },
  {
    element: '[data-tour="feature-selection-toggle"]',
    popover: {
      title: "Enable Feature Selection",
      description:
        "When enabled, ApherAI removes low-importance features before training. Benefits: higher accuracy (less noise), faster training, lower overfitting risk, and more interpretable models. Especially recommended for datasets with more than 10 features.",
      side: "right",
      align: "center",
    },
  },
  {
    element: '[data-tour="feature-ranking-method"]',
    popover: {
      title: "Ranking Method",
      description:
        "ANOVA F-score: fastest, best for linear relationships between features and target. Chi-Square: designed for categorical features only. Mutual Information: captures non-linear dependencies, more thorough. Kruskal-Wallis: non-parametric alternative to ANOVA for non-normal distributions. MRMR: balances relevance and redundancy between features — best for final selection but slowest. Start with ANOVA for a quick first look.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="analyze-features-btn"]',
    popover: {
      title: "Analyze Features",
      description:
        "Runs the selected ranking algorithm against your dataset and target column. Results appear immediately as a ranked bar chart. Each bar shows the relative importance score — higher bars indicate stronger signal for predicting the target.",
      side: "bottom",
      align: "center",
    },
  },
  {
    element: '[data-tour="feature-results"]',
    popover: {
      title: "Feature Importance Chart",
      description:
        "Features are sorted by importance score from highest to lowest. The bar width shows relative predictive power. For the demo dataset, credit_score and existing_debt typically rank highest for loan approval prediction. Scroll down to see all features.",
      side: "top",
      align: "start",
    },
  },
  {
    element: '[data-tour="feature-selection-strategy"]',
    popover: {
      title: "Selection Strategy",
      description:
        "General (Same for All): all selected models train on the same top-K features. Simpler, faster, and easier to compare results across models. Advanced (Per-Model): each model gets its own optimal feature subset — different algorithms may benefit from different features. More accurate but slower and harder to compare directly.",
      side: "top",
      align: "start",
    },
  },
  {
    element: '[data-tour="feature-selection-mode"]',
    popover: {
      title: "Auto vs Manual Selection",
      description:
        "Auto (Recommended): ApherAI tests multiple values of K (top-K features) using cross-validation and picks the K that maximises your chosen metric (F1, Accuracy, Precision, or Recall). Manual: you directly choose which features to include by checking them individually — useful when domain knowledge should override statistical importance scores.",
      side: "top",
      align: "start",
    },
  },
  {
    element: '[data-tour="features-continue"]',
    popover: {
      title: "Continue to Training",
      description:
        "Once the target is selected and feature selection is configured (or skipped), click here to proceed to model selection and training.",
      side: "left",
      align: "center",
    },
  },
];

export const trainingTour = [
  {
    element: '[data-tour="training-section"]',
    popover: {
      title: "Model Training",
      description:
        "ApherAI trains multiple classifiers simultaneously and compares them. This step lets you choose an evaluation strategy, select which algorithms to include, review balancing, and optionally run hyperparameter optimisation before training.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="training-mode"]',
    popover: {
      title: "Evaluation Mode",
      description:
        "Train/Test Split: splits data once (e.g. 80/20). Fastest — ideal for large datasets. K-Fold Cross-Validation: splits data K times and averages the results — more reliable estimates, especially for smaller datasets, and shows how stable models are across different data subsets. Split + K-Fold: does both evaluations for the most complete picture. The number of folds is configurable (default: 5).",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="model-selection"]',
    popover: {
      title: "11 Available Algorithms",
      description:
        "Linear: Logistic Regression, Linear SVM. Tree-Based: Decision Tree, Random Forest, Extra Trees. Boosting: Gradient Boosting, XGBoost, LightGBM, CatBoost. Other: K-Nearest Neighbors, Naive Bayes. Select multiple to compare them side by side. Start with Random Forest and Logistic Regression for a fast baseline, then add XGBoost or LightGBM for potentially higher accuracy.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="balancing-section"]',
    popover: {
      title: "Class Balancing",
      description:
        "If you applied balancing in the previous step it is already stored here. You can switch the method before training. If your target classes are balanced (Imbalance Ratio close to 1), set this to None to avoid unnecessary oversampling.",
      side: "top",
      align: "start",
    },
  },
  {
    element: '[data-tour="optimization-section"]',
    popover: {
      title: "Hyperparameter Optimisation",
      description:
        "ApherAI uses Optuna (Bayesian optimisation) to automatically search for the best model configuration — number of trees, learning rate, depth, regularisation strength, etc. Run this before training to unlock higher-accuracy models. Each model's search takes 30–120 seconds. Results are shown in the optimisation history table below.",
      side: "top",
      align: "start",
    },
  },
  {
    element: '[data-tour="train-button"]',
    popover: {
      title: "Train Models",
      description:
        "Click to start training all selected models. All models run sequentially using the configured evaluation mode and balancing settings. Results appear on the next page with accuracy, F1, precision, recall, AUC, and confusion matrices for every model.",
      side: "top",
      align: "center",
    },
  },
];

export const resultsTour = [
  {
    element: '[data-tour="results-section"]',
    popover: {
      title: "Training Results",
      description:
        "After training, every model's performance is measured and displayed here. You can sort by any metric, download the full results report, and proceed to explainability or live prediction from this page.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="metrics-table"]',
    popover: {
      title: "Model Comparison Table",
      description:
        "Each row is one trained model. Columns: Accuracy (overall correct predictions), Precision (true positives / all predicted positives — low false alarms), Recall (true positives / all actual positives — low missed cases), F1 Score (harmonic mean of precision and recall — best default for imbalanced data), AUC (area under ROC curve — higher is always better). Use the Sort by dropdown to re-rank by the metric that matters most to your use case.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="best-model"]',
    popover: {
      title: "Best Model Badge",
      description:
        "ApherAI automatically identifies the top-performing model for the selected metric. This badge highlights the winner. When you proceed to XAI or prediction, this model is pre-selected — you can change it at any time in those steps.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="confusion-matrix"]',
    popover: {
      title: "Confusion Matrix",
      description:
        "Breaks predictions into four quadrants. True Positive: correctly predicted the positive class. True Negative: correctly predicted the negative class. False Positive: predicted positive but was actually negative (false alarm). False Negative: predicted negative but was actually positive (missed case). A strong model has high TP and TN with near-zero FP and FN.",
      side: "top",
      align: "start",
    },
  },
  {
    element: '[data-tour="results-continue"]',
    popover: {
      title: "Proceed to Explainability",
      description:
        "Click Open XAI Page to proceed to PIA, SHAP, LIME, and DiCE explainability analysis. You can also click Test New Data to immediately run predictions, or Download Results to export the metrics table.",
      side: "left",
      align: "center",
    },
  },
];

export const xaiTour = [
  {
    element: '[data-tour="xai-section"]',
    popover: {
      title: "Explainability (XAI)",
      description:
        "XAI (Explainable AI) helps you understand WHY the model makes its predictions — not just what they are. ApherAI provides four complementary methods: PIA (global feature importance by permutation), SHAP (per-prediction attribution scores), LIME (local surrogate models), and DiCE (counterfactual what-if scenarios). Each method answers a different question.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="pia-section"]',
    popover: {
      title: "PIA — Permutation Importance Analysis",
      description:
        "PIA measures how much model accuracy drops when a feature's values are randomly shuffled across all rows. A large accuracy drop means the feature is critical to the model's decisions. PIA is model-agnostic, works with any algorithm, and is fast. Configure the number of repeats — more repeats gives more stable estimates but takes longer.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="shap-section"]',
    popover: {
      title: "SHAP — SHapley Additive exPlanations",
      description:
        "SHAP assigns each feature a contribution score for every individual prediction. A positive SHAP value means the feature pushed the prediction toward the positive class; negative means it pushed toward the negative class. The summary plot shows the distribution of SHAP values across all samples. The sample size controls how many rows are used — larger gives a more accurate summary but runs slower.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="lime-section"]',
    popover: {
      title: "LIME — Local Interpretable Model-agnostic Explanations",
      description:
        "LIME explains one prediction at a time by fitting a simple linear model in the local neighbourhood of that sample. It slightly perturbs the input values and observes how the prediction changes — features that cause big changes are important for that prediction. Use the Global tab for overall average importance, or the Local tab to drill into a specific row's explanation.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="dice-section"]',
    popover: {
      title: "DiCE — Diverse Counterfactual Explanations",
      description:
        "DiCE answers: what is the minimum change needed to flip this prediction? It generates actionable what-if scenarios — for example, 'If income increases to X and credit score improves to Y, the loan would be approved.' Especially useful for understanding model decisions, auditing fairness, and giving applicants clear and actionable feedback.",
      side: "bottom",
      align: "start",
    },
  },
];

export const diceTour = [
  {
    element: '[data-tour="dice-model-selector"]',
    popover: {
      title: "Select Model",
      description:
        "Choose which trained model to generate counterfactuals from. Different models may produce different — sometimes more realistic or more diverse — counterfactuals. Tree-based models like Random Forest and XGBoost typically produce tighter, more constrained counterfactuals.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="dice-target-class"]',
    popover: {
      title: "Target Class (Desired Outcome)",
      description:
        "Select the class you want the counterfactual to flip toward. For a loan dataset, this is typically the Approved (1) class. DiCE will search for the minimal feature changes needed to achieve this outcome for samples currently predicted as the other class.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="dice-actionable-features"]',
    popover: {
      title: "Actionable Features",
      description:
        "Only features checked here can be changed in counterfactuals. Select features that can realistically change in practice — for example, income, credit score, or education level. Do not select fixed or immutable attributes like age at application or applicant ID. The list order reflects feature importance ranking.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="dice-bounds-mode"]',
    popover: {
      title: "Feature Bounds",
      description:
        "Auto bounds: constrains changes to the range seen in the training data (shown as a reference below). This prevents unrealistic counterfactuals like income = 999999. Manual bounds: lets you set any custom range — useful when you know the realistic business constraints for each feature (e.g. credit score can only go up to 850).",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="dice-sample-picker"]',
    popover: {
      title: "Sample to Explain",
      description:
        "Pick a specific sample to generate counterfactuals for. Only samples predicted as the NON-target class are shown here — these are the cases where a counterfactual flip is meaningful. The picker shows the actual feature values so you can select an interesting or representative case.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="dice-run-button"]',
    popover: {
      title: "Run DiCE",
      description:
        "Starts the counterfactual generation using a genetic search algorithm. ApherAI generates diverse counterfactuals (typically 3–5) that show different paths to a different outcome. Generation takes 5–30 seconds depending on dataset size and the number of actionable features selected.",
      side: "top",
      align: "center",
    },
  },
  {
    element: '[data-tour="dice-results"]',
    popover: {
      title: "Counterfactual Results",
      description:
        "Each result card shows one counterfactual scenario: changed features are highlighted with their original value → new value. The probability bar shows the model's confidence in the counterfactual class. Multiple diverse counterfactuals let you choose the most realistic or easiest-to-achieve path.",
      side: "top",
      align: "start",
    },
  },
];

export const testNewDataTour = [
  {
    element: '[data-tour="prediction-section"]',
    popover: {
      title: "Test New Data",
      description:
        "Use any saved model to predict on new samples — either by entering values manually for a single sample, or uploading a CSV file for batch predictions. The input schema is validated automatically against what the model was trained on.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="prediction-mode"]',
    popover: {
      title: "Input Mode",
      description:
        "Manual: enter feature values one by one for a single-row prediction. Best for exploring individual cases interactively. CSV: upload a file with one or more rows for batch predictions — the target column is ignored if present and results are returned as a downloadable CSV.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="prediction-input"]',
    popover: {
      title: "Feature Input Form",
      description:
        "Each feature from the training schema appears here. Categorical features show a dropdown with the exact valid categories from training — no free text. Numerical features show the training mean as a placeholder and the valid range below the input. The model accepts exactly the same feature set it was trained on.",
      side: "bottom",
      align: "start",
    },
  },
  {
    element: '[data-tour="predict-button"]',
    popover: {
      title: "Run Prediction",
      description:
        "Sends the input values through the same preprocessing pipeline used during training — same imputation strategy, same encoding, same feature selection — and returns the predicted class and per-class probability scores.",
      side: "top",
      align: "center",
    },
  },
  {
    element: '[data-tour="prediction-result"]',
    popover: {
      title: "Prediction Result",
      description:
        "The predicted class is displayed with per-class probability bars. A high confidence score (e.g. 95%) means the sample is far from the decision boundary and the model is certain. A low score (e.g. 55%) means the sample is borderline — consider using DiCE counterfactuals to understand what would tip the prediction the other way.",
      side: "top",
      align: "start",
    },
  },
];

export const reportTour = [
  {
    element: '[data-tour="export-report"]',
    popover: {
      title: "Export Full Workflow Report",
      description:
        "Generates a comprehensive PDF report of the entire session: dataset metadata, validation findings, imputation choices, feature importance rankings, model performance metrics, XAI results (PIA, SHAP, LIME, DiCE), and all configuration decisions. Useful for documentation, presentations, academic submissions, or compliance audits.",
      side: "top",
      align: "center",
    },
  },
];
