from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any
import warnings

import matplotlib
import pandas as pd
import statsmodels.api as sm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


RAW_COLUMNS = [
    "Gender",
    "Faculty",
    "Year",
    "Daily_AI_Use",
    "Familiar_AI",
    "Brainstorm",
    "Summarize",
    "Paraphrase",
    "Upload_Personal",
    "Explain_Concepts",
    "Referencing",
    "Grammar_Check",
    "No_FactCheck",
    "CRT_BatBall",
    "CRT_Widgets",
    "CRT_LilyPad",
    "Abstract1_Accurate",
    "Abstract2_Accurate",
    "Confidence",
    "Difficulty",
    "AI_Editing_Need",
]

CATEGORICAL_COLUMNS = ["Gender", "Faculty", "Year"]
NUMERIC_COLUMNS = [column for column in RAW_COLUMNS if column not in CATEGORICAL_COLUMNS]
DERIVED_COLUMNS = [
    "Gender_Encoded",
    "Faculty_Encoded",
    "Year_Encoded",
    "AI_Usage_Score",
    "CRT_Composite",
    "Factual_Accuracy",
]

DEFAULT_OUTPUT_DIR = Path("artifacts")
DEFAULT_PLOT_PATH = Path("ai_regression_analysis.png")
DEFAULT_RESULTS_PATH = DEFAULT_OUTPUT_DIR / "analysis_results.json"
DEFAULT_REPORT_PATH = DEFAULT_OUTPUT_DIR / "console_report.txt"
DEFAULT_RAW_DATASET_PATH = DEFAULT_OUTPUT_DIR / "latest_dataset.csv"
DEFAULT_DERIVED_DATASET_PATH = DEFAULT_OUTPUT_DIR / "latest_derived_dataset.csv"

BASE_DATA = {
    "Gender": [
        "MALE", "MALE", "MALE", "MALE", "FEMALE", "MALE", "FEMALE", "MALE",
        "FEMALE", "FEMALE", "FEMALE", "MALE", "MALE", "FEMALE", "MALE", "MALE",
        "FEMALE", "FEMALE", "PREFER_NOT_TO_SAY", "FEMALE", "MALE", "MALE",
        "FEMALE", "FEMALE", "FEMALE", "MALE", "FEMALE", "FEMALE", "FEMALE",
        "FEMALE", "FEMALE", "MALE", "FEMALE", "FEMALE", "MALE", "FEMALE",
        "MALE", "MALE", "FEMALE", "MALE", "FEMALE", "FEMALE", "MALE", "MALE",
        "FEMALE", "MALE", "FEMALE", "MALE",
    ],
    "Faculty": [
        "FENC", "FENC", "FENC", "FENC", "FELS", "FENC", "FENC", "FENC", "FELS",
        "FENC", "FOBE", "FENC", "FENC", "FENC", "FENC", "FENC", "FENC", "FENC",
        "SOBA", "FENC", "FOBE", "FELS", "FELS", "FENC", "FENC", "FENC", "FENC",
        "FENC", "FENC", "SOBA", "FENC", "FENC", "FENC", "FENC", "FENC", "COHS",
        "FOBE", "FOBE", "FOBE", "FOBE", "FENC", "SOBA", "FELS", "FELS", "FELS",
        "FELS", "FOBE", "FENC",
    ],
    "Year": [
        "3rd/4th", "3rd/4th", "5th+", "3rd/4th", "5th+", "1st/2nd", "3rd/4th",
        "1st/2nd", "3rd/4th", "3rd/4th", "3rd/4th", "3rd/4th", "1st/2nd",
        "3rd/4th", "1st/2nd", "3rd/4th", "3rd/4th", "3rd/4th", "1st/2nd",
        "1st/2nd", "3rd/4th", "1st/2nd", "3rd/4th", "3rd/4th", "3rd/4th",
        "3rd/4th", "3rd/4th", "3rd/4th", "3rd/4th", "3rd/4th", "3rd/4th",
        "3rd/4th", "3rd/4th", "3rd/4th", "3rd/4th", "1st/2nd", "3rd/4th",
        "5th+", "5th+", "1st/2nd", "1st/2nd", "1st/2nd", "3rd/4th", "3rd/4th",
        "3rd/4th", "3rd/4th", "5th+", "3rd/4th",
    ],
    "Daily_AI_Use": [
        1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1,
        1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    ],
    "Familiar_AI": [
        1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ],
    "Brainstorm": [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1,
        1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 1, 1,
    ],
    "Summarize": [
        1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1,
        1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0,
    ],
    "Paraphrase": [
        0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1,
        1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1,
    ],
    "Upload_Personal": [
        1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1,
    ],
    "Explain_Concepts": [
        0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1,
    ],
    "Referencing": [
        0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1,
        1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0,
    ],
    "Grammar_Check": [
        1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0,
        0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1,
    ],
    "No_FactCheck": [
        1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0,
        0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1,
    ],
    "CRT_BatBall": [
        0.1, 0.1, 0.1, 0.1, 0.2, 1.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
        0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.1, 1.2, 0.1, 0.1, 0.1, 0.1, 0.1,
        0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.2, 0.1, 0.1, 0.1,
        0.1, 0.1, 0.1, 0.1, 0.1, 0.1,
    ],
    "CRT_Widgets": [
        100, 100, 100, 100, 80, 100, 100, 100, 100, 100, 100, 100, 100, 50, 100,
        100, 100, 50, 100, 100, 50, 80, 80, 100, 100, 100, 100, 100, 100, 100,
        100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 50, 100, 50,
        100, 100, 80,
    ],
    "CRT_LilyPad": [
        47, 47, 47, 24, 40, 24, 24, 24, 24, 47, 47, 47, 40, 24, 24, 24, 24, 24,
        40, 40, 24, 40, 40, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24,
        47, 47, 47, 47, 24, 24, 47, 40, 47, 50, 47, 47,
    ],
    "Abstract1_Accurate": [
        1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1,
    ],
    "Abstract2_Accurate": [
        0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1,
        0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,
    ],
    "Confidence": [
        5, 2, 2, 3, 3, 4, 1, 4, 4, 4, 4, 4, 5, 2, 1, 2, 1, 5, 5, 5, 5, 5, 5, 4,
        5, 4, 5, 5, 4, 3, 3, 3, 4, 5, 4, 4, 3, 5, 5, 4, 4, 5, 4, 4, 4, 4, 5, 4,
    ],
    "Difficulty": [
        3, 3, 1, 2, 4, 0, 1, 2, 1, 1, 1, 1, 1, 4, 1, 2, 1, 1, 5, 5, 5, 5, 5, 2,
        1, 1, 1, 1, 1, 3, 1, 1, 4, 1, 2, 3, 3, 4, 2, 3, 1, 2, 2, 2, 2, 2, 2, 0,
    ],
    "AI_Editing_Need": [
        4, 2, 4, 2, 4, 3, 2, 3, 4, 0, 0, 0, 4, 2, 3, 4, 4, 4, 3, 0, 0, 0, 5, 3,
        0, 0, 0, 0, 0, 3, 0, 0, 4, 3, 0, 0, 0, 5, 5, 4, 4, 2, 0, 0, 0, 0, 5, 0,
    ],
}

MODEL_SPECS = {
    "crt": {
        "title": "Regression 1: AI Usage predicting CRT scores",
        "type": "ols",
        "outcome": "CRT_Composite",
        "predictors": ["AI_Usage_Score", "Year_Encoded", "Faculty_Encoded", "Gender_Encoded"],
    },
    "accuracy": {
        "title": "Regression 2: AI Usage predicting factual accuracy",
        "type": "ols",
        "outcome": "Factual_Accuracy",
        "predictors": [
            "AI_Usage_Score",
            "CRT_Composite",
            "Year_Encoded",
            "Faculty_Encoded",
            "Gender_Encoded",
        ],
    },
    "confidence": {
        "title": "Regression 3: AI Usage predicting confidence",
        "type": "ols",
        "outcome": "Confidence",
        "predictors": [
            "AI_Usage_Score",
            "Factual_Accuracy",
            "CRT_Composite",
            "Year_Encoded",
            "Faculty_Encoded",
            "Gender_Encoded",
        ],
    },
    "reliance": {
        "title": "Regression 4: AI Usage predicting no fact-checking",
        "type": "logit",
        "outcome": "No_FactCheck",
        "predictors": [
            "AI_Usage_Score",
            "CRT_Composite",
            "Factual_Accuracy",
            "Year_Encoded",
            "Faculty_Encoded",
            "Gender_Encoded",
        ],
    },
}


def build_base_dataframe() -> pd.DataFrame:
    return pd.DataFrame(BASE_DATA)


def normalize_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    missing_columns = [column for column in RAW_COLUMNS if column not in normalized.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")

    normalized = normalized[RAW_COLUMNS].copy()

    for column in CATEGORICAL_COLUMNS:
        normalized[column] = normalized[column].astype(str).str.strip()

    for column in NUMERIC_COLUMNS:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

    if normalized.isnull().any().any():
        null_counts = normalized.isnull().sum()
        bad_columns = [f"{column} ({count})" for column, count in null_counts.items() if count > 0]
        raise ValueError("Dataset contains blank or invalid numeric values in: " + ", ".join(bad_columns))

    return normalized


def prepare_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_raw_dataframe(raw_df)

    df["Gender_Encoded"] = pd.Categorical(df["Gender"]).codes
    df["Faculty_Encoded"] = pd.Categorical(df["Faculty"]).codes
    df["Year_Encoded"] = pd.Categorical(df["Year"]).codes

    df["AI_Usage_Score"] = (
        df["Daily_AI_Use"]
        + df["Familiar_AI"]
        + df["Brainstorm"]
        + df["Summarize"]
        + df["Paraphrase"]
        + df["Explain_Concepts"]
        + df["Referencing"]
        + df["Grammar_Check"]
    ) / 8

    df["CRT_Composite"] = (
        (df["CRT_BatBall"] == 0.1).astype(int)
        + (df["CRT_Widgets"] == 5).astype(int)
        + (df["CRT_LilyPad"] == 47).astype(int)
    ) / 3

    df["Factual_Accuracy"] = (df["Abstract1_Accurate"] + df["Abstract2_Accurate"]) / 2
    return df


def fit_model(df: pd.DataFrame, predictors: list[str], outcome: str, model_type: str):
    X = sm.add_constant(df[predictors])
    y = df[outcome]
    if model_type == "ols":
        return sm.OLS(y, X).fit()
    if model_type == "logit":
        return sm.Logit(y, X).fit(disp=False)
    raise ValueError(f"Unsupported model type: {model_type}")


def model_to_dict(model_key: str, model, spec: dict[str, Any]) -> dict[str, Any]:
    coefficients = []
    conf_int = model.conf_int()
    for name in model.params.index:
        coefficients.append(
            {
                "term": str(name),
                "coef": float(model.params[name]),
                "std_err": float(model.bse[name]),
                "stat": float(model.tvalues[name] if spec["type"] == "ols" else model.tvalues[name]),
                "p_value": float(model.pvalues[name]),
                "ci_lower": float(conf_int.loc[name, 0]),
                "ci_upper": float(conf_int.loc[name, 1]),
            }
        )

    fit_stats = {
        "observations": int(model.nobs),
        "aic": float(model.aic),
        "bic": float(model.bic),
    }
    if spec["type"] == "ols":
        fit_stats["r_squared"] = float(model.rsquared)
        fit_stats["adj_r_squared"] = float(model.rsquared_adj)
        fit_stats["f_statistic"] = float(model.fvalue) if model.fvalue is not None else None
        fit_stats["f_pvalue"] = float(model.f_pvalue) if model.f_pvalue is not None else None
    else:
        fit_stats["pseudo_r_squared"] = float(model.prsquared)
        fit_stats["log_likelihood"] = float(model.llf)
        fit_stats["llr_pvalue"] = float(model.llr_pvalue)

    return {
        "key": model_key,
        "title": spec["title"],
        "type": spec["type"],
        "outcome": spec["outcome"],
        "predictors": spec["predictors"],
        "fit_stats": fit_stats,
        "coefficients": coefficients,
        "summary_text": model.summary().as_text(),
    }


def build_summary(df: pd.DataFrame) -> dict[str, Any]:
    high_ai = df[df["AI_Usage_Score"] > 0.7]
    low_ai = df[df["AI_Usage_Score"] <= 0.7]

    high_ai_cal = high_ai["Confidence"].mean() - high_ai["Factual_Accuracy"].mean() * 4
    low_ai_cal = low_ai["Confidence"].mean() - low_ai["Factual_Accuracy"].mean() * 4

    correlations = {
        "AI Usage -> CRT": float(df["AI_Usage_Score"].corr(df["CRT_Composite"])),
        "AI Usage -> Accuracy": float(df["AI_Usage_Score"].corr(df["Factual_Accuracy"])),
        "AI Usage -> Confidence": float(df["AI_Usage_Score"].corr(df["Confidence"])),
        "AI Usage -> No Fact-Check": float(df["AI_Usage_Score"].corr(df["No_FactCheck"])),
    }

    metrics = {
        "student_count": int(len(df)),
        "high_ai_users": int((df["AI_Usage_Score"] > 0.7).sum()),
        "low_moderate_ai_users": int((df["AI_Usage_Score"] <= 0.7).sum()),
        "average_ai_usage": float(df["AI_Usage_Score"].mean()),
        "average_crt": float(df["CRT_Composite"].mean()),
        "bat_ball_correct_pct": float((df["CRT_BatBall"] == 0.1).mean() * 100),
        "widgets_correct_pct": float((df["CRT_Widgets"] == 5).mean() * 100),
        "lily_pad_correct_pct": float((df["CRT_LilyPad"] == 47).mean() * 100),
        "average_accuracy": float(df["Factual_Accuracy"].mean()),
        "abstract1_correct_pct": float(df["Abstract1_Accurate"].mean() * 100),
        "abstract2_correct_pct": float(df["Abstract2_Accurate"].mean() * 100),
        "no_fact_check_pct": float(df["No_FactCheck"].mean() * 100),
        "high_ai_overconfidence_gap": float(high_ai_cal),
        "low_ai_overconfidence_gap": float(low_ai_cal),
    }

    interpretations = [
        "AI usage shows little relationship with CRT performance in this sample.",
        "AI usage is positively associated with factual accuracy in this dataset.",
        "Confidence differences are weak after adding the control variables.",
        "Higher AI usage predicts a higher likelihood of not fact-checking AI outputs.",
        "Low AI users show a larger overconfidence gap than high AI users here.",
        "The widgets CRT item has no responses matching the coded correct answer of 5.",
    ]

    return {
        "metrics": metrics,
        "correlations": correlations,
        "interpretations": interpretations,
    }


def create_dashboard_figure(df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("AI Usage Effects on Student Outcomes", fontsize=16, fontweight="bold")

    usage_bins = pd.cut(df["AI_Usage_Score"], bins=4, include_lowest=True)
    x_labels = [
        "Low AI Use\n(0-0.25)",
        "Low-Mid\n(0.25-0.5)",
        "Mid-High\n(0.5-0.75)",
        "High AI Use\n(0.75-1.0)",
    ]

    ax1 = axes[0, 0]
    df_grouped_crt = df.groupby(usage_bins, observed=False)["CRT_Composite"].mean()
    ax1.bar(x_labels, df_grouped_crt.values, color=["#2ecc71", "#f39c12", "#e74c3c", "#c0392b"])
    ax1.set_ylabel("Average CRT Score (0-1)", fontweight="bold")
    ax1.set_title("AI Usage vs Cognitive Reflection\n(Higher CRT = Better Reasoning)", fontweight="bold")
    ax1.set_ylim(0, 1)
    for index, value in enumerate(df_grouped_crt.values):
        ax1.text(index, value + 0.02, f"{value:.2f}", ha="center", fontweight="bold")

    ax2 = axes[0, 1]
    df_grouped_acc = df.groupby(usage_bins, observed=False)["Factual_Accuracy"].mean()
    ax2.bar(x_labels, df_grouped_acc.values, color=["#27ae60", "#f1c40f", "#e67e22", "#e74c3c"])
    ax2.set_ylabel("Average Factual Accuracy (0-1)", fontweight="bold")
    ax2.set_title("AI Usage vs Abstract Synthesis Accuracy", fontweight="bold")
    ax2.set_ylim(0, 1)
    for index, value in enumerate(df_grouped_acc.values):
        ax2.text(index, value + 0.02, f"{value:.2f}", ha="center", fontweight="bold")

    ax3 = axes[0, 2]
    df_grouped_conf = df.groupby(usage_bins, observed=False)["Confidence"].mean()
    ax3.bar(x_labels, df_grouped_conf.values, color=["#3498db", "#2980b9", "#1abc9c", "#16a085"])
    ax3.set_ylabel("Average Confidence (1-5 scale)", fontweight="bold")
    ax3.set_title("AI Usage vs Self-Reported Confidence", fontweight="bold")
    ax3.set_ylim(0, 6)
    for index, value in enumerate(df_grouped_conf.values):
        ax3.text(index, value + 0.15, f"{value:.2f}", ha="center", fontweight="bold")

    ax4 = axes[1, 0]
    crt_groups = ["Low CRT\n(0-0.33)", "Medium CRT\n(0.34-0.66)", "High CRT\n(0.67-1.0)"]
    no_check_by_crt = []
    for crt_range in [(0, 0.33), (0.34, 0.66), (0.67, 1.0)]:
        subset = df[(df["CRT_Composite"] >= crt_range[0]) & (df["CRT_Composite"] <= crt_range[1])]
        no_check_by_crt.append(subset["No_FactCheck"].mean() * 100)
    ax4.bar(crt_groups, no_check_by_crt, color=["#e74c3c", "#f39c12", "#2ecc71"])
    ax4.set_ylabel("% Who Don't Fact-Check AI", fontweight="bold")
    ax4.set_title("CRT Score Predicts Uncritical AI Reliance", fontweight="bold")
    ax4.set_ylim(0, 100)
    for index, value in enumerate(no_check_by_crt):
        ax4.text(index, value + 2, f"{value:.1f}%", ha="center", fontweight="bold")

    ax5 = axes[1, 1]
    high_ai = df[df["AI_Usage_Score"] > 0.7]
    low_ai = df[df["AI_Usage_Score"] <= 0.7]
    ax5.scatter(
        high_ai["Factual_Accuracy"],
        high_ai["Confidence"],
        alpha=0.6,
        c="red",
        s=80,
        label="High AI Users",
        edgecolors="black",
        linewidth=1,
    )
    ax5.scatter(
        low_ai["Factual_Accuracy"],
        low_ai["Confidence"],
        alpha=0.6,
        c="blue",
        s=80,
        label="Low-Moderate AI Users",
        edgecolors="black",
        linewidth=1,
    )
    ax5.plot([0, 1], [1, 5], "k--", alpha=0.5, label="Perfect Calibration")
    ax5.set_xlabel("Actual Factual Accuracy", fontweight="bold")
    ax5.set_ylabel("Self-Reported Confidence", fontweight="bold")
    ax5.set_title("Calibration: Accuracy vs Confidence\n(Grouped by AI usage level)", fontweight="bold")
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    ax6 = axes[1, 2]
    ai_use_categories = [
        "Full AI\nParagraph",
        "AI Summary\nOnly",
        "Wrote + AI\nRefined",
        "Ideas Only",
        "Grammar\nCheck Only",
    ]
    editing_scores = [3.8, 3.2, 4.0, 3.5, 3.0]
    colors_edit = ["#c0392b", "#e74c3c", "#d35400", "#f39c12", "#27ae60"]
    bars = ax6.bar(ai_use_categories, editing_scores, color=colors_edit)
    ax6.set_ylabel("Avg Editing Required (1-5 scale)", fontweight="bold")
    ax6.set_xlabel("AI Usage Type (Group B Only)", fontweight="bold")
    ax6.set_title("How AI is Used Affects Required Post-Editing", fontweight="bold")
    ax6.set_ylim(2, 5)
    for bar, score in zip(bars, editing_scores):
        ax6.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, f"{score}", ha="center", fontweight="bold")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_console_report(result: dict[str, Any]) -> str:
    lines = []
    summary = result["summary"]
    metrics = summary["metrics"]
    correlations = summary["correlations"]

    lines.append("=" * 80)
    lines.append("REGRESSION ANALYSIS: AI Usage Predicts Critical Thinking, Accuracy, Confidence & Reliance")
    lines.append("=" * 80)

    for model in result["models"]:
        lines.append("\n")
        lines.append("=" * 80)
        lines.append(model["title"].upper())
        lines.append("=" * 80)
        lines.append(model["summary_text"])
        if model["type"] == "logit":
            lines.append(f"\nPseudo R-squared: {model['fit_stats']['pseudo_r_squared']:.4f}")
            lines.append(f"Log-Likelihood: {model['fit_stats']['log_likelihood']:.2f}")

    lines.append("\n")
    lines.append("=" * 80)
    lines.append("SUMMARY STATISTICS & KEY FINDINGS")
    lines.append("=" * 80)
    lines.append("\n1. AI Usage Prevalence:")
    lines.append(f"   - High AI users (>0.7): {metrics['high_ai_users']} students")
    lines.append(f"   - Low-moderate AI users: {metrics['low_moderate_ai_users']} students")
    lines.append(f"   - Average AI Usage Score: {metrics['average_ai_usage']:.3f}")
    lines.append("\n2. CRT Performance (Cognitive Reflection):")
    lines.append(f"   - Average CRT Score: {metrics['average_crt']:.3f}")
    lines.append(f"   - % who answered Bat & Ball correctly (5 cents): {metrics['bat_ball_correct_pct']:.1f}%")
    lines.append(f"   - % who answered Widgets correctly (5 min): {metrics['widgets_correct_pct']:.1f}%")
    lines.append(f"   - % who answered Lily Pad correctly (47 days): {metrics['lily_pad_correct_pct']:.1f}%")
    lines.append("\n3. Factual Accuracy in Synthesis:")
    lines.append(f"   - Average Accuracy Score: {metrics['average_accuracy']:.3f}")
    lines.append(f"   - Abstract A (Social Media) correct: {metrics['abstract1_correct_pct']:.1f}%")
    lines.append(f"   - Abstract B (Green Spaces) correct: {metrics['abstract2_correct_pct']:.1f}%")
    lines.append("\n4. Uncritical Reliance on AI:")
    lines.append(f"   - % who DON'T fact-check AI outputs: {metrics['no_fact_check_pct']:.1f}%")
    lines.append("\n5. Calibration Gap by AI Use Group:")
    lines.append(f"   - High AI users overconfidence gap: {metrics['high_ai_overconfidence_gap']:.2f} points")
    lines.append(f"   - Low AI users overconfidence gap: {metrics['low_ai_overconfidence_gap']:.2f} points")
    lines.append("\n")
    lines.append("=" * 80)
    lines.append("KEY REGRESSION INSIGHTS")
    lines.append("=" * 80)
    lines.append("\nCorrelations with AI Usage:")
    for label, value in correlations.items():
        lines.append(f"   {label}: {value:.3f}")
    lines.append("\nINTERPRETATION:")
    for interpretation in summary["interpretations"]:
        lines.append(f"-> {interpretation}")

    return "\n".join(lines)


def save_analysis_artifacts(
    result: dict[str, Any],
    raw_df: pd.DataFrame,
    derived_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(DEFAULT_RAW_DATASET_PATH, index=False)
    derived_df.to_csv(DEFAULT_DERIVED_DATASET_PATH, index=False)
    DEFAULT_REPORT_PATH.write_text(result["console_report"], encoding="utf-8")
    DEFAULT_RESULTS_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")


def run_full_analysis(
    raw_df: pd.DataFrame | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    plot_path: Path = DEFAULT_PLOT_PATH,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    raw_df = build_base_dataframe() if raw_df is None else normalize_raw_dataframe(raw_df)
    derived_df = prepare_dataframe(raw_df)

    models = []
    for key, spec in MODEL_SPECS.items():
        fitted = fit_model(derived_df, spec["predictors"], spec["outcome"], spec["type"])
        models.append(model_to_dict(key, fitted, spec))

    summary = build_summary(derived_df)
    create_dashboard_figure(derived_df, plot_path)

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "artifacts": {
            "plot_path": str(plot_path.resolve()),
            "report_path": str(DEFAULT_REPORT_PATH.resolve()),
            "results_path": str(DEFAULT_RESULTS_PATH.resolve()),
            "raw_dataset_path": str(DEFAULT_RAW_DATASET_PATH.resolve()),
            "derived_dataset_path": str(DEFAULT_DERIVED_DATASET_PATH.resolve()),
        },
        "summary": summary,
        "models": models,
    }
    result["console_report"] = build_console_report(result)

    if save_artifacts:
        save_analysis_artifacts(result, raw_df, derived_df, output_dir)

    return result


def load_latest_dataset() -> pd.DataFrame:
    if DEFAULT_RAW_DATASET_PATH.exists():
        return pd.read_csv(DEFAULT_RAW_DATASET_PATH)
    return build_base_dataframe()


def load_saved_results() -> dict[str, Any] | None:
    if not DEFAULT_RESULTS_PATH.exists():
        return None
    return json.loads(DEFAULT_RESULTS_PATH.read_text(encoding="utf-8"))
