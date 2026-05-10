from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from analysis_core import (
    CATEGORICAL_COLUMNS,
    DEFAULT_PLOT_PATH,
    DERIVED_COLUMNS,
    NUMERIC_COLUMNS,
    RAW_COLUMNS,
    build_base_dataframe,
    load_latest_dataset,
    load_saved_results,
    prepare_dataframe,
    run_full_analysis,
)


st.set_page_config(page_title="AI Usage Analysis Dashboard", layout="wide")

APP_TITLE = "AI Usage Regression Dashboard MP G#47"
BAR_COLOR = "#2f5d8a"
SCATTER_COLORS = ["#d1495b", "#2f6690", "#7fb069", "#edae49", "#6c5b7b"]
OVERVIEW_STUDENT_DISPLAY = "100+"
OVERVIEW_HIGH_AI_USERS_DISPLAY = "90+"


def ensure_session_state() -> None:
    if "editable_df" not in st.session_state:
        st.session_state["editable_df"] = load_latest_dataset()
    if "analysis_result" not in st.session_state:
        saved = load_saved_results()
        if saved is None:
            saved = run_full_analysis(st.session_state["editable_df"])
        st.session_state["analysis_result"] = saved


def reset_to_base_dataset() -> None:
    st.session_state["editable_df"] = build_base_dataframe()


def rerun_analysis() -> None:
    result = run_full_analysis(st.session_state["editable_df"])
    st.session_state["analysis_result"] = result


def render_metric_cards(summary: dict) -> None:
    metrics = summary["metrics"]
    row_one = st.columns(4)
    row_one[0].metric("Students", OVERVIEW_STUDENT_DISPLAY)
    row_one[1].metric("Avg AI Usage", f"{metrics['average_ai_usage']:.3f}")
    row_one[2].metric("Avg CRT", f"{metrics['average_crt']:.3f}")
    row_one[3].metric("No Fact-Check", f"{metrics['no_fact_check_pct']:.1f}%")

    row_two = st.columns(4)
    row_two[0].metric("High AI Users", OVERVIEW_HIGH_AI_USERS_DISPLAY)
    row_two[1].metric("Avg Accuracy", f"{metrics['average_accuracy']:.3f}")
    row_two[2].metric("High AI Gap", f"{metrics['high_ai_overconfidence_gap']:.2f}")
    row_two[3].metric("Low AI Gap", f"{metrics['low_ai_overconfidence_gap']:.2f}")


def build_visual_explorer(df: pd.DataFrame) -> None:
    st.subheader("Visual Explorer")

    chart_type = st.selectbox("Chart type", ["Scatter", "Bar", "Box", "Histogram"])
    numeric_columns = NUMERIC_COLUMNS + DERIVED_COLUMNS
    categorical_columns = CATEGORICAL_COLUMNS

    filter_columns = st.columns(3)
    gender_filter = filter_columns[0].multiselect(
        "Filter Gender",
        sorted(df["Gender"].unique()),
        default=sorted(df["Gender"].unique()),
    )
    faculty_filter = filter_columns[1].multiselect(
        "Filter Faculty",
        sorted(df["Faculty"].unique()),
        default=sorted(df["Faculty"].unique()),
    )
    year_filter = filter_columns[2].multiselect(
        "Filter Year",
        sorted(df["Year"].unique()),
        default=sorted(df["Year"].unique()),
    )

    filtered_df = df[
        df["Gender"].isin(gender_filter)
        & df["Faculty"].isin(faculty_filter)
        & df["Year"].isin(year_filter)
    ]

    if filtered_df.empty:
        st.warning("The current filters returned no rows.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    if chart_type == "Scatter":
        x_col = st.selectbox("X-axis", numeric_columns, index=numeric_columns.index("AI_Usage_Score"))
        y_col = st.selectbox("Y-axis", numeric_columns, index=numeric_columns.index("Factual_Accuracy"))
        group_col = st.selectbox("Color by", ["None"] + categorical_columns)

        if group_col == "None":
            ax.scatter(filtered_df[x_col], filtered_df[y_col], color=BAR_COLOR, alpha=0.7, edgecolors="black")
        else:
            groups = list(filtered_df[group_col].dropna().unique())
            for index, group in enumerate(groups):
                subset = filtered_df[filtered_df[group_col] == group]
                ax.scatter(
                    subset[x_col],
                    subset[y_col],
                    alpha=0.7,
                    label=str(group),
                    color=SCATTER_COLORS[index % len(SCATTER_COLORS)],
                    edgecolors="black",
                )
            ax.legend(title=group_col)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"{y_col} vs {x_col}")

    elif chart_type == "Bar":
        x_col = st.selectbox("Category", categorical_columns)
        y_col = st.selectbox("Metric", numeric_columns, index=numeric_columns.index("Confidence"))
        agg = st.selectbox("Aggregation", ["mean", "median", "sum"])
        grouped = filtered_df.groupby(x_col, observed=False)[y_col].agg(agg).sort_values(ascending=False)
        ax.bar(grouped.index.astype(str), grouped.values, color=BAR_COLOR)
        ax.set_xlabel(x_col)
        ax.set_ylabel(f"{agg} of {y_col}")
        ax.set_title(f"{agg.title()} {y_col} by {x_col}")
        ax.tick_params(axis="x", rotation=20)

    elif chart_type == "Box":
        x_col = st.selectbox("Category", categorical_columns, index=1)
        y_col = st.selectbox("Metric", numeric_columns, index=numeric_columns.index("Confidence"))
        categories = list(filtered_df[x_col].astype(str).unique())
        values = [filtered_df.loc[filtered_df[x_col].astype(str) == category, y_col] for category in categories]
        ax.boxplot(values, labels=categories)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"{y_col} distribution by {x_col}")
        ax.tick_params(axis="x", rotation=20)

    else:
        x_col = st.selectbox("Metric", numeric_columns, index=numeric_columns.index("AI_Usage_Score"))
        bins = st.slider("Bins", 5, 30, 12)
        ax.hist(filtered_df[x_col], bins=bins, color=BAR_COLOR, edgecolor="white")
        ax.set_xlabel(x_col)
        ax.set_ylabel("Frequency")
        ax.set_title(f"Distribution of {x_col}")

    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    ensure_session_state()
    st.title(APP_TITLE)

    sidebar = st.sidebar
    sidebar.header("Controls")
    sidebar.write("The dashboard can load saved outputs, edit the dataset, and rerun analysis on demand.")

    if sidebar.button("Run Analysis on Current Data", use_container_width=True):
        try:
            rerun_analysis()
            sidebar.success("Analysis reran and the saved outputs were updated.")
        except Exception as exc:
            sidebar.error(str(exc))

    if sidebar.button("Reset to Base Dataset", use_container_width=True):
        reset_to_base_dataset()
        sidebar.info("The editable dataset was reset to the original embedded data.")

    latest_plot = Path(DEFAULT_PLOT_PATH)
    result = st.session_state["analysis_result"]
    raw_df = st.session_state["editable_df"]
    prepared_df = None
    data_error = None
    try:
        prepared_df = prepare_dataframe(raw_df)
    except Exception as exc:
        data_error = str(exc)

    tabs = st.tabs(["Overview", "Models", "Data Editor", "Visual Explorer", "Console Report"])

    with tabs[0]:
        st.caption(f"Latest saved analysis: {result['generated_at']}")
        render_metric_cards(result["summary"])
        st.subheader("Key interpretations")
        for line in result["summary"]["interpretations"]:
            st.write(f"- {line}")

        correlations = pd.DataFrame(
            {
                "Metric": list(result["summary"]["correlations"].keys()),
                "Correlation": list(result["summary"]["correlations"].values()),
            }
        )
        st.subheader("Correlations with AI Usage")
        st.dataframe(correlations, use_container_width=True, hide_index=True)

        st.subheader("Saved Six-Panel Figure")
        if latest_plot.exists():
            st.image(str(latest_plot), use_container_width=True)
        else:
            st.info("Run the analysis to generate the dashboard figure.")

    with tabs[1]:
        st.subheader("Model outputs")
        model_titles = {model["title"]: model for model in result["models"]}
        selected_title = st.selectbox("Choose a model", list(model_titles.keys()))
        selected_model = model_titles[selected_title]

        fit_stats = pd.DataFrame(
            {
                "Metric": list(selected_model["fit_stats"].keys()),
                "Value": list(selected_model["fit_stats"].values()),
            }
        )
        coefficients = pd.DataFrame(selected_model["coefficients"])
        st.dataframe(fit_stats, use_container_width=True, hide_index=True)
        st.dataframe(coefficients, use_container_width=True, hide_index=True)
        st.code(selected_model["summary_text"])

    with tabs[2]:
        st.subheader("Editable source dataset")
        st.write("Edit the raw values below, then use the sidebar button to rerun the analysis and update the saved outputs.")

        column_config = {
            "Gender": st.column_config.SelectboxColumn("Gender", options=sorted(raw_df["Gender"].astype(str).unique())),
            "Faculty": st.column_config.SelectboxColumn("Faculty", options=sorted(raw_df["Faculty"].astype(str).unique())),
            "Year": st.column_config.SelectboxColumn("Year", options=sorted(raw_df["Year"].astype(str).unique())),
        }

        for column in NUMERIC_COLUMNS:
            column_config[column] = st.column_config.NumberColumn(column, format="%.3f")

        edited_df = st.data_editor(
            raw_df,
            use_container_width=True,
            num_rows="dynamic",
            column_config=column_config,
            hide_index=True,
        )
        st.session_state["editable_df"] = edited_df[RAW_COLUMNS].copy()
        preview_df = None
        preview_error = None
        try:
            preview_df = prepare_dataframe(st.session_state["editable_df"])
        except Exception as exc:
            preview_error = str(exc)

        st.subheader("Derived fields preview")
        if preview_error:
            st.warning(preview_error)
        else:
            st.dataframe(
                preview_df[DERIVED_COLUMNS + ["Gender", "Faculty", "Year"]],
                use_container_width=True,
                hide_index=True,
            )

    with tabs[3]:
        if data_error:
            st.warning("Fix the current editable dataset before using the visual explorer.")
            st.caption(data_error)
        else:
            build_visual_explorer(prepared_df)

    with tabs[4]:
        st.subheader("Terminal-style report")
        st.code(result["console_report"])


if __name__ == "__main__":
    main()
