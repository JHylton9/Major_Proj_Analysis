from __future__ import annotations

from analysis_core import DEFAULT_OUTPUT_DIR, run_full_analysis


def main() -> None:
    result = run_full_analysis()
    print(result["console_report"])
    print(f"\nArtifacts saved to: {DEFAULT_OUTPUT_DIR.resolve()}")
    print("Open the Streamlit dashboard with: streamlit run streamlit_app.py")


if __name__ == "__main__":
    main()
