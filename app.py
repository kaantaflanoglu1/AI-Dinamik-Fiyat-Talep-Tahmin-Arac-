from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> None:
    try:
        import pandas as pd
        import streamlit as st
    except ImportError as exc:
        print(f"Missing dashboard dependency: {exc.name}")
        print("Install requirements before running: streamlit run app.py")
        return

    st.set_page_config(page_title="Dynamic Pricing Demand Demo", layout="wide")
    st.title("Dynamic Pricing Demand Demo")

    scorecard_path = ROOT / "reports" / "dataset_scorecard.csv"
    if scorecard_path.exists():
        st.subheader("Dataset Selection Scorecard")
        st.dataframe(pd.read_csv(scorecard_path), use_container_width=True)
    else:
        st.info("Run preprocessing first: py -3 scripts/preprocess_datasets.py")

    processed = ROOT / "data" / "processed"
    series_files = sorted(processed.glob("*_daily_timeseries.csv"))
    if series_files:
        selected = st.selectbox("Time series", [path.name for path in series_files])
        df = pd.read_csv(processed / selected)
        date_col = next((col for col in df.columns if "date" in col.lower()), None)
        numeric_cols = df.select_dtypes("number").columns.tolist()
        if date_col and numeric_cols:
            metric = st.selectbox("Metric", numeric_cols)
            chart_df = df[[date_col, metric]].set_index(date_col)
            st.line_chart(chart_df)

    st.info("The forecasting model and Gemini recommendation panel come in the next implementation step.")


if __name__ == "__main__":
    main()
