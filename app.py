import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import google.generativeai as genai
import plotly.graph_objects as go

# ---------------------------
# Configure Gemini API
# ---------------------------
genai.configure(api_key="AIzaSyAd9W5L36jiPaVX55CMNOglkygcmDiZJ28")  # replace with your key

# ---------------------------
# Streamlit Page Config
# ---------------------------
st.set_page_config(page_title="ARIMA Forecast with AI Insights", layout="wide")
st.title("📊 ARIMA Forecasting with AI-Generated Business Insights")

# ---------------------------
# Cached ARIMA fit
# ---------------------------
@st.cache_data(show_spinner=False)
def fit_arima(train_series, order):
    model = ARIMA(train_series, order=order)
    return model.fit()

# ---------------------------
# File Upload
# ---------------------------
uploaded_file = st.file_uploader("Upload your sales dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        # ---------------------------
        # Auto-detect Date Column
        # ---------------------------
        date_col = None
        for col in df.columns:
            try:
                converted = pd.to_datetime(df[col], errors="coerce")
                non_na_ratio = converted.notna().sum() / len(converted)
                if non_na_ratio > 0.8:  # >80% values can be parsed as dates
                    date_col = col
                    df[col] = converted
                    break
            except:
                continue

        if date_col is None:
            st.error("❌ Could not detect a date column automatically.")
            st.stop()

        df = df.dropna(subset=[date_col])
        df.set_index(date_col, inplace=True)

        # ---------------------------
        # Auto-detect Sales Column
        # ---------------------------
        numeric_cols = df.select_dtypes(include=np.number).columns
        if len(numeric_cols) == 0:
            st.error("❌ No numeric column found for sales automatically.")
            st.stop()

        sales_col = df[numeric_cols].var().idxmax()

        # ---------------------------
        # Forecast Input + Options
        # ---------------------------
        st.subheader("🔮 ARIMA Forecast")
        forecast_steps = st.number_input(
            "Enter forecast horizon (days)",
            min_value=1, max_value=365, value=30, step=1
        )

        # --- User Options (Placed right after forecast days) ---
        st.markdown("### 📝 Select Insights to Generate")
        opt_bullets = st.checkbox("Pointed Insights", value=True)
        opt_report = st.checkbox("Final Report", value=True)

        proceed = st.button("🚀 Proceed", disabled=not (opt_bullets or opt_report))

        if proceed:
            # ---------------------------
            # Transform & Smooth Data
            # ---------------------------
            df['sales_log'] = np.log(df[sales_col].clip(lower=1))
            df['sales_smooth'] = df['sales_log'].rolling(window=3, min_periods=1).mean()

            # ---------------------------
            # Fit ARIMA & Forecast
            # ---------------------------
            arima_order = (5, 1, 0)
            model_fit = fit_arima(df['sales_smooth'], arima_order)

            forecast_log = model_fit.forecast(steps=int(forecast_steps))
            forecast = np.exp(forecast_log)

            forecast_df = pd.DataFrame({
                "date": pd.date_range(start=df.index[-1] + pd.Timedelta(days=1),
                                      periods=int(forecast_steps), freq="D"),
                "forecast": forecast.values
            })

            # ---------------------------
            # Confidence Score (Row-wise)
            # ---------------------------
            st.subheader("📈 Forecast Confidence & Comparison")
            train_size = int(len(df) * 0.9)
            train, test = df['sales_smooth'].iloc[:train_size], df['sales_smooth'].iloc[train_size:]

            if len(test) == 0:
                st.warning("⚠️ Dataset too small for confidence calculation")
            else:
                test_forecast_log = model_fit.forecast(steps=len(test))
                test_forecast = np.exp(test_forecast_log)
                test_actual = df[sales_col].iloc[train_size:]

                row_confidence = 100 - (abs(test_actual.values - test_forecast.values) / test_actual.values * 100)
                row_confidence = np.clip(row_confidence, 0, 100)

                compare_df = pd.DataFrame({
                    "Actual Sales": test_actual.values,
                    "Forecasted Sales": test_forecast.values,
                    "Confidence (%)": row_confidence
                }, index=test_actual.index)

                # --- Confidence Score + Custom Plot Side by Side ---
                col1, col2 = st.columns([1, 3])
                with col1:
                    avg_confidence = compare_df["Confidence (%)"].mean()
                    st.metric("✅ Avg Confidence Score", f"{avg_confidence:.2f}%")
                with col2:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=compare_df.index, y=compare_df["Actual Sales"],
                                             mode='lines+markers', name="Actual Sales", line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=compare_df.index, y=compare_df["Forecasted Sales"],
                                             mode='lines+markers', name="Forecasted Sales", line=dict(color='orange')))
                    fig.update_layout(title="Actual vs Forecasted Sales", xaxis=dict(title="Date"),
                                      yaxis=dict(title="Sales"), legend=dict(orientation="h", y=-0.2))
                    st.plotly_chart(fig, use_container_width=True)

                with st.expander("🔍 View Actual vs Forecasted Values with Confidence"):
                    st.dataframe(compare_df.style.format({
                        "Actual Sales": "{:.2f}",
                        "Forecasted Sales": "{:.2f}",
                        "Confidence (%)": "{:.2f}"
                    }))

            # ---------------------------
            # AI-Generated Insights
            # ---------------------------
            st.subheader("💡 AI-Generated Business Insights")
            last_actual = df[sales_col].iloc[-1]
            last_forecast = forecast_df['forecast'].iloc[-1]
            growth = (last_forecast - last_actual) / last_actual * 100

            prompt = f"""
            You are a senior business analyst. The latest actual sales is {last_actual:.2f}, 
            and the forecast for {forecast_steps} days ahead is {last_forecast:.2f} ({growth:.2f}% change).

            Format your response EXACTLY like this:
            📈 Opportunity: (1–2 sentences only, concise)
            ⚠️ Risk: (1–2 sentences only, concise)
            💡 Recommendation: (1–2 sentences only, concise)
            📑 Final Report: (3–4 lines, concise, actionable, focusing on business impact)
            """

            model_ai = genai.GenerativeModel("gemini-1.5-flash")
            response = model_ai.generate_content(prompt)

            if response and response.text:
                text = response.text.strip()
                text = text.replace("📈", "\n📈").replace("⚠️", "\n⚠️").replace("💡", "\n💡").replace("📑", "\n📑")
                lines = [line.strip() for line in text.split("\n") if line.strip()]

                # --- Extract bullets ---
                bullets = [line for line in lines if line.startswith(("📈", "⚠️", "💡"))]

                # --- Extract final report ---
                report = ""
                for i, line in enumerate(lines):
                    if "Final Report" in line:
                        report = line.split("Final Report:")[-1].strip()
                        break
                    elif line.startswith("📑") and i+1 < len(lines):
                        report = "\n".join(lines[i+1:])
                        break

                if not report:
                    report = (
                        f"Forecast shows a {growth:.2f}% change over the next {forecast_steps} days.\n"
                        "Monitor daily sales performance closely.\n"
                        "Adjust marketing or operational strategies as needed.\n"
                        "Identify risks early and prepare contingency plans."
                    )

                if opt_bullets and bullets:
                    st.markdown("**🔹 Key Insights:**")
                    for b in bullets:
                        st.markdown(b.replace("Opportunity:", "**Opportunity:**")
                                      .replace("Risk:", "**Risk:**")
                                      .replace("Recommendation:", "**Recommendation:**"))

                if opt_report:
                    st.markdown("---")
                    st.markdown("📑 **Final Report:**")
                    st.info(report)

            else:
                st.warning("⚠️ AI did not return a response.")

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
