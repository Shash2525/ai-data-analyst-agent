import streamlit as st
import pandas as pd
from groq import Groq
import plotly.express as px

st.set_page_config(page_title="AI Data Analyst", layout="wide")

st.sidebar.title("AI Data Analyst")
st.sidebar.write("Upload CSV and Ask Questions")

st.title("AI Data Analyst Agent")

api_key = st.text_input("Enter Your API Key", type="password")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file, encoding='latin1')
    numeric_columns = df.select_dtypes(include=['number']).columns

    # Tabs
    tab1, tab2, tab3 = st.tabs([
        "Dataset",
        "Visualizations",
        "AI Insights"
    ])

    with tab1:

        st.subheader("Dataset Preview")

        st.dataframe(df)

        col1, col2 = st.columns(2)

        col1.metric("Rows", df.shape[0])

        col2.metric("Columns", df.shape[1])

        st.subheader("Dataset Columns")

        st.markdown("## 📂 Dataset Columns")

        search = st.text_input("Search Column")

        filtered_columns = [
        col for col in df.columns
            if search.lower() in col.lower()
        ]

        cols = st.columns(3)

        for i, col in enumerate(filtered_columns):

            cols[i % 3].markdown(
            f"""
            <div style="
                padding:12px;
                border-radius:10px;
                background-color:#1e1e1e;
                margin-bottom:10px;
                text-align:center;
                font-weight:bold;
                color:white;
                border:1px solid #444;
                    ">
                        {col}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    with tab2:

        st.subheader("Visualizations")

        if len(numeric_columns) > 0:

            selected_column = st.selectbox(
                "Select Column",
                numeric_columns
            )

            chart_type = st.selectbox(
                "Select Chart Type",
                ["Line Chart", "Bar Chart", "Histogram"]
            )

            if chart_type == "Line Chart":

                fig = px.line(df, y=selected_column)

            elif chart_type == "Bar Chart":

                fig = px.bar(df, y=selected_column)

            elif chart_type == "Histogram":

                fig = px.histogram(df, x=selected_column)

            st.plotly_chart(fig, width='stretch')

    with tab3:

        st.subheader("AI Insights")

        if st.button("Generate AI Insights") and api_key:

            insights_prompt = f"""
            You are a senior data analyst.

            Analyze this dataset.

            Columns:
            {df.columns.tolist()}

            Statistics:
            {df.describe().to_string()}

            Provide:
            - key trends
            - anomalies
            - business insights
            - recommendations

            Keep it concise.
            """

            client = Groq(api_key=api_key)

            with st.spinner("Generating AI insights..."):

                response = client.chat.completions.create(
                    messages=[
                        {
                            "role": "user",
                            "content": insights_prompt
                        }
                    ],
                    model="llama-3.1-8b-instant"
                )

                insights = response.choices[0].message.content

                st.write(insights)

        # KPI Section
        st.subheader("Business KPIs")

        col1, col2, col3 = st.columns(3)

        if 'Sales' in df.columns:
            col1.metric(
                "Total Sales",
                f"{df['Sales'].sum():.2f}"
            )

        if 'Profit' in df.columns:
            col2.metric(
                "Total Profit",
                f"{df['Profit'].sum():.2f}"
            )

        if 'Discount' in df.columns:
            col3.metric(
                "Average Discount",
                f"{df['Discount'].mean():.2f}"
            )

        # Question Section
        question = st.text_input(
            "Ask a question about your data"
        )

        if question and api_key:

            client = Groq(api_key=api_key)

            prompt = f"""
            You are a data analyst.

            Dataset Columns:
            {df.columns.tolist()}

            Dataset Sample:
            {df.head(10).to_string()}

            Dataset Statistics:
            {df.describe().to_string()}

            User Question:
            {question}

            Answer in simple words.
            """

            with st.spinner("AI is analyzing your data..."):

                response = client.chat.completions.create(
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    model="llama-3.1-8b-instant"
                )

                answer = response.choices[0].message.content

                st.subheader("AI Answer")

                st.write(answer)

                st.success("Analysis completed")