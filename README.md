# Osamah Al Hatef — Data Science & Analytics Portfolio


M.S. Data Science (University of Michigan). I build end-to-end data projects: warehouse design and SQL analytics, machine-learning pipelines with honest evaluation, and cloud systems on AWS. Every project below runs end to end, and every number in its README is a real output captured in the repo.


---

## 🚀 Projects


### 🐘 PostgreSQL Customer Analytics & dbt Warehouse

Two builds of the same customer warehouse: a **PostgreSQL 16** database (schema design with PKs/FKs/indexes, 241,609 billing rows loaded via Python COPY, native SQL with CTEs and window functions, 7/7 reconciliation checks) and a **dbt + DuckDB** analytics-engineering project (staging → intermediate → marts, 22 data tests, `dbt build` PASS=28). Worst churn segment: month-to-month, 0–6 months at 62.35% vs 3.69% for the safest.

→ [PostgreSQL project](postgres-analytics/post) · [dbt project](dbt-analytics/DB)


### 📈 Power BI Sales & Commissions Dashboard

Star-schema sales and commissions model in Power BI: DAX measures, Power Query, row-level security by store/district, and drill-through from store summary to salesperson detail. 35,157 sale lines across 12 stores and 3 districts; total sales $3,506,472.07, 97.0% of target; 29/29 reconciliation checks pass.

→ [Power BI project](powerbi-sales-commissions)


### 🧾 Vendor Invoice & Payment Reconciliation Audit

Reconciled 909 vendor invoices ($1,447,582) against 897 payments and a contract price list using SQL joins and window functions: 95.5% matched, with a 61-item issue log tying each discrepancy to its invoice and contract clause. Separated $7,545 recoverable from $13,979 owed, with the reconciliation balancing to the cent.

→ [Reconciliation audit project](vendor-reconciliation-audit)


### 🧪 A/B Test Analysis

Designed and analyzed an A/B test on 40,000 visitors: power analysis (6,693 per group), sample ratio mismatch and balance checks, two-proportion z-test and Welch's t-test. The redesigned page lifted conversion 9.94% to 11.65% (+1.70 pp, 95% CI 1.10–2.31, p < 0.001) and revenue per visitor $6.89 to $8.12.

→ [A/B test project](ab-test-analysis)


### 🔮 Time-Series Forecasting

SARIMA forecast on 36 months of monthly sales: stationarity testing (ADF), model selection by AIC (SARIMA(1,1,0)x(0,1,0,12)), and residual checks (Ljung-Box). Holdout MAPE 4.70% vs 12.00% for a seasonal-naive baseline; 2026 H1 forecast $1,109,010 with 95% confidence intervals.

→ [Forecasting project](time-series-forecasting)


### 🧠 Product Cost Assistant: RAG + LLM Agent

RAG assistant over 10 supplier contracts (MiniLM embeddings + FAISS retrieval, recall@3 1.000) with a local LLM (Phi-3-mini) generating cited answers (15/15 grounded), plus an LLM tool-calling agent routing between document search and a SQL cost database (12/12 correct) and decomposing cost variances into price, volume, and surcharge effects. Streamlit UI.

→ [GenAI project](genai-product-cost-assistant)


### 📉 Customer Churn Analytics Pipeline

SQLite ETL + segmentation SQL, Python EDA, and a churn classifier comparison (logistic regression vs random forest, 5-fold cross-validation; logistic regression won, ROC-AUC 0.75, catches 72% of churners). Key finding: 47.8% of customers churn in their first year.

→ [Churn project](customer-churn-analytics/churn-analytics)


### 🛡️ Real-Time Fraud Detection System

100,000 transactions, shared train/serve feature engineering, cost-tuned classification threshold (precision 0.748, recall 0.957 at the chosen threshold; expected cost $3,246 vs $135,549 no-model baseline), a FastAPI prediction service, batch scoring, PSI drift monitoring, and passing tests.

→ [Fraud project](fraud-detection/00)


### 🔥 Deep Learning from Scratch

Perceptron and deep neural networks implemented in pure NumPy — forward/backpropagation, gradient descent, cross-validation, learning curves.

→ [Deep learning project](deep-learning-from-scratch)


### ☁️ Smart Door OTP System

Cloud visitor-registration and OTP validation system on AWS (API Gateway, Lambda, DynamoDB).

→ [Smart Door project](smart-door-otp-system)


### 🤖 Coffee Chatbot (Live Demo)

Conversational ordering assistant built with AWS Lex, Lambda, DynamoDB, and API Gateway.

[Live demo](http://coffee-chatbot-osamah.s3-website-us-east-1.amazonaws.com/) · [Code](coffee-chatbot-aws)


### 📊 Polynomial Regression

Regression modeling with ridge regularization, cross-validation, and hyperparameter tuning by RMSE.

→ [Polynomial regression project](polynomial-regression)

---

## 🛠 Technical Skills

- **Languages:** Python, SQL, R, Java, C++, Excel

- **Data & ML:** pandas, NumPy, SciPy, scikit-learn, TensorFlow/Keras, PySpark, Hadoop, ETL pipelines, PostgreSQL, dbt, feature engineering, predictive modeling, hypothesis testing, cross-validation, A/B testing, experiment design, time-series forecasting (SARIMA), RAG, LLM evaluation, FAISS, statsmodels

- **BI & Visualization:** Power BI (DAX, Power Query, RLS), Tableau, dashboard development, KPI reporting, Matplotlib, Seaborn

- **Cloud & Tools:** AWS (Lambda, API Gateway, DynamoDB, S3, Lex, SNS/SES), REST APIs, FastAPI, SQLite, Git/GitHub

---

## 📫 Contact

LinkedIn: [linkedin.com/in/osamahds](https://www.linkedin.com/in/osamahds) · Dearborn, MI
