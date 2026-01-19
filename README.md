# SkyFare | Premium Flight Fare Prediction & Analysis ✈️

SkyFare is a high-performance, end-to-end Machine Learning solution designed to solve the complexity of domestic flight pricing in India. By combining a robust **Random Forest Regressor** with a premium **Streamlit** interface, SkyFare provides travelers, product managers, and analysts with a scientific way to navigate the volatile aviation market. The goal is simple: make airfare intelligence understandable for everyone—from first-time flyers to revenue-ops teams.

---

## Slide Index
1. [Slide 1 - Executive Snapshot](#slide-1---executive-snapshot)
2. [Slide 2 - Problem Landscape](#slide-2---problem-landscape)
3. [Slide 3 - Objectives](#slide-3---objectives)
4. [Slide 4 - Scope & Constraints](#slide-4---scope--constraints)
5. [Slide 5 - Proposed Solution Overview](#slide-5---proposed-solution-overview)
6. [Slide 6 - Technology Stack](#slide-6---technology-stack)
7. [Slide 7 - Literature Review & References](#slide-7---literature-review--references)
8. [Slide 8 - Data Sources](#slide-8---data-sources)
9. [Slide 9 - Dataset at a Glance](#slide-9---dataset-at-a-glance)
10. [Slide 10 - Data Pre-processing Pipeline](#slide-10---data-pre-processing-pipeline)
11. [Slide 11 - EDA: Data Overview](#slide-11---eda-data-overview)
12. [Slide 12 - EDA: Target Analysis](#slide-12---eda-target-analysis)
13. [Slide 13 - EDA: Feature Relationships](#slide-13---eda-feature-relationships)
14. [Slide 14 - EDA: Key Insights](#slide-14---eda-key-insights)
15. [Slide 15 - Methodology & Workflow](#slide-15---methodology--workflow)
16. [Slide 16 - Model Building & Algorithms](#slide-16---model-building--algorithms)
17. [Slide 17 - Training & Evaluation](#slide-17---training--evaluation)
18. [Slide 18 - Streamlit Experience](#slide-18---streamlit-experience)
19. [Slide 19 - Getting Started](#slide-19---getting-started)
20. [Slide 20 - Roadmap & Next Steps](#slide-20---roadmap--next-steps)
21. [Slide 21 - Troubleshooting & FAQ](#slide-21---troubleshooting--faq)
22. [Slide 22 - Credits](#slide-22---credits)

---

## Slide 1 - Executive Snapshot
- **Application Name:** SkyFare Intelligent Fare Predictor  
- **Domain:** Aviation & Travel Logistics  
- **Model Core:** RandomForestRegressor (100 trees, depth 20)  
- **Accuracy:** R² ≈ 0.81 on unseen data  
- **Frontend:** Streamlit with a glassmorphism-inspired UI  
- **Artifacts:** `models/flight_fare.pkl`, `models/feature_columns.pkl`, `models/flight_delay.pkl`  
- **Key Takeaway:** Type in journey details and receive an estimated fare plus supporting insights in seconds.

---

## Slide 2 - Problem Landscape
- Domestic flight fares in India change multiple times per day due to inventory, demand spikes, seasonal travel, and airline promotions.
- Travelers and corporate desks rely on OTAs to see the *current* price but rarely understand whether it is high or low compared to historical norms.
- Manual monitoring (refreshing pages, making spreadsheets, reading blog tips) wastes time and often leads to missed deals.
- A data-driven guide that explains both *what* the fare could be and *why* it behaves that way is missing from day-to-day workflows.

---

## Slide 3 - Objectives
1. **Predict with confidence:** Train a regression model that handles noisy categorical and temporal data.
2. **Explain drivers:** Highlight which features (stops, carrier, journey date) push fares up or down.
3. **Simplify exploration:** Offer interactive charts so users can inspect data without coding.
4. **Stay modular:** Keep preprocessing, training, and inference split into reusable scripts inside `src/`.
5. **Feel premium:** Deliver the science through an intuitive Streamlit UI so anyone can operate the model.

---

## Slide 4 - Scope & Constraints
- **Geography:** Domestic Indian routes touching Delhi, Mumbai, Bengaluru, Chennai, Kolkata, Kochi, Hyderabad, or New Delhi.
- **Timeline:** 2019 flight season (captures pre-pandemic demand swings).
- **Primary users:** Budget travelers, corporate travel desks, analysts, ML learners.
- **Out-of-scope for now:** International itineraries, live web scraping, ancillary fees, oil-price modeling.

---

## Slide 5 - Proposed Solution Overview
- Curated CSVs feed into `src/preprocessing.py` for cleaning and feature engineering.
- `src/train.py` trains Random Forest models and stores artifacts in `models/`.
- `src/predict.py` reloads the pickled estimators safely.
- `app/main.py` (Streamlit) becomes the interactive face: dashboards, fare forms, and EDA charts.
- The feature contract (`feature_columns.pkl`) guarantees that training and prediction align perfectly.

---

## Slide 6 - Technology Stack
- **Language:** Python 3.13  
- **Data Wrangling:** Pandas, NumPy  
- **Modeling:** Scikit-Learn (Random Forest, train/test split, metrics)  
- **Visualization:** Plotly (box plots, heatmaps, trend lines)  
- **UI Layer:** Streamlit with custom CSS for glassmorphism feel  
- **Serialization:** Pickle / joblib for models and feature lists  
- **Optional Extras:** Matplotlib, Seaborn inside notebooks for deeper analysis

---

## Slide 7 - Literature Review & References
### Existing System
- OTAs (MakeMyTrip, Cleartrip, Expedia) show current fares but seldom justify them.
- Travelers must guess whether to buy now or later, leading to inconsistent budgeting.

### Research Highlights
1. **Etzioni et al., KDD 2003:** Demonstrated that machine learning can alert travelers about future price drops (“To Buy or Not to Buy”).
2. **Talluri & van Ryzin, 2004:** Explained how airlines combine demand forecasting with inventory control in revenue management systems.
3. **Vulcano et al., Ops Research 2010:** Modeled passenger buy-up behavior, showing the need for algorithms that capture non-linear interactions.

### References
- Etzioni, Tuchinda, Knoblock, Yates. *To Buy or Not to Buy: Price Prediction for Airline Tickets* (KDD 2003).  
- Talluri, van Ryzin. *The Theory and Practice of Revenue Management* (Springer, 2004).  
- Vulcano, van Ryzin, Chaar. *Optimal Dynamic Pricing of Airline Seat Inventories with Passenger Buy-up* (Operations Research, 2010).

---

## Slide 8 - Data Sources
- **Fare Data:** 10,683 labeled domestic bookings covering 11 airlines (mix of low-cost and full-service carriers).
- **Test Split:** 2,673 unlabeled rows mirroring the same feature space for offline evaluation.
- **Delay Data:** `delay_train.csv` / `delay_test.csv` replicate the fare structure and add `dummy_delay` labels to estimate expected lateness.
- **Collection Method:** Cleaned exports from public OTA listings; no PII retained.

---

## Slide 9 - Dataset at a Glance
| File | Rows | Columns | Notes |
| --- | --- | --- | --- |
| `data/train.csv` | 10,683 | 27 | Includes `Price` plus engineered categorical and temporal features. |
| `data/test.csv` | 2,673 | 26 | Same features minus `Price`; used for inference checks. |
| `data/delay_train.csv` | 10,683 | 28 | Adds `dummy_delay` target for delay predictions. |
| `data/delay_test.csv` | 2,673 | 27 | Delay inference split. |

**Key feature groups**
- Temporal: `Journey_Date`, `Journey_Month`, `Departure_Hour`, `Arrival_Hour`
- Duration: `Duration_Hour`, `Duration_Minute`
- Travel pattern: `Total_Stops`
- Categorical: `Airline_*`, `Source_*`, `Destination_*`

---

## Slide 10 - Data Pre-processing Pipeline
1. **Clean:** Drop NaNs, remove `Trujet` entries (not present in evaluation data), prune unused columns (`Route`, `Additional_Info`).
2. **Parse dates/times:** Convert `Date_of_Journey`, `Dep_Time`, `Arrival_Time` to numerical day/month and hour signals.
3. **Normalize duration:** Convert strings like `2h 50m` into hour/minute integers for clarity.
4. **Encode stops:** Map `non-stop` → 0 … `4 stops` → 4 to capture layover count.
5. **One-hot encode:** Apply `pd.get_dummies(..., drop_first=True)` for airline, source, destination; persist the final order.
6. **Cap outliers:** Limit fares above the 99th percentile (~₹50k) to prevent skew.
7. **Save contract:** Store the ordered feature list in `feature_columns.pkl` for safe inference.

---

## Slide 11 - EDA: Data Overview
- 11 airlines with balanced representation of low-cost carriers (IndiGo, SpiceJet, GoAir) and premium airlines (Jet Airways, Vistara).
- 5 source cities × 6 destination cities → 25+ OD pairs.
- ~60% non-stop journeys, ~30% one-stop, rest multi-stop or niche routes.
- Delay dataset mirrors the same structure, enabling punctuality experiments.

---

## Slide 12 - EDA: Target Analysis
- **Distribution:** Prices mainly fall between ₹4k and ₹12k with a right-skewed tail (last-minute or business class tickets).
- **Seasonality:** Peaks in March (financial-year travel) and May/June (summer vacations); trough in August (monsoon lull).
- **Stop effect:** Each additional stop increases median fare ~35–40% despite longer travel time.
- **Carrier tiers:** Jet Airways Business and Vistara Premium Economy occupy higher quartiles than LCCs.

---

## Slide 13 - EDA: Feature Relationships
- **Stops vs Duration:** Strong positive correlation (~0.72) confirms layovers inflate total travel time and cost.
- **Temporal signals:** `Journey_Date` captures payday spikes (1st/30th) and weekend demand; `Journey_Month` reflects festival seasons.
- **Delay feature:** `dummy_delay` ranges from ~0.6 hours (IndiGo) to ~4 hours (premium carriers), offering a second dimension for decision-making.

---

## Slide 14 - EDA: Key Insights
- Jet Airways historically sets the premium ceiling, influencing other carriers on overlapping routes.
- Non-stop flights anchor the lower fare band; once stops appear, fares and frustrations climb quickly.
- Booking mid-month or during low seasons (Aug–Sep) can save ₹1k–₹1.5k on average.
- Top predictive features (`Total_Stops`, `Journey_Date`, `Airline_*`) guided the Random Forest design.

---

## Slide 15 - Methodology & Workflow
SkyFare follows a modular pipeline so each block can evolve independently:
1. `/data` – CSV source of truth  
2. `/src/preprocessing.py` – Cleaning and feature engineering  
3. `/src/train.py` – Model training + artifact export  
4. `/src/predict.py` – Safe model loader for inference  
5. `/app/main.py` – Streamlit dashboard and predictor

```mermaid
graph LR
    User[User Input] -->|Form Data| UI[Streamlit UI]
    UI -->|JSON payload| Pre[Preprocessing Module]
    Pre -->|Feature Vector| Model[Random Forest]
    Model -->|Fare Prediction| UI
    UI -->|Visuals & Explanations| User
```

---

## Slide 16 - Model Building & Algorithms
- **Primary algorithm:** RandomForestRegressor for fares and delays (100 estimators, max_depth=20, random_state=42).
- **Why Random Forest?**
  - Handles mixed data types without heavy scaling.
  - Captures non-linear interactions (e.g., airline + stop count + travel month).
  - Provides feature importance for explainability.
  - Bagging stabilizes predictions even when certain routes are noisy or sparse.
- **Supporting experiments:** Multiple Linear Regression and ExtraTreesRegressor appear in notebooks for benchmarking.

---

## Slide 17 - Training & Evaluation
1. **Input prep:** `src/train.py` reads `data/train.csv`, separates `Price`, keeps only numeric columns.
2. **Split:** `train_test_split(test_size=0.2, random_state=42)` ensures an 80/20 partition with shuffled rows.
3. **Fit:** Train Random Forest on `X_train`, `y_train`.
4. **Evaluate:** Report R² on train (~0.92) and test (~0.81); notebooks also log MAE/MSE.
5. **Artifacts:** Save `flight_fare.pkl`, `feature_columns.pkl`, and optional `flight_delay.pkl`.
6. **Versioning:** Because artifacts are deterministic outputs, they can be checksummed and tracked in CI/CD.

---

## Slide 18 - Streamlit Experience
- **Dashboard tab:** KPIs (records, airlines, model R²) plus onboarding text and hero image.
- **Fare Prediction tab:** Form fields for airline, route, journey date, departure time, stops, duration. The app reconstructs the feature vector and returns the estimated fare (₹) instantly.
- **Insights & EDA tab:** Plotly box plots, heatmaps, and line charts that retell the story discovered during analysis.
- **Design:** Custom CSS adds gradients, glass panels, and button styling for a premium feel.

---

## Slide 19 - Getting Started
### Prerequisites
- Python 3.10+
- pip (or conda/poetry)
- Optional virtual environment

### Setup & Install
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### Retrain Model (optional)
```bash
python src/train.py
```

### Launch Streamlit App
```bash
streamlit run app/main.py
```

### Programmatic Use
```python
from src.predict import load_predictor
import pandas as pd

predictor = load_predictor()
sample = pd.read_csv("data/train.csv").drop(columns=["Price"]).head(1)
fare = predictor.predict(sample)
print(f"Estimated fare: ₹{fare[0]:.2f}")
```

---

## Slide 20 - Roadmap & Next Steps
- **Live fare ingestion:** Connect to real-time APIs to keep the training set fresh.
- **Explainability widgets:** Surface SHAP or natural-language insights alongside predictions.
- **Delay insights in UI:** Pair fare and delay predictions for a full “price + reliability” story.
- **Automation:** Add CI/CD pipelines for linting, training, evaluation, and artifact promotion.
- **Data refresh scripts:** Schedule ETL jobs to ingest new seasons automatically.

---

## Slide 21 - Troubleshooting & FAQ
- **Model file missing?** Re-run `python src/train.py` to regenerate `flight_fare.pkl` and `feature_columns.pkl`.
- **Prediction crashes due to columns?** Ensure inputs follow `feature_columns.pkl`; the easiest path is to reuse `src/preprocessing.py`.
- **Streamlit import error?** Check that `/src` is appended to `sys.path` inside `app/main.py`, especially if directories were moved.
- **Strange predictions after data update?** Re-run preprocessing so categorical encodings match, then retrain and redeploy.
- **Need delay predictions?** Load `models/flight_delay.pkl` with the same helper and supply the delay feature set.

---

## Slide 22 - Credits
- Built for the **SkyFare Project Upgrade | 2026** initiative.
- Dataset derived from public Indian domestic fare listings (2019).
- Powered by open-source tools: Streamlit, Plotly, Pandas, NumPy, Scikit-Learn.
- Research inspiration: Etzioni et al. (2003), Talluri & van Ryzin (2004), Vulcano et al. (2010).

Enjoy flying smarter with data! ✈️
