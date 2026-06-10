# Soil Fertility Prediction System

A comprehensive data pipeline and machine learning system that predicts soil fertility levels based on primary macronutrients: Nitrogen (N), Phosphorus (P), and Potassium (K). The system employs a modern, cloud-native architecture with enterprise data engineering (dbt), cloud-based data warehousing (Snowflake), and predictive analytics (Random Forest Classifier).

## Why This System?

- **Enterprise-Grade Pipeline:** Production-ready architecture combining dbt, Snowflake, and scikit-learn
- **Data Quality Assurance:** Automated validation with dbt staging models ensuring data integrity across the pipeline
- **Accurate Predictions:** Random Forest model with 87.97% accuracy rate
- **Agricultural Optimization:** Real-time soil fertility categorization for optimal fertilizer application and crop yield matching
- **Scalable Architecture:** Cloud-native design handles complex database views and ML training workflows
- **Fast Deployment:** Containerized with Docker for instant deployment across environments
- **Visual Diagnostics:** Generates complete decision tree structures and feature importance charts to explain model decisions

---

## Key Results & Performance

The system demonstrates strong predictive accuracy and robust model performance:

```
════════════════════════════════════════════════════════════════
                    MODEL PERFORMANCE SUMMARY
════════════════════════════════════════════════════════════════

● Random Forest Accuracy Rate:      87.97%
● Target Classes:                   3 fertility levels (0, 1, 2)
● Feature Count:                    3 input features (N, P, K)
● Training Samples:                 ~590 records (67% of dataset)
● Test Set Size:                    ~290 records (33% holdout)

FEATURE IMPORTANCE
─────────────────────────────────────────────────────────────────
  Input Features (3):   Nitrogen (N), Phosphorus (P), Potassium (K)
  Visual Diagnostics:   Generates feature importances and complete
                        decision tree structure plots (Tree #1 in Forest)
─────────────────────────────────────────────────────────────────

PREDICTION ACCURACY
─────────────────────────────────────────────────────────────────
  Method:  Random Forest Classifier (100 estimators)
  Split:   67/33 train-test split (random_state=42)
  Application: Soil fertility categorization for agricultural
               planning, crop matching, and fertilizer optimization
─────────────────────────────────────────────────────────────────

PIPELINE EXECUTION TIME
─────────────────────────────────────────────────────────────────
  Data Retrieval:     < 2 seconds (from Snowflake)
  dbt Transformation: 5-15 seconds
  Model Training:     3-5 seconds (Random Forest)
  Total Pipeline:     ~20 seconds
════════════════════════════════════════════════════════════════
```

---

## System Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│         SOIL FERTILITY PREDICTION SYSTEM                     │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  DATA WAREHOUSE LAYER (Snowflake)                            │
│  ┌──────────────────────────────────────────────────┐        │
│  │  fertile_table (Raw Soil Data)                   │        │
│  │  - Nitrogen (N) levels                           │        │
│  │  - Phosphorus (P) levels                         │        │
│  │  - Potassium (K) levels                          │        │
│  │  - Output class (Target Soil Fertility)          │        │
│  └──────────────────────────────────────────────────┘        │
│                        ↓                                     │
│  TRANSFORMATION LAYER (dbt)                                  │
│  ┌──────────────────────────────────────────────────┐        │
│  │  stg_data (Staging Layer)                        │        │
│  │  - Type casting (N, P, K to FLOAT, OUTPUT to INT)│        │
│  │  - Null value filtering and data cleaning        │        │
│  │  - Data validation via source schema tests       │        │
│  └──────────────────────────────────────────────────┘        │
│                        ↓                                     │
│  ML EXECUTION LAYER (Python)                                 │
│  ┌────────────────────────────────────────────────┐          │
│  │ snowflake_info.py     │  prediction.py         │          │
│  │ ┌────────────────┐    │ ┌────────────────────┐ │          │
│  │ │ Data Fetch     │→   │→│ Feature Selection  │ │          │
│  │ │ from Snowflake │    │ │ (N, P, K)          │ │          │
│  │ └────────────────┘    │ └────────────────────┘ │          │
│  │                       │          ↓             │          │
│  │                       │ ┌────────────────────┐ │          │
│  │                       │→│ Train-Test Split   │ │          │
│  │                       │ │ (67/33 Split)      │ │          │
│  │                       │ └────────────────────┘ │          │
│  │                       │          ↓             │          │
│  │                       │ ┌────────────────────┐ │          │
│  │                       │→│ Random Forest      │ │          │
│  │                       │ │ Classifier (n=100) │ │          │
│  │                       │ └────────────────────┘ │          │
│  │                       │          ↓             │          │
│  │                       │ ┌────────────────────┐ │          │
│  │                       │→│ plot.py Plots      │ │          │
│  │                       │ │ (Tree & Importance)│ │          │
│  │                       │ └────────────────────┘ │          │
│  └────────────────────────────────────────────────┘          │
│                        ↓                                     │
│  OUTPUT LAYER                                                │
│  ┌──────────────────────────────────────────────────┐        │
│  │  Metrics: Accuracy Rate                          │        │
│  │  Tree Visualization: tree_structure.png          │        │
│  │  Importance Plot: importances.png                │        │
│  └──────────────────────────────────────────────────┘        │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

---

## System Architecture

### Tech Stack Overview

| Layer                       | Technology                    | Purpose                                         |
| --------------------------- | ----------------------------- | ----------------------------------------------- |
| **Runtime Environment**     | Python 3.11                   | Core application language                       |
| **Machine Learning**        | scikit-learn                  | Model training, evaluation, and feature importances |
| **Data Transformation**     | dbt (Data Build Tool) v1.11.11| SQL-based data pipeline orchestration           |
| **Data Warehouse**          | Snowflake                     | Cloud-based data storage and querying           |
| **Data Connection**         | snowflake-connector-python    | Python SDK for Snowflake connectivity           |
| **Visualization**           | Matplotlib                    | Decision tree and feature importance plotting   |
| **Containerization**        | Docker                        | Application packaging and deployment            |
| **Dependencies Management** | pip / requirements.txt        | Python package versioning                       |

### Core Components

**1. Data Layer (Snowflake)**

- **Raw Data Source**: The `soil_fertile` schema contains `fertile_table`, which holds raw observations of Nitrogen (N), Phosphorus (P), and Potassium (K) levels along with the target soil fertility class (`OUTPUT`).
- **Staging Schema**: Cleaned, cast, and filtered data via the dbt model `stg_data`.
- **Warehouse**: Snowflake database configured for fertilization analytics queries.

**2. Transformation Layer (dbt)**

- **Staging Model** (`stg_data.sql`): Transforms raw records into ML-ready features.
  - Casts `N`, `P`, and `K` as `FLOAT`.
  - Casts `OUTPUT` as `INT`.
  - Filters out rows containing NULL values to ensure clean training data.
- **Source Configuration** (`src_sources.yml`):
  - Defines the `soil_fertile` source and the `fertile_table` reference in the raw schema.

**3. ML Execution Layer (Python)**

The `model` folder contains the specialized machine learning scripts:

- **`snowflake_info.py`** - Data Connection Module
  - Establishes a secure connection to Snowflake using credentials from `model/.env`.
  - Executes SQL queries to retrieve staged data from `staging.stg_data`.
  - Returns a pandas DataFrame using `fetch_pandas_all()`.
- **`prediction.py`** - Main ML Pipeline & Training
  - Loads data from Snowflake via `snowflake_info.py`.
  - Splits data into features `X` (`N`, `P`, `K`) and target `y` (`OUTPUT`).
  - Performs a train-test split (67% train, 33% test) with a fixed random seed (42).
  - Trains a `RandomForestClassifier` with 100 decision tree estimators.
  - Evaluates and prints model accuracy (87.97%).
- **`plot.py`** - Visualization Module
  - Defines functions to generate visual insights from the trained Random Forest model.
  - `plot_forrest(y, clf, features)`: Plots the first decision tree in the forest up to depth 4, saving it as `tree_structure.png` (high resolution, 400 DPI).
  - `plot_feature_importance(clf, features)`: Computes and plots relative nutrient importances for model predictions, saving it as `importances.png`.

**4. Deployment Layer**

- **Docker Container**: Encapsulates the entire application stack.
  - Python 3.11 environment.
  - All dependencies installed (dbt-core, scikit-learn, snowflake-connector-python).
  - Copies project files.
  - Execution: `CMD ["python", "model/prediction.py"]` runs the complete machine learning prediction.

### Integration Flow

```
Snowflake (Raw Schema: fertile_table)
        ↓
dbt Transform (stg_data.sql)
        ↓
Snowflake (Staging Schema: stg_data)
        ↓
snowflake_info.py (Python Retrieval)
        ↓
prediction.py (ML Training & Random Forest Fitting)
        ↓
plot.py (Visualization & Plot Generation)
        ↓
Output: Accuracy Rate + Decision Tree + Feature Importances
```

---

## Operational Flow

### Step-by-Step Lifecycle

**Phase 1: Data Preparation**

1. Raw soil data is stored in Snowflake's `raw.fertile_table`.
2. Trigger the `dbt run` command to execute the transformation pipeline.
3. dbt executes `stg_data.sql` which:
   - Reads from raw source `soil_fertile.fertile_table`.
   - Casts columns to their respective types (`N::FLOAT`, `P::FLOAT`, `K::FLOAT`, `OUTPUT::INT`).
   - Filters out rows containing NULL values.
   - Staged view is created in the `staging` schema.

**Phase 2: Model Training & Evaluation**

1. User runs `python model/prediction.py`.
2. Execution sequence:
   - `snowflake_info.py` loads credentials from the `model/.env` file.
   - Establishes secure Snowflake connection.
   - Executes SQL: `SELECT * FROM staging.stg_data`.
   - Retrieves all staged records as a pandas DataFrame.
3. Feature Selection:
   - Input features `X`: Nitrogen (`N`), Phosphorus (`P`), Potassium (`K`).
   - Target variable `y`: Soil fertility category (`OUTPUT`).
4. Train-Test Split:
   - Splits dataset into 67% training and 33% testing datasets using `train_test_split(random_state=42)`.
5. Model Training:
   - Fits a `RandomForestClassifier` with 100 decision trees on training features.
6. Evaluation:
   - Generates predictions on test set.
   - Calculates and prints the classification accuracy rate (87.97%).

**Phase 3: Visualization (Optional / Configurable)**

1. Call functions in `plot.py` to output diagnostic charts:
   - `tree_structure.png` (displays tree architecture).
   - `importances.png` (displays importance scores for nutrients).

### User Journey

```
dbt Transform → ML Data Retrieval → Random Forest Training → Diagnostic Plots & Evaluation
```

---

## How to Run (Local Setup)

### Prerequisites

- **Python**: 3.11 or higher
- **Git**: For cloning the repository
- **Docker**: (Optional) For containerized execution
- **Snowflake Account**: Active account with warehouse and database configured

### Installation Steps

**Step 1: Clone Repository**

```bash
git clone <repository-url>
cd soil_fertile_predicition
```

**Step 2: Create Python Virtual Environment**

```bash
python3.11 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

**Step 3: Install Dependencies**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Step 4: Create Environment File**

Create a `.env` file in the `model/` directory:

```bash
# model/.env - Snowflake Configuration
# Copy this and fill in your actual Snowflake credentials

SNOWFLAKE_USER=your_snowflake_username
SNOWFLAKE_PASSWORD=your_snowflake_password
SNOWFLAKE_ACCOUNT=your_account_identifier
SNOWFLAKE_WAREHOUSE=your_warehouse_name
SNOWFLAKE_DATABASE=your_database_name
SNOWFLAKE_SCHEMA=staging
```

**Example .env file (with placeholder values):**

```
SNOWFLAKE_USER=data_engineer
SNOWFLAKE_PASSWORD=SecurePassword123!
SNOWFLAKE_ACCOUNT=xy12345.ap-southeast-7.aws
SNOWFLAKE_WAREHOUSE=analytics_wh
SNOWFLAKE_DATABASE=fertilization_db
SNOWFLAKE_SCHEMA=staging
```

### Running the Project

**Option A: Complete Pipeline (dbt + ML)**

```bash
# Step 1: Run dbt transformation pipeline
cd dbt_fertile
dbt run --target dev          # Executes dbt models
dbt test --target dev         # Validates data quality
cd ../

# Step 2: Execute ML model training and evaluation
# Make sure model/.env is populated
python model/prediction.py
```

**Option B: Model Prediction & Evaluation Only (Data Already Staged)**

```bash
python model/prediction.py
```

**Expected Output:**

```
accuracy rate : 87.97%
```

**Option C: Docker Containerized Execution**

```bash
# Build Docker image
docker build -t soil_fertility_prediction:latest .

# Run container (providing environment variables at runtime)
docker run -it \
  -e SNOWFLAKE_USER="your_username" \
  -e SNOWFLAKE_PASSWORD="your_password" \
  -e SNOWFLAKE_ACCOUNT="your_account" \
  -e SNOWFLAKE_WAREHOUSE="your_warehouse" \
  -e SNOWFLAKE_DATABASE="your_database" \
  -e SNOWFLAKE_SCHEMA="staging" \
  soil_fertility_prediction:latest
```

### Verification

After running the pipeline, verify successful execution:

1. Check console output for Accuracy Rate (should be ~87.97%)
2. Locate `tree_structure.png` and `importances.png` in the directory root (or the directory where the prediction script was executed)
3. Verify no errors in dbt logs directory

### Troubleshooting

| Issue                                              | Solution                                                      |
| -------------------------------------------------- | ------------------------------------------------------------- |
| `ModuleNotFoundError: No module named 'snowflake'` | Run `pip install -r requirements.txt`                         |
| Snowflake connection timeout                       | Verify `model/.env` credentials and Snowflake account status  |
| `dbt run` fails with "source not found"            | Ensure raw data table exists in Snowflake's raw schema        |
| Missing `tree_structure.png`                       | Check file write permissions in execution directory           |
| Empty DataFrame returned from Snowflake            | Ensure dbt transformation completed successfully              |

---

## Project Structure

```
soil_fertile_predicition/
├── Dockerfile                    # Container configuration
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── importances.png               # Generated feature importances plot
├── tree_structure.png            # Generated decision tree structure plot
├── dbt_fertile/                  # dbt data transformation project
│   ├── dbt_project.yml          # dbt project configuration
│   ├── profiles.yml             # Snowflake connection profiles (contains local credential setup)
│   ├── models/
│   │   └── staging/
│   │       ├── stg_data.sql     # Data transformation SQL
│   │       └── src_sources.yml  # Source references
│   ├── macros/                  # Custom dbt macros
│   └── logs/                    # dbt execution logs
└── model/                        # Machine learning code
    ├── .env                     # Local credentials (git-ignored)
    ├── prediction.py            # Main model training & evaluation
    ├── snowflake_info.py        # Snowflake data connection module
    └── plot.py                  # Decision tree and feature importance plotting
```

---

## Model Scripts Reference

### `prediction.py` - Main ML Pipeline

**Purpose**: Trains and evaluates the Random Forest predictive model
**Inputs**: Data retrieved from Snowflake staging schema
**Outputs**: Accuracy Score printed to console
**Key Process**:

1. Fetches features `N`, `P`, `K` and target `OUTPUT` from Snowflake staging schema
2. Splits data 67/33 (random state 42)
3. Trains a `RandomForestClassifier` (100 estimators)
4. Predicts soil fertility classes on the test set
5. Prints classification accuracy

### `snowflake_info.py` - Data Connection

**Purpose**: Manages Snowflake authentication and data retrieval
**Uses**: Environment variables from `model/.env`
**Exports**: Pandas DataFrame `df` for use in the prediction script
**Key Process**:

1. Loads credentials from `model/.env`
2. Establishes Snowflake connector
3. Executes query from staging schema (`SELECT * FROM staging.stg_data`)
4. Returns clean DataFrame

### `plot.py` - Visual Diagnostics

**Purpose**: Generates visualizations to explain model structure and feature behaviors
**Key Process**:

1. `plot_forrest(y, clf, features)`: Generates and saves a high-quality visualization of the first tree inside the random forest (`tree_structure.png`).
2. `plot_feature_importance(clf, features)`: Generates and saves a bar chart of the relative nutrient importances for predictions (`importances.png`).

---

## Key Features & Capabilities

- **Nutrient-Based Prediction**: Classifies soil fertility using Nitrogen (N), Phosphorus (P), and Potassium (K) values.
- **Random Forest Classification**: Achieves 87.97% accuracy on test data.
- **Automated Data Pipeline**: dbt orchestrates and materializes staging views.
- **Enterprise Data Warehouse**: Uses Snowflake for scalable, cloud-native querying.
- **Visual Diagnostics**: Exports complete decision tree structures and feature importances to interpret model behavior.
- **Containerized Deployment**: Ready-to-go Docker configuration for production staging.

---

## Next Steps for Enhancement

- Implement advanced classification models (e.g., XGBoost, LightGBM) for comparison
- Set up hyperparameter tuning (e.g., GridSearch) to optimize Random Forest performance
- Transition profiles.yml configuration to completely environment-driven variables
- Create automated dashboards/web interface for real-time nutrient input and fertility prediction
- Add unit tests for ML training pipeline and validation checks
- Deploy the model predictions as a REST API endpoint
- Incorporate secondary soil parameters (e.g., pH, moisture, temperature) to enhance accuracy

---

## Contributing

Please ensure all dbt tests pass and model outputs are validated before submitting changes:

```bash
cd dbt_fertile
dbt test --target dev
cd ../
python model/prediction.py
```
