
# Supply Chain Data Science | Supplier Disruption Prediction

## Overview

This collaborative applied data science project investigates the
prediction of critical supplier delivery disruptions using statistical
analysis, data preparation, feature engineering, and machine learning.

Developed as a final project for Applied Data Science at the
University of South Florida, the project addresses a simulated
business scenario involving Vantry Automotive Components, a
manufacturer operating under a just-in-time inventory system.

The objective is to identify critical supplier orders at risk of
arriving more than five days late, allowing procurement teams to
proactively mitigate potential supply chain disruptions and reduce
the financial impact of production stoppages.

## Business Problem

Vantry Automotive Components operates with approximately five days
of buffer inventory for critical orders. Late deliveries can result
in assembly line stoppages, expedited shipping expenses, and
significant financial penalties.

Approximately 8% of orders in the project dataset are classified
as late, creating a highly imbalanced binary classification problem.

The financial consequences of classification errors are asymmetric:

| Classification Error | Estimated Cost |
| --- | ---: |
| False Positive | $8,000 |
| False Negative | $88,000 |
| False Negative to False Positive Cost Ratio | 11:1 |

The project therefore evaluates models using both statistical
performance and estimated financial impact rather than relying
on classification accuracy alone.

## Project Objectives

- Investigate and resolve data quality problems.
- Evaluate missing-data mechanisms using statistical testing.
- Develop meaningful predictive features.
- Compare multiple supervised machine learning algorithms.
- Optimize model hyperparameters using cross-validation.
- Evaluate classification thresholds based on business costs.
- Assess operational constraints and mitigation capacity.
- Communicate findings to technical and non-technical stakeholders.

## Technologies

| Technology | Application |
| --- | --- |
| Python | Statistical programming and machine learning |
| Pandas | Data manipulation and preparation |
| NumPy | Numerical computation |
| Scikit-Learn | Machine learning, preprocessing, and evaluation |
| SciPy | Statistical analysis and hyperparameter distributions |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Pyampute | Missing-data mechanism assessment |
| Jupyter Notebook | Analytical development and documentation |
| Google Colab | Notebook execution environment |

## Dataset

The project utilizes supplier disruption datasets originally
provided through the ISM 4543 Applied Data Science course.

The data contains variables describing supplier reliability,
financial health, order characteristics, historical disruptions,
transportation conditions, and external supply chain risks.

Three datasets are utilized:

| Dataset | Purpose |
| --- | --- |
| `train.csv` | Model development and cross-validation |
| `test.csv` | Independent model performance evaluation |
| `holdout_features.csv` | Unlabeled holdout observations |

The original dataset source is available at:

[Course Data Repository](https://github.com/prof-tcsmith/4543Fall26-DATA/tree/main/final-project/cases/06-supplier-disruption)

Local CSV files are included in the repository to improve
reproducibility and eliminate reliance on the continued
availability of the original data repository.

## Analytical Workflow

```mermaid
flowchart TD
    A[Business Understanding] --> B[Exploratory Data Analysis]
    B --> C[Data Quality Assessment]
    C --> D[Data Cleaning]
    D --> E[Feature Engineering]
    E --> F[Model Development]
    F --> G[Cross-Validation]
    G --> H[Hyperparameter Optimization]
    H --> I[Threshold Optimization]
    I --> J[Test-Set Evaluation]
    J --> K[Financial and Operational Analysis]
    K --> L[Business Recommendations]
```

## 1. Exploratory Data Analysis and Data Preparation

The data preparation process included a comprehensive assessment
of data quality, variable distributions, class imbalance, and
relationships between predictors.

### Class Distribution

The positive class represents approximately 8% of observations,
requiring evaluation metrics appropriate for imbalanced
classification problems.

Training and testing class distributions were examined to assess
consistency between datasets.

### Missing Data Assessment

Missing values were primarily associated with the `lead_time_days`
variable.

Two complementary approaches were utilized to investigate the
missing-data mechanism:

- Little's Missing Completely at Random (MCAR) test.
- Logistic regression classification of missingness.

| Statistical Assessment | Result |
| --- | ---: |
| Little's MCAR Test p-value | 0.09065 |
| Missingness Classification ROC-AUC | Approximately 0.506 |

Little's test failed to reject the MCAR null hypothesis at the
5% significance level. The missingness classification model also
demonstrated limited ability to predict missing observations.

Together, these findings were consistent with an MCAR mechanism,
although they do not conclusively establish that mechanism.

### Data Quality Improvements

The data preparation process addressed:

- Missing values
- Duplicate records
- Invalid negative order quantities
- Placeholder values
- Outliers and business-rule violations
- Inconsistent categorical values
- Categorical encoding
- Feature distributions
- Potential multicollinearity

Data quality decisions were evaluated in the context of business
requirements rather than relying exclusively on automated
statistical rules.

## 2. Feature Engineering

Feature engineering was performed to improve predictive performance
and represent meaningful relationships within the supply chain data.

Engineered features and transformations incorporated information
relating to:

- Supplier reliability
- Supplier financial health
- Supplier capacity utilization
- Historical disruptions
- Lead times
- External supply chain risks

The final logistic regression model utilized ten selected features.

Feature selection was used to balance predictive performance,
model complexity, and interpretability.

## 3. Machine Learning Models

The project investigated six supervised learning algorithms:

- Logistic Regression
- K-Nearest Neighbors
- Support Vector Machines
- Decision Trees
- Random Forest
- Multilayer Perceptron Neural Networks

Model development incorporated techniques such as:

- Stratified five-fold cross-validation
- Grid search
- Randomized hyperparameter search
- Feature selection
- Standardization
- Missing-value imputation
- Machine learning pipelines
- Out-of-fold probability estimation
- Classification threshold optimization

Average Precision was selected as the primary model comparison
metric because of the substantial class imbalance.

Accuracy alone would be misleading, as an always-negative
classifier could achieve approximately 92% accuracy while failing
to identify any late deliveries.

## 4. Model Comparison

The following results were recorded in the final project notebook.

| Model | Mean CV Average Precision | Standard Deviation |
| --- | ---: | ---: |
| Logistic Regression | **0.5611** | 0.0568 |
| Neural Network (Tuned) | 0.4859 | 0.0213 |
| Random Forest (Tuned) | 0.4696 | 0.0579 |
| K-Nearest Neighbors (k=71) | 0.4604 | 0.0731 |
| Decision Tree (Tuned) | 0.2741 | 0.0553 |

Support Vector Machines were investigated as part of the project
but were not included in the final reported model comparison table.

Logistic regression achieved the highest reported mean
cross-validation Average Precision.

Given the approximately 8% positive class prevalence, its
cross-validation Average Precision was approximately seven times
the expected random-ranking baseline.

The final model was selected based on predictive performance,
estimated financial impact, computational efficiency, and
interpretability.

## 5. Final Model Performance

The final project model card reports the following test-set
performance for logistic regression.

| Evaluation Metric | Result |
| --- | ---: |
| Decision Threshold | 0.52 |
| Accuracy | 81.95% |
| Precision | 26.61% |
| Recall | 73.42% |
| F1-Score | 0.3906 |
| ROC-AUC | 0.8704 |
| Average Precision | 0.6127 |

### Confusion Matrix

| Actual / Predicted | On Time | Late |
| --- | ---: | ---: |
| On Time | 764 | 160 |
| Late | 21 | 58 |

The model correctly identified 58 of the 79 late deliveries
in the cleaned test dataset.

Although overall classification accuracy was lower than the
always-negative baseline, the model identified a substantial
proportion of costly supplier disruptions.

## 6. Financial Impact

Model predictions were evaluated using the business cost function:

Total Cost = (False Positives x $8,000)
           + (False Negatives x $88,000)

| Strategy | Estimated Test-Set Cost |
| --- | ---: |
| No Intervention | $6,952,000 |
| Mitigate Every Order | $7,392,000 |
| Logistic Regression | **$3,128,000** |

### Estimated Financial Benefits

| Metric | Result |
| --- | ---: |
| Test-Set Cost Savings | $3,824,000 |
| Percentage Cost Reduction | 55.01% |
| Annualized Gross Savings | $11,472,000 |
| Assumed Annual Model Operating Cost | $125,000 |
| Projected Annual Net Savings | $11,347,000 |

Annualized estimates extrapolate the four-month test period.

These figures are based on the simulated business scenario and
classification error costs. They do not represent realized
commercial savings or a validated production deployment.

Additional mitigation capacity and outsourcing expenses must be
considered before these estimates can support a deployment decision.

## 7. Operational Considerations

The project also examined the practical limitations of deploying
a predictive classification model within a business environment.

The simulated procurement team can process a maximum of 25
mitigations per month, equivalent to 100 mitigations over the
four-month test period.

The selected model flagged 218 orders, exceeding this capacity.
Its precision of 26.61% also fell below the project's target
of 30%.

Potential approaches to these limitations include:

- Prioritizing orders according to predicted risk.
- Adjusting the classification threshold.
- Evaluating additional mitigation capacity.
- Investigating the cost of outsourced mitigation.
- Monitoring supplier-level prediction patterns.
- Periodically validating and retraining the model.

The project demonstrates why model performance, financial impact,
and operational feasibility must be evaluated together.

## Repository Structure

| File or Directory | Description |
| --- | --- |
| `data/` | CSV datasets used throughout the analysis |
| `requirements.txt` | Required Python dependencies |
| Jupyter Notebook | Complete analytical implementation and documentation |
| Executive Summary | Non-technical communication of business findings |
| `README.md` | Project overview and execution instructions |

## Installation and Execution

### Local Execution

Clone the repository:

```bash
git clone https://github.com/williamfmurphyiii/Supply-Chain-Data-Science.git

cd Supply-Chain-Data-Science
```

Install the required Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Open the project notebook using Jupyter Notebook, JupyterLab,
or another compatible environment such as Visual Studio Code.

Execute the notebook from beginning to end.

### Google Colab

1. Navigate to [Google Colab](https://colab.research.google.com/).
2. Select File > Open Notebook.
3. Select the GitHub tab.
4. Enter the repository URL.
5. Open the project notebook.
6. Execute the environment setup cell.
7. Select Runtime > Run all.

The environment setup cell downloads the repository and installs
the required dependencies when executed in Google Colab.

The notebook uses local CSV files rather than relying on the
original course data repository.

### Reproducibility

Model performance may vary slightly depending on library versions,
randomness, and computational environments.

Some hyperparameter optimization procedures may require
substantial processing time.

## Individual Contributions

This project was developed collaboratively by a five-person team.

My primary responsibilities were data preparation, data quality
assessment, statistical investigation, and logistic regression
model development.

My individual contributions included:

- Conducting exploratory data analysis.
- Evaluating class distributions across datasets.
- Investigating missing-data mechanisms.
- Implementing Little's MCAR test.
- Developing a missingness classification model.
- Identifying and addressing duplicate observations.
- Investigating outliers and business-rule violations.
- Implementing categorical encoding and data transformations.
- Developing the logistic regression classification pipeline.
- Performing feature selection and model evaluation.
- Investigating cost-sensitive classification thresholds.
- Contributing to technical documentation and interpretation
  of analytical findings.

The logistic regression model achieved the highest reported
cross-validation Average Precision among the compared models
and was selected by the team as the final predictive model.

The remaining machine learning models were developed by
the other project team members.

## Skills Demonstrated

### Data Analysis and Statistics

- Exploratory Data Analysis
- Statistical Analysis
- Hypothesis Testing
- Data Cleaning
- Data Validation
- Data Wrangling
- Feature Engineering

### Machine Learning

- Supervised Learning
- Binary Classification
- Predictive Modeling
- Logistic Regression
- Hyperparameter Optimization
- Cross-Validation
- Feature Selection
- Imbalanced Classification
- Model Evaluation

### Business Analytics

- Supply Chain Analytics
- Financial Impact Assessment
- Cost-Benefit Analysis
- Operational Risk Assessment
- Decision Support
- Performance Reporting

### Professional Competencies

- Technical Documentation
- Research
- Teamwork
- Communication
- Problem Solving
- Business Recommendation Development

## Project Limitations

- The project represents a simulated business scenario.
- The selected model exceeds the stated mitigation capacity.
- Precision falls below the project's original target.
- Financial projections depend on assumed classification costs.
- Annualized savings do not fully account for additional
  mitigation and outsourcing expenses.
- Model scores have not been independently validated as
  calibrated probabilities.
- Predictive performance may change as supplier conditions
  and external risks evolve.
- The model has not been deployed or validated in a
  production environment.

## Potential Future Enhancements

- Capacity-constrained threshold optimization.
- Probability calibration.
- Additional supplier risk feature engineering.
- Temporal validation across different operating periods.
- Automated model performance monitoring.
- Integration with procurement decision-support systems.
- Supplier risk visualization dashboards.
- Deployment through a REST API.

## Academic Context

- **Institution:** University of South Florida
- **College:** Muma College of Business
- **Course:** ISM 4543 - Applied Data Science
- **Semester:** Fall 2026
- **Project:** Late Critical Supplier Deliveries
- **Team:** Team 09
