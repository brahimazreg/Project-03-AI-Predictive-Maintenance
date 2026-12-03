# Exploratory Data Analysis – Predictive Maintenance

## 1. Dataset Overview
- Dataset: UCI AI4I 2020 Predictive Maintenance Dataset
- Total records: 10,000
- Total columns: 14
- Missing values: None
- Duplicate rows: None

## 2. Machine Failure Distribution
- Normal machines: 9,661 (96.61%)
- Failed machines: 339 (3.39%)

The dataset is highly imbalanced, with significantly fewer machine failures than normal operating records.

## 3. Sensor Analysis

Compared sensor distributions between normal machines and machines with failures using boxplots.

The following variables showed visual differences between the two groups:
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

These variables may contain useful predictive information for machine failure detection.


## 4. Initial Conclusions
The dataset is suitable for further predictive maintenance investigation.

Special attention will be given to class imbalance during model training and evaluation. Metrics such as precision, recall, F1-score and PR-AUC will be considered alongside accuracy.

## 5. Correlation Analysis

A correlation heatmap was generated to investigate relationships between sensor variables and machine failure.

Key observations:

- Air temperature and process temperature showed a strong positive correlation (0.88).
- Torque and rotational speed showed a strong negative correlation (-0.88).
- Tool wear and machine failure showed a weak positive linear correlation (0.11).

These findings indicate potential relationships and overlapping information between certain sensor variables.

## 6. Machine Type Distribution

The dataset contains three machine categories:

| Machine Type | Count  | Percentage |
|------------- |--------|------------|
| L            | 6,000  | 60.00%     |
| M            | 2,997  | 29.97%     |
| H            | 1,003  | 10.03%     |

Observations:

- L-type machines represent the majority of the dataset.
- M-type machines represent approximately 30%.
- H-type machines represent approximately 10%.

The Type variable is categorical and will require encoding before machine-learning model training. One-hot encoding will be considered.

## 7. Machine Failure Analysis by Type

Failure rates were calculated separately for each machine type.

| Machine Type | Normal | Failed | Failure Rate |
|--------------|--------|--------|--------------|
| H            | 982    | 21     | 2.09%        |
| L            | 5,765  | 235    | 3.92%        |
| M            | 2,914  | 83     | 2.77%        |

Key observations:

- L-type machines have the highest observed failure rate (3.92%).
- M-type machines have a failure rate of 2.77%.
- H-type machines have the lowest observed failure rate (2.09%).

## 8. Failure Mode Analysis

Investigated the five failure-mode indicators in the AI4I 2020 dataset:

TWF: Tool Wear Failure

HDF: Heat Dissipation Failure

PWF: Power Failure

OSF: Overstrain Failure

RNF: Random Failure

8.1 Failure Mode Occurrences
----------------------------

| Failure Mode | Occurrences | Percentage of Dataset |
|--------------|-------------|-----------------------|
| TWF          | 46          | 0.46%                 | 
| HDF          | 115         | 1.15%                 | 
| PWF          | 95          | 0.95%                 | 
| OSF          | 98          | 0.98%                 | 
| RNF          | 19          | 0.19%                 | 


HDF has the highest number of recorded occurrences (115), while RNF has the lowest (19).

## 9 Identify predictive features
Before training a model, we decide which columns it should use to predict machine failure.

columns to keep : 
      - Air temperature [K] 
      - Process temperature [K]
      - Rotational speed [rpm]
      - Torque [Nm]	Keep 
      - Tool wear [min]
      - Type : machine category (L,M,H)	
UDI just an identifier, not a predictive measurement
Product ID	Exclude	Identifier, not a predictive measurement
Machine failure	is a target Target	What we want to predict
TWF, HDF, PWF, OSF, RNF	Exclude	 because they are related to failure

In our project:
- X = five sensor variables + Type :  features
- y = Machine failure: target 

Our machine learning model cannot directly use text categories such as L, M, and H with most standard algorithms. We'll convert them into numerical columns using a technique called One-Hot Encoding.

Before encoding or scaling our features, we need to divide the dataset into two parts:
Training data : 80%  and Testing data : 20%