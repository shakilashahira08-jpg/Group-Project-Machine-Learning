# Methodology and Results: Model Development (draft for the report)

*Written by the Machine Learning Engineer. Section numbers, figure numbers and table numbers are placeholders: the Team Leader renumbers them when compiling the final report. Every number below comes from `05_modelling/05_model_training.ipynb` and the CSV files in `05_modelling/results/`.*

---

## 4. Methodology

### 4.1 Problem formulation

The study addresses two supervised learning tasks on the same set of 9,748 truck trips:

1. **Regression:** predict the free fatty acid content of a load, `ffa_pct` (continuous, %).
2. **Binary classification:** predict whether a load is rejected at the mill, `batch_rejected_flag` (1 = rejected, 0 = accepted).

Each task is modelled with two feature sets defined by the Data Engineer. The **pre-trip** set has 34 features known before the truck leaves the block, such as distance, road surface, truck, mill, rainfall and departure time. It supports dispatch planning. The **full** set adds 13 **on-arrival** features, such as mill queue time, travel time and harvest-to-mill hours, and supports assessment at the weighbridge.

### 4.2 Experimental design and leakage prevention

The design follows the shared preprocessing pipeline from Step 4:

* **One train/test split.** The data are split once, 80/20, stratified on `batch_rejected_flag` with a fixed random seed: 7,798 training trips (27 rejected) and 1,950 test trips (7 rejected). The test set is used only once, for the final evaluation in Section 5.
* **Pipelines.** Every model sits inside a scikit-learn `Pipeline` (Pedregosa et al., 2011). A `ColumnTransformer` standardises numeric features, $z = (x-\mu)/\sigma$, and one-hot encodes nominal features. For the SMOTE variants, an imbalanced-learn pipeline (Lemaître et al., 2017) adds SMOTE between preprocessing and the model. Because the scaler, the encoder and SMOTE are fitted inside each cross-validation training fold, no information from validation folds or the test set reaches the model.
* **Excluded variables.** `rejection_pct` is excluded from all features because it is the grading outcome from which the rejection flag is derived. All identifiers are excluded too. An automated assertion checks this before any model is trained.
* **Cross-validation.** Model selection and hyperparameter tuning use the training set only (Kohavi, 1995). Regression uses shuffled 5-fold CV. Classification uses stratified 5-fold CV, so each fold keeps the 0.35% rejection rate, which means about five rejected trips per fold.
* **Model selection rule.** The final model for each task is the one with the best CV score (lowest CV RMSE for FFA, highest CV ROC-AUC for rejection). It is never chosen on the test score.

### 4.3 Algorithms

**Linear Regression (ordinary least squares).** This model is the regression baseline. It assumes $\hat y = \beta_0 + \sum_{j=1}^{p}\beta_j x_j$ and chooses $\boldsymbol\beta$ to minimise the residual sum of squares, which has the closed-form solution $\hat{\boldsymbol\beta} = (\mathbf X^\top \mathbf X)^{-1}\mathbf X^\top \mathbf y$. It has no hyperparameters to tune.

**Logistic Regression.** This model is the classification baseline. It models the probability of rejection with the sigmoid function, $P(y=1\mid\mathbf x) = \sigma(\mathbf w^\top\mathbf x + b) = 1/(1+e^{-(\mathbf w^\top \mathbf x + b)})$. It is fitted by minimising the L2-regularised, class-weighted log-loss
$$\mathcal L = -\sum_{i=1}^{n} w_{y_i}\big[y_i\log \hat p_i + (1-y_i)\log(1-\hat p_i)\big] + \frac{1}{2C}\lVert\mathbf w\rVert^2,$$
where $C$ is the inverse regularisation strength, which is tuned (Hosmer et al., 2013).

**Random Forest.** A random forest is an ensemble of $B$ decision trees (Breiman, 2001). Each tree is grown on a bootstrap sample of the data, and each split considers only a random subset of features (`max_features`), which decorrelates the trees. For regression the forest averages the trees, $\hat y = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf x)$. For classification it averages the trees' class probabilities. Regression trees split to minimise mean squared error, and classification trees split to minimise Gini impurity, $G = 1 - \sum_k p_k^2$.

**XGBoost (extreme gradient boosting).** XGBoost builds trees sequentially, with each new tree $f_t$ fitted to the gradient of the loss with respect to the current prediction (Chen & Guestrin, 2016). The prediction is $\hat y_i = \sum_{t=1}^{T}\eta f_t(\mathbf x_i)$, with learning rate $\eta$. At each round it minimises the regularised objective
$$\mathcal L^{(t)} = \sum_{i} \ell\big(y_i, \hat y_i^{(t-1)} + f_t(\mathbf x_i)\big) + \gamma T_{\text{leaves}} + \tfrac{1}{2}\lambda\lVert\mathbf w\rVert^2,$$
where $T_{\text{leaves}}$ is the number of leaves and $\mathbf w$ the leaf weights. The loss $\ell$ is squared error for FFA and logistic loss for rejection.

**Support Vector Machine (SVM).** Used for classification only, the SVM finds the maximum-margin separating surface in a feature space induced by the radial basis function kernel, $K(\mathbf x, \mathbf x') = \exp(-\gamma\lVert \mathbf x - \mathbf x'\rVert^2)$ (Cortes & Vapnik, 1995). The soft-margin parameter $C$ trades margin width against training errors. $C$ and $\gamma$ are tuned.

### 4.4 Handling class imbalance

Only 0.35% of trips are rejected, an imbalance of about 1:288. Two strategies were tested for every classifier, alone and together:

1. **Cost-sensitive learning.** Errors on each class are weighted by $w_c = \dfrac{n}{k\,n_c}$, where $n$ is the number of samples, $k=2$ the number of classes and $n_c$ the number of samples in class $c$. This is `class_weight="balanced"` in scikit-learn. XGBoost uses the equivalent `scale_pos_weight` $= n_{\text{neg}}/n_{\text{pos}} \approx 288$.
2. **SMOTE** (Chawla et al., 2002). For each minority sample $\mathbf x_i$, SMOTE picks one of its $k=3$ nearest minority neighbours $\mathbf x_{nn}$ and creates a synthetic sample $\mathbf x_{\text{new}} = \mathbf x_i + \lambda(\mathbf x_{nn}-\mathbf x_i)$, with $\lambda \sim U(0,1)$. This continues until both classes are the same size. SMOTE is applied inside the pipeline, so only training folds are oversampled.

Both strategies are part of each classifier's hyperparameter grid (`smote` ∈ {SMOTE, none} × `class_weight` ∈ {None, balanced}), so the grid search itself selects no rebalancing, class weights, SMOTE or both, judged on the same CV folds as every other hyperparameter.

### 4.5 Hyperparameter tuning

Hyperparameters were tuned with `GridSearchCV`, which evaluates every combination in the grid with cross-validation and refits the best one on the whole training set. To keep run time reasonable (about 9 minutes for the whole notebook on a laptop CPU), the grids were centred on values found in a wider preliminary random search (Bergstra & Bengio, 2012). Table 4.1 lists the grids.

**Table 4.1** *Hyperparameter grids (GridSearchCV, 5-fold CV)*

| Task | Model | Grid | Combinations |
|---|---|---|---|
| FFA | Linear Regression | none (closed-form OLS) | 1 |
| FFA | Random Forest | n_estimators {300}; max_depth {8, 12}; min_samples_leaf {10, 20}; max_features {0.33, 0.5} | 8 |
| FFA | XGBoost | n_estimators {400, 600, 800}; learning_rate {0.01, 0.03}; max_depth {3, 4}; colsample_bytree {0.6, 1.0}; subsample {0.8} | 24 |
| Rejection | Logistic Regression | C {0.01, 0.1, 1, 10} × imbalance strategy (4) | 16 |
| Rejection | Random Forest | n_estimators {200}; max_depth {4, 8}; min_samples_leaf {10}; max_features {0.5} × imbalance strategy (4) | 8 |
| Rejection | XGBoost | n_estimators {200, 400}; max_depth {2, 3}; learning_rate {0.05, 0.1}; min_child_weight {10} × imbalance strategy (4, using scale_pos_weight) | 32 |
| Rejection | SVM (RBF) | C {0.1, 1, 10}; gamma {scale, 0.1} × imbalance strategy (4) | 24 |

The pre-trip FFA models reuse the best hyperparameters of the corresponding full-feature model and are refitted on the 34 pre-trip features.

The scoring metric was RMSE for FFA and ROC-AUC for rejection. The selected values are printed in the notebook (Part A and Part B).

### 4.6 Evaluation metrics

**Regression.** With $y_i$ the actual FFA, $\hat y_i$ the predicted FFA and $\bar y$ the mean:

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}\lvert y_i-\hat y_i\rvert,\qquad \text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2},\qquad R^2 = 1-\frac{\sum_i (y_i-\hat y_i)^2}{\sum_i (y_i-\bar y)^2}.$$

MAE and RMSE are in FFA percentage points. RMSE penalises large errors more heavily. $R^2$ is the share of variance in FFA that the model explains.

**Classification.** From the confusion matrix (TP, FP, TN, FN, with "rejected" as the positive class):

$$\text{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN},\quad \text{Precision}=\frac{TP}{TP+FP},\quad \text{Recall}=\frac{TP}{TP+FN},\quad F_1 = 2\cdot\frac{\text{Precision}\cdot\text{Recall}}{\text{Precision}+\text{Recall}}.$$

**ROC-AUC** is the area under the curve of true positive rate against false positive rate across all thresholds. It equals the probability that a randomly chosen rejected trip receives a higher score than a randomly chosen accepted trip, so 0.5 means no discrimination. With only 0.35% positives, accuracy is uninformative: always predicting "accepted" scores 99.6%. The **precision-recall AUC (average precision)** is therefore also reported, because it is more informative than ROC-AUC on highly imbalanced data (Saito & Rehmsmeier, 2015). Its chance level equals the positive rate, 0.0036. The default decision threshold of 0.5 is used.

**Run time.** Training time is the whole GridSearchCV run (every combination × 5 folds, plus the final refit); for Linear Regression and the pre-trip models it is a single fit. Prediction time is for the 1,950 test trips. All times were measured on the same 12-core laptop CPU, with no GPU.

### 4.7 Statistical significance: permutation test

A permutation test checks whether a model has learned real structure or only noise (Ojala & Garriga, 2010). The target is shuffled 100 times, breaking any link between features and target, and the full CV procedure is repeated each time. The p-value is
$$p = \frac{1 + \#\{\text{permuted scores} \ge \text{real score}\}}{1 + 100}.$$
A small p-value (below 0.05) means the model's score is unlikely to arise by chance.

### 4.8 Model explainability

**SHAP** (SHapley Additive exPlanations; Lundberg & Lee, 2017) attributes each prediction to the features through Shapley values from cooperative game theory:
$$\phi_j = \sum_{S\subseteq F\setminus\{j\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!}\Big[f_{S\cup\{j\}}(\mathbf x_{S\cup\{j\}}) - f_S(\mathbf x_S)\Big],$$
so that $\hat y = \phi_0 + \sum_j \phi_j$. TreeExplainer computes exact SHAP values for the tuned XGBoost FFA model on 1,000 test trips.

**Permutation importance** (Breiman, 2001) is the increase in test-set RMSE when one original feature is randomly shuffled. All one-hot columns of a categorical feature are therefore assessed together, and the method works for any model, including the final linear model.

### 4.9 Model export

The selected models are refitted on the full training set and saved with `joblib` as complete pipelines (preprocessing and model together), with a `model_metadata.json` file. The metadata lists the input features in order, their types, valid ranges and categories, the test metrics and the library versions. The System Developer loads these files in the web application.

---

## 5. Results: Model Performance and Comparison

### 5.1 FFA regression

**Table 5.1** *Performance of the FFA regression models (cross-validation on 7,798 training trips; test on 1,950 trips)*

| Model | Feature set | CV RMSE | Test MAE | Test RMSE | Test R² | Train R² | Train time (s) |
|---|---|---|---|---|---|---|---|
| Linear Regression | Full (47) | 0.1501 | 0.1209 | 0.1516 | **0.471** | 0.477 | 0.07 |
| Random Forest | Full (47) | 0.1503 | 0.1217 | 0.1525 | 0.464 | 0.537 | 81.3 |
| XGBoost | Full (47) | **0.1500** | 0.1215 | 0.1523 | 0.466 | 0.492 | 35.9 |
| Linear Regression | Pre-trip (34) | 0.1523 | 0.1231 | 0.1541 | 0.453 | 0.460 | 0.06 |
| Random Forest | Pre-trip (34) | 0.1525 | 0.1229 | 0.1536 | 0.456 | 0.514 | 7.0 |
| XGBoost | Pre-trip (34) | **0.1522** | 0.1230 | 0.1537 | 0.455 | 0.474 | 0.9 |

*Note.* MAE and RMSE are in FFA percentage points. Train time for Random Forest and XGBoost (full) includes the grid search; the pre-trip models reuse those hyperparameters.

The three algorithms perform almost identically (Table 5.1, Figure 5.1). On the full feature set, test R² ranges from 0.464 to 0.471 and RMSE from 0.152 to 0.153 percentage points. XGBoost has the lowest cross-validated RMSE (0.1500) and is selected under the pre-defined rule, but its margin over Linear Regression (0.1501) is negligible, and Linear Regression achieves the best test R² (0.471) at a fraction of the cost (0.07 s against 35.9 s with tuning). The data generator adds random noise to FFA, which limits the achievable R² to about 0.47, so all three models capture almost all of the predictable variation. The flexible models add nothing because the FFA relationships in the data are essentially additive. Random Forest shows mild overfitting (training R² 0.537 against test 0.464), while Linear Regression and XGBoost generalise well.

Using only the 34 pre-trip features lowers test R² by about 0.015 (to 0.453–0.456). FFA can therefore be estimated before a truck is dispatched almost as accurately as on arrival, which is the more useful point for planning.

The residuals of the selected model are centred on zero (mean 0.004, SD 0.152) and show no funnel pattern (Figure 5.2). Predictions are compressed towards the mean (about 2.2–2.8% against actual values of 1.7–3.2%), the expected behaviour when roughly half of the target variance is noise. In the permutation test, none of the 100 shuffled-target runs exceeded R² = 0 (maximum −0.001) against the real CV R² of 0.472, giving p = 0.0099, the smallest value attainable with 100 permutations (Figure 5.5). The FFA model has therefore learned genuine structure.

**Figure 5.1** *Test-set R² of the FFA models by feature set* (`figures/fig_ffa_model_comparison.png`)

**Figure 5.2** *Predicted against actual FFA and residuals against predicted FFA for the selected XGBoost model, test set* (`figures/fig_ffa_pred_vs_actual_residuals.png`)

### 5.2 Rejection classification

**Table 5.2** *Performance of the rejection classifiers (test set: 1,950 trips, 7 rejected; decision threshold 0.5)*

| Model | Imbalance strategy selected | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train time (s) |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | SMOTE | 0.455 | 0.764 | 0.004 | 0.286 | 0.009 | 0.483 | 0.006 | 5.9 |
| Random Forest | SMOTE | 0.508 | 0.866 | 0.000 | 0.000 | 0.000 | 0.378 | 0.003 | 90.4 |
| XGBoost | SMOTE | **0.553** | 0.996 | 0.000 | 0.000 | 0.000 | 0.677 | 0.007 | 28.1 |
| SVM (RBF) | none | 0.514 | 0.996 | 0.000 | 0.000 | 0.000 | 0.645 | 0.006 | 34.0 |
| *Chance level* | - | *0.500* | *0.996\** | - | - | - | *0.500* | *0.004* | - |

*\* Accuracy of always predicting "accepted".*

No classifier separates rejected from accepted loads (Table 5.2). The best cross-validated ROC-AUC of each model lies between 0.455 and 0.553, and the test PR-AUC (0.003–0.007) is indistinguishable from the chance level of 0.0036. Test ROC-AUC varies widely (0.38–0.68) because the test set contains only seven rejected trips, so one or two favourable rankings shift the AUC by 0.1–0.2. The cross-validated and permutation results are the reliable evidence. For the best model, XGBoost, the real CV ROC-AUC (0.553) lies inside the distribution obtained with shuffled labels (mean 0.509, 95th percentile 0.612), giving p = 0.277: performance is not significantly better than chance (Figure 5.5).

The confusion matrices (Figure 5.3) show the two failure modes. Logistic Regression and Random Forest flag 457 and 254 trips respectively and catch at most two of the seven rejections (precision below 0.5%). XGBoost and SVM predict "accepted" for virtually every trip, which yields 99.6% accuracy with zero recall, the accuracy trap that makes accuracy unsuitable for this problem. Training ROC-AUC of 0.996 (XGBoost) and 1.000 (SVM) indicates that the flexible models memorise the 27 rejected training trips rather than learn a transferable pattern.

Within each grid search, SMOTE produced the best CV ROC-AUC for Logistic Regression, Random Forest and XGBoost, while SVM performed best without rebalancing. These differences (at most about 0.06) are smaller than the fold-to-fold standard deviation (about 0.1), so no imbalance strategy created signal that is absent from the data. The result agrees with the dataset documentation: rejections were generated at random and no load exceeds the 4% FFA rejection threshold.

**Figure 5.3** *Confusion matrices of the four rejection classifiers, test set* (`figures/fig_clf_confusion_matrices.png`)

**Figure 5.4** *ROC curves (left) and precision-recall curves (right) of the rejection classifiers, test set* (`figures/fig_clf_roc_pr_curves.png`)

**Figure 5.5** *Permutation tests: distribution of cross-validated scores with shuffled targets against the real score, for the FFA model (left) and the rejection model (right)* (`figures/fig_permutation_tests.png`)

### 5.3 Run time comparison

**Figure 5.6** *Training time of every model, including grid search, log scale* (`figures/fig_runtime_comparison.png`)

Training cost differs by three orders of magnitude while accuracy barely changes (Figure 5.6, Tables 5.1–5.2). Linear Regression fits in under 0.1 s; the XGBoost grid search (24 combinations × 5 folds) takes about 36 s; and Random Forest is the slowest model for both tasks (81 s and 90 s), because each of its hundreds of trees is grown independently on bootstrap samples. All models predict the 1,950 test trips in under 0.15 s, so prediction speed is not a constraint for the web application.

### 5.4 Explainability

**Figure 5.7** *SHAP summary plot of the XGBoost FFA model, 1,000 test trips* (`figures/fig_ffa_shap_beeswarm.png`)

**Figure 5.8** *Permutation importance of the selected FFA model, test set, 10 repeats* (`figures/fig_ffa_permutation_importance.png`)

SHAP values (Figure 5.7) and permutation importance (Figure 5.8) identify the same drivers of FFA. **Rainfall** is the strongest: heavy rain (above 25 mm) raises the predicted FFA by about 0.13–0.17 percentage points. **Harvest-to-mill hours** is second: the longer fruit waits between harvest and unloading, the higher the FFA, by up to about 0.14 points for the longest trips, with a further contribution from **hours beyond the 6-hour mark**. Pre-departure waiting time, arrival hour and load sequence have smaller effects, all linked to waiting time. Mill, truck, road surface, terrain and distance contribute almost nothing once timing and rain are known.

The practical implication is that FFA is mainly controlled by **how quickly harvested fruit reaches the mill**, particularly on rainy days. Dispatching sooner after harvest and prioritising rainy-day loads at the weighbridge are the most promising levers.

### 5.5 Selected models and export

**Table 5.3** *Final models exported for deployment (`05_modelling/models/`)*

| File | Algorithm | Inputs | Test performance | Status |
|---|---|---|---|---|
| `ffa_model_pretrip.joblib` | XGBoost | 34 pre-trip features | R² 0.455, RMSE 0.154 | For dispatch planning |
| `ffa_model_full.joblib` | XGBoost | 47 features | R² 0.466, RMSE 0.152 | For assessment on arrival |
| `rejection_model.joblib` | XGBoost + SMOTE | 47 features | CV ROC-AUC 0.553 (p = 0.277) | Experimental only |

Each file is a complete pipeline (preprocessing and model), accompanied by `model_metadata.json`, which lists the input features in order with their types, valid ranges and categories, the metrics and the library versions used for training.

---

## References

Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305.

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357. https://doi.org/10.1613/jair.953

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). ACM. https://doi.org/10.1145/2939672.2939785

Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297. https://doi.org/10.1007/BF00994018

Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied logistic regression* (3rd ed.). Wiley. https://doi.org/10.1002/9781118548387

Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. In *Proceedings of the 14th International Joint Conference on Artificial Intelligence* (Vol. 2, pp. 1137–1143). Morgan Kaufmann.

Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning. *Journal of Machine Learning Research, 18*(17), 1–5.

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765–4774). Curran Associates.

Ojala, M., & Garriga, G. C. (2010). Permutation tests for studying classifier performance. *Journal of Machine Learning Research, 11*, 1833–1863.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
