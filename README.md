# 🧠 EEG-Based Emotion Classification — SEED Dataset

*Subject-Independent Deep Learning with CNN, LSTM, BiLSTM & Fusion Architectures*

# ⚡ At a Glance  

| **Category** | **Details** |
|---|---|
| **Task** | Subject-independent EEG emotion classification |
| **Dataset** | SEED (SJTU Emotion EEG Dataset) |
| **Samples** | 50,910 |
| **Subjects** | 15 |
| **Emotion classes** | Negative · Neutral · Positive |
| **Input features** | 5 frequency bands × 62 EEG channels |
| **Models** | CNN · LSTM · BiLSTM · CNN-LSTM Fusion |
| **Evaluation** | Leave-One-Subject-Out (LOSO) cross-validation |
| **Best observed LOSO mean** | Fusion · 71.64% ± 9.18% |
| **Platform** | Kaggle Notebooks |
| **Compute** | GPU T4 ×2 |
| **Runtime** | ~2 hours and 22 minutes on CPU |

# 🎯 What This Notebook Does

- Loads and verifies pre-extracted Differential Entropy (DE) EEG features from the SEED dataset.

- Explores class balance, subject distribution, frequency-band behavior, feature distributions, and spatial activation patterns.

- Maps 62 EEG channels onto a scalp montage and converts 5×62 DE representations into 64×64×5 topographic images for CNN input.

- Evaluates CNN, LSTM, BiLSTM, and hybrid CNN-LSTM Fusion architectures.

- Uses Leave-One-Subject-Out cross-validation so every participant is evaluated as an unseen subject.

- Compares models through subject-wise accuracy, mean±standard deviation, confusion matrices, per-class F1 scores, and ROC/AUC curves.

- Examines the limits of aggregate performance by showing substantial variation across held-out participants.

# 📂 Dataset 

| **Category** | **Details** |
|---|---|
| **Primary dataset**        | SEED — SJTU Emotion EEG Dataset      |
| **Samples**                | 50,910                               |
| **Subjects**               | 15                                   |
| **Feature representation** | Differential Entropy                 |
| **Frequency bands**        | Delta · Theta · Alpha · Beta · Gamma |
| **EEG channels**           | 62                                   |
| **Raw feature shape**      | (50,910, 5, 62)                      |
| **Topographic CNN input**  | (50,910, 64, 64, 5)                  |
| **Negative**               | 16,800 samples                       |
| **Neutral**                | 16,560 samples                       |
| **Positive**               | 17,550 samples                       |

**Dataset note:** The three emotion classes are close to balanced, and samples are distributed relatively evenly across the 15 subjects.

# 🔬 Analysis Design 

## Exploration & spatial representation 

- EDA examines class balance, subject counts, band-level DE behavior, feature skewness, distributions, and channel—band activity.

- The 62 EEG channels are mapped to a standard scalp montage with anatomical fallback positions for CB1 and CB2.

- Each 5×62 DE sample is transformed into a 64×64×5 topographic image using hybrid interpolation for CNN-based spatial learning.

## Subject-independent modeling

- LOSO cross-validation holds out one subject at a time for testing and trains on the remaining subjects.

- CNN operates on spatial topographic images.

- LSTM and BiLSTM operate on the 5×62 DE matrix; the sequential dimension corresponds to frequency bands rather than a true temporal EEG sequence.

- The Fusion architecture combines spatial CNN representations with sequential modeling of the DE feature matrix.

## Evaluation

- Mean LOSO accuracy and across-subject standard deviation summarize generalization.

- Subject-wise trajectories expose participant-level variability.

- Pooled LOSO predictions support confusion matrices, per-class F1 scores, macro F1, and one-vs-rest ROC/AUC analysis.

# 📊 Key Results 

| **Model / Metric** | **Result** |
|---|---|
| **CNN** | 67.59% ± 11.47% LOSO mean accuracy |
| **LSTM** | 70.42% ± 9.16% LOSO mean accuracy |
| **BiLSTM** | 70.60% ± 8.09% LOSO mean accuracy |
| **CNN-LSTM Fusion** | 71.64% ± 9.18% LOSO mean accuracy |
| **Highest observed mean** | Fusion |
| **Lowest observed variability** | BiLSTM among the four reported LOSO standard deviations |

## Performance insights

- Fusion achieved the highest observed mean LOSO accuracy, but its advantage over LSTM and BiLSTM is small and is interpreted descriptively rather than as evidence of statistical superiority.

- BiLSTM produced only a very small increase in mean accuracy over the plain LSTM while showing lower across-subject variability.

- CNN obtained the lowest mean LOSO accuracy and the highest across-subject variability among the four evaluated architectures.

- For the CNN, LSTM, and Fusion pooled predictions, the Negative class had the lowest F1 score and the Positive class the highest; the notebook does not claim a physiological cause for this pattern.

- Subject-wise performance varies substantially, emphasizing that a single aggregate score does not fully describe subject-independent EEG generalization.

# ⚙️ Method & Reproducibility 

| **Category** | **Details** |
|---|---|
| **Core framework** | TensorFlow / Keras |
| **EEG spatial mapping** | MNE |
| **Data processing** | NumPy · Pandas |
| **Visualization** | Matplotlib · Seaborn |
| **Evaluation protocol** | 15-fold Leave-One-Subject-Out cross-validation |
| **Classification task** | 3-class emotion recognition |
| **Primary metric** | LOSO mean accuracy ± across-subject standard deviation |
| **Additional metrics** | Confusion matrices · per-class F1 · macro F1 · ROC/AUC |

**⚠️ Reproducibility:** Deep-learning training includes stochastic operations such as parameter initialization, mini-batch optimization, and GPU execution. Small differences in subject-level and mean performance may therefore occur across executions. The metrics reported here correspond to the saved notebook execution and should be interpreted as representative performance under the evaluated configuration.

# 🖥️ Technical Environment 

- Platform: Kaggle Notebooks

- Compute: GPU T4 ×2

- Runtime: approximately 2 hours and 22 minutes

- Workload: topographic EEG processing plus repeated deep-learning training across 15 LOSO folds for multiple architectures

- Pre-generated topomaps can be reloaded to avoid repeating the expensive topographic-generation step.

# ⚠️ Statistical & Interpretive Considerations 

- LOSO evaluates generalization to unseen participants and is stricter than a subject-dependent random split.

- The reported differences among Fusion, BiLSTM, and LSTM are small; no statistical significance test is used to establish architectural superiority.

- The LSTM and BiLSTM frequency-band sequence is a modeling representation and should not be interpreted as a true temporal EEG sequence.

- Class-wise F1 patterns and subject-level variability are descriptive; the notebook does not establish physiological causes for those differences.

- ROC/AUC and F1 measure different aspects of performance, so class ranking should not be inferred from one metric alone.

- Small rerun-to-rerun numerical changes are expected because of stochastic deep-learning training.

# 🏁 Final Takeaway

- The notebook builds a complete subject-independent EEG emotion-classification workflow from DE feature exploration and scalp mapping to four deep-learning architectures.

- Fusion achieved the highest observed LOSO mean accuracy at 71.64% ± 9.18%, followed closely by BiLSTM and LSTM.

- BiLSTM showed the lowest reported across-subject standard deviation, while CNN showed the largest variability.

- The relatively close performance of the recurrent and Fusion approaches argues for cautious interpretation rather than declaring a statistically proven winner.

- Subject-wise LOSO results demonstrate that generalization remains variable across unseen individuals, making participant-level evaluation essential in EEG modeling.

**Skills:** Python · EEG Signal Processing · Differential Entropy Features · Topographic Mapping · MNE · CNN · LSTM · BiLSTM · Fusion Architectures · Leave-One-Subject-Out Cross-Validation · TensorFlow/Keras · Model Evaluation · ROC/AUC Analysis · Data Visualization

# 👩‍💻 Author 

**Hajar Ibrahimi**

CBBDA Master's Student · FMPR, Mohammed V University, Morocco

GitHub: [Hajar Ibrahimi](https://github.com/Hajar-Ibrahimi)

Kaggle: [ibhajar](https://www.kaggle.com/ibhajar)

**🎯 Final Perspective:** Subject-independent EEG emotion classification provides a demanding test of generalization because every LOSO fold evaluates an unseen participant. In this saved execution, the Fusion architecture achieved the highest observed mean accuracy, while BiLSTM and LSTM followed closely. The participant-level results reinforce that robust EEG modeling requires attention not only to average performance, but also to how consistently a model generalizes across individuals.

*Made through learning, refined through understanding, and shared in the spirit of beneficial knowledge — learned, carried, and passed forward.*