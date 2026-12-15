# Training / evaluation report

### MLP on held-out test set (0.351 s for 60,000 flows)

Evaluated flows: **60,000**

| Binary (attack vs normal) | Value |
|---|---|
| Accuracy | 0.9948 |
| Precision | 0.9821 |
| Recall (detection rate) | 0.9965 |
| F1 | 0.9893 |
| False-positive rate | 0.0057 |
| TP / FP / TN / FN | 14350 / 261 / 45339 / 50 |

Multi-class accuracy **0.9927**, macro-F1 **0.9869**

| Family | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| BENIGN | 0.999 | 0.994 | 0.997 | 45600 |
| DoS | 0.947 | 0.974 | 0.961 | 4800 |
| DDoS | 0.978 | 0.986 | 0.982 | 3600 |
| PortScan | 1.000 | 1.000 | 1.000 | 3000 |
| BruteForce | 0.991 | 1.000 | 0.995 | 1200 |
| WebAttack | 0.969 | 0.999 | 0.984 | 900 |
| Bot | 0.995 | 0.995 | 0.995 | 600 |
| Other | 0.974 | 0.990 | 0.982 | 300 |

Confusion matrix (rows = true, columns = predicted):

| | BENIGN | DoS | DDoS | PortScan | BruteForce | WebAttack | Bot | Other |
|---|---|---|---|---|---|---|---|---|
| **BENIGN** | 45339 | 210 | 2 | 0 | 11 | 27 | 3 | 8 |
| **DoS** | 44 | 4677 | 77 | 0 | 0 | 2 | 0 | 0 |
| **DDoS** | 0 | 50 | 3550 | 0 | 0 | 0 | 0 | 0 |
| **PortScan** | 0 | 0 | 0 | 3000 | 0 | 0 | 0 | 0 |
| **BruteForce** | 0 | 0 | 0 | 0 | 1200 | 0 | 0 | 0 |
| **WebAttack** | 0 | 1 | 0 | 0 | 0 | 899 | 0 | 0 |
| **Bot** | 3 | 0 | 0 | 0 | 0 | 0 | 597 | 0 |
| **Other** | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 297 |

### KNN on held-out test set (1.051 s for 60,000 flows)

Evaluated flows: **60,000**

| Binary (attack vs normal) | Value |
|---|---|
| Accuracy | 0.9798 |
| Precision | 0.9487 |
| Recall (detection rate) | 0.9683 |
| F1 | 0.9584 |
| False-positive rate | 0.0165 |
| TP / FP / TN / FN | 13943 / 754 / 44846 / 457 |

Multi-class accuracy **0.9713**, macro-F1 **0.9249**

| Family | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| BENIGN | 0.990 | 0.983 | 0.987 | 45600 |
| DoS | 0.874 | 0.861 | 0.867 | 4800 |
| DDoS | 0.895 | 0.966 | 0.929 | 3600 |
| PortScan | 1.000 | 1.000 | 1.000 | 3000 |
| BruteForce | 0.943 | 0.987 | 0.964 | 1200 |
| WebAttack | 0.846 | 0.967 | 0.902 | 900 |
| Bot | 0.961 | 0.942 | 0.951 | 600 |
| Other | 0.971 | 0.677 | 0.798 | 300 |

Confusion matrix (rows = true, columns = predicted):

| | BENIGN | DoS | DDoS | PortScan | BruteForce | WebAttack | Bot | Other |
|---|---|---|---|---|---|---|---|---|
| **BENIGN** | 44846 | 480 | 37 | 0 | 71 | 139 | 22 | 5 |
| **DoS** | 289 | 4134 | 370 | 0 | 0 | 6 | 1 | 0 |
| **DDoS** | 5 | 117 | 3478 | 0 | 0 | 0 | 0 | 0 |
| **PortScan** | 0 | 0 | 0 | 3000 | 0 | 0 | 0 | 0 |
| **BruteForce** | 16 | 0 | 0 | 0 | 1184 | 0 | 0 | 0 |
| **WebAttack** | 29 | 0 | 0 | 0 | 0 | 870 | 0 | 1 |
| **Bot** | 35 | 0 | 0 | 0 | 0 | 0 | 565 | 0 |
| **Other** | 83 | 0 | 0 | 0 | 1 | 13 | 0 | 203 |
