# Le modèle face au marché — backtest du 2024-08-01 au 2026-12-22

Recoupement football-data.co.uk : 11537 scores identiques sur 11540 communs ; matchs avec tirs : 11537, avec cotes : 11540.

## 1. Apport des tirs (mêmes matchs)

| Variante | Matchs | Log-loss 1X2 | Précision | Écart vs buts seuls |
|---|---|---|---|---|
| buts seuls | 3915 | 0.9881 | 53.1% | +0.0000 ± 0.0000 |
| buts + 30 % xG/tirs | 3915 | 0.9876 | 53.2% | -0.0006 ± 0.0008 |
| buts + 50 % xG/tirs | 3915 | 0.9890 | 53.2% | +0.0009 ± 0.0012 |

Variante retenue : **buts + 30 % xG/tirs**.

## 2. Modèle contre cotes de clôture (sans marge)

| Ligue | Matchs | Log-loss modèle | Log-loss marché | Précision modèle | Précision marché |
|---|---|---|---|---|---|
| deutschland | 426 | 0.9720 | 0.9510 | 54.9% | 56.6% |
| england | 536 | 0.9940 | 0.9881 | 51.5% | 52.8% |
| espana | 923 | 0.9787 | 0.9459 | 53.8% | 55.6% |
| france | 735 | 0.9892 | 0.9671 | 54.1% | 54.1% |
| italy | 917 | 0.9841 | 0.9575 | 53.7% | 55.2% |
| TOUT | 3537 | 0.9838 | 0.9603 | 53.6% | 54.9% |

Écart de log-loss modèle − marché : +0.0235 ± 0.0032 (positif = le marché est meilleur).

## 3. Mélange modèle + marché

Poids du modèle choisi sur la 1re moitié : 0.00. Sur la 2e moitié (1769 matchs) : marché seul 0.9660, mélange 0.9660 (+0.0000 ± 0.0000).
Un poids proche de 0 signifie que le modèle n'apporte rien que les cotes ne savent déjà.

## 4. Paris « value » simulés (mise fixe, meilleure cote du marché)

| Seuil d'avantage | Paris | Gain moyen par pari | Erreur type |
|---|---|---|---|
| 0% | 3467 | -6.2% | 3.4% |
| 5% | 3038 | -6.1% | 3.7% |
| 10% | 2525 | -6.1% | 4.3% |
| 20% | 1777 | -8.0% | 5.5% |

Les meilleures cotes du marché sont optimistes (on ne les obtient pas toujours) et un résultat dans les ±2 erreurs types n'est pas distinguable de zéro.
