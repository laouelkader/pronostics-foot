# Le modèle face au marché — backtest du 2024-08-01 au 2026-12-21

Recoupement football-data.co.uk : 12944 scores identiques sur 12947 communs ; matchs avec tirs : 12943, avec cotes : 12947.

## 1. Apport des tirs (mêmes matchs)

| Variante | Matchs | Log-loss 1X2 | Précision | Écart vs buts seuls |
|---|---|---|---|---|
| buts seuls | 4220 | 0.9906 | 52.7% | +0.0000 ± 0.0000 |
| buts + 30 % xG/tirs | 4220 | 0.9898 | 52.7% | -0.0008 ± 0.0008 |
| buts + 50 % xG/tirs | 4220 | 0.9912 | 52.7% | +0.0006 ± 0.0011 |

Variante retenue : **buts + 30 % xG/tirs**.

## 2. Modèle contre cotes de clôture (sans marge)

| Ligue | Matchs | Log-loss modèle | Log-loss marché | Précision modèle | Précision marché |
|---|---|---|---|---|---|
| deutschland | 722 | 0.9947 | 0.9699 | 52.1% | 54.6% |
| england | 904 | 1.0077 | 1.0007 | 50.4% | 51.0% |
| espana | 915 | 0.9794 | 0.9499 | 52.7% | 55.2% |
| france | 735 | 0.9892 | 0.9671 | 54.1% | 54.1% |
| italy | 907 | 0.9839 | 0.9567 | 53.7% | 55.3% |
| TOUT | 4183 | 0.9909 | 0.9688 | 52.6% | 54.0% |

Écart de log-loss modèle − marché : +0.0221 ± 0.0029 (positif = le marché est meilleur).

## 3. Mélange modèle + marché

Poids du modèle choisi sur la 1re moitié : 0.00. Sur la 2e moitié (2092 matchs) : marché seul 0.9785, mélange 0.9785 (+0.0000 ± 0.0000).
Un poids proche de 0 signifie que le modèle n'apporte rien que les cotes ne savent déjà.

## 4. Paris « value » simulés (mise fixe, meilleure cote du marché)

| Seuil d'avantage | Paris | Gain moyen par pari | Erreur type |
|---|---|---|---|
| 0% | 4111 | -8.3% | 3.0% |
| 5% | 3593 | -8.3% | 3.3% |
| 10% | 2994 | -9.3% | 3.8% |
| 20% | 2070 | -9.4% | 5.0% |

Les meilleures cotes du marché sont optimistes (on ne les obtient pas toujours) et un résultat dans les ±2 erreurs types n'est pas distinguable de zéro.
