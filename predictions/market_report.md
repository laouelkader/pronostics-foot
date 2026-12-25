# Le modèle face au marché — backtest du 2024-08-01 au 2026-12-22

Recoupement football-data.co.uk : 12983 scores identiques sur 12986 communs ; matchs avec tirs : 12982, avec cotes : 12986.

## 1. Apport des tirs (mêmes matchs)

| Variante | Matchs | Log-loss 1X2 | Précision | Écart vs buts seuls |
|---|---|---|---|---|
| buts seuls | 4222 | 0.9906 | 52.7% | +0.0000 ± 0.0000 |
| buts + 30 % xG/tirs | 4222 | 0.9898 | 52.7% | -0.0008 ± 0.0008 |
| buts + 50 % xG/tirs | 4222 | 0.9912 | 52.7% | +0.0006 ± 0.0011 |

Variante retenue : **buts + 30 % xG/tirs**.

## 2. Modèle contre cotes de clôture (sans marge)

| Ligue | Matchs | Log-loss modèle | Log-loss marché | Précision modèle | Précision marché |
|---|---|---|---|---|---|
| deutschland | 731 | 0.9933 | 0.9673 | 52.4% | 54.9% |
| england | 914 | 1.0065 | 0.9992 | 50.5% | 51.1% |
| espana | 925 | 0.9767 | 0.9462 | 53.1% | 55.6% |
| france | 735 | 0.9892 | 0.9671 | 54.1% | 54.1% |
| italy | 917 | 0.9841 | 0.9575 | 53.7% | 55.2% |
| TOUT | 4222 | 0.9898 | 0.9674 | 52.7% | 54.1% |

Écart de log-loss modèle − marché : +0.0224 ± 0.0028 (positif = le marché est meilleur).

## 3. Mélange modèle + marché

Poids du modèle choisi sur la 1re moitié : 0.00. Sur la 2e moitié (2111 matchs) : marché seul 0.9746, mélange 0.9746 (+0.0000 ± 0.0000).
Un poids proche de 0 signifie que le modèle n'apporte rien que les cotes ne savent déjà.

## 4. Paris « value » simulés (mise fixe, meilleure cote du marché)

| Seuil d'avantage | Paris | Gain moyen par pari | Erreur type |
|---|---|---|---|
| 0% | 4147 | -8.5% | 3.0% |
| 5% | 3621 | -8.6% | 3.3% |
| 10% | 3016 | -9.7% | 3.8% |
| 20% | 2085 | -9.9% | 5.0% |

Les meilleures cotes du marché sont optimistes (on ne les obtient pas toujours) et un résultat dans les ±2 erreurs types n'est pas distinguable de zéro.
