# Le modèle face au marché — backtest du 2024-08-01 au 2027-01-02

Recoupement football-data.co.uk : 13003 scores identiques sur 13006 communs ; matchs avec tirs : 13002, avec cotes : 13006.

## 1. Apport des tirs (mêmes matchs)

| Variante | Matchs | Log-loss 1X2 | Précision | Écart vs buts seuls |
|---|---|---|---|---|
| buts seuls | 4243 | 0.9906 | 52.8% | +0.0000 ± 0.0000 |
| buts + 30 % xG/tirs | 4243 | 0.9899 | 52.8% | -0.0008 ± 0.0008 |
| buts + 50 % xG/tirs | 4243 | 0.9912 | 52.7% | +0.0006 ± 0.0011 |

Variante retenue : **buts + 30 % xG/tirs**.

## 2. Modèle contre cotes de clôture (sans marge)

| Ligue | Matchs | Log-loss modèle | Log-loss marché | Précision modèle | Précision marché |
|---|---|---|---|---|---|
| deutschland | 731 | 0.9933 | 0.9673 | 52.4% | 54.9% |
| england | 934 | 1.0065 | 0.9982 | 50.7% | 51.4% |
| espana | 925 | 0.9767 | 0.9462 | 53.1% | 55.6% |
| france | 735 | 0.9892 | 0.9671 | 54.1% | 54.1% |
| italy | 917 | 0.9841 | 0.9575 | 53.7% | 55.2% |
| TOUT | 4242 | 0.9899 | 0.9673 | 52.8% | 54.2% |

Écart de log-loss modèle − marché : +0.0226 ± 0.0028 (positif = le marché est meilleur).

## 3. Mélange modèle + marché

Poids du modèle choisi sur la 1re moitié : 0.00. Sur la 2e moitié (2121 matchs) : marché seul 0.9743, mélange 0.9743 (+0.0000 ± 0.0000).
Un poids proche de 0 signifie que le modèle n'apporte rien que les cotes ne savent déjà.

## 4. Paris « value » simulés (mise fixe, meilleure cote du marché)

| Seuil d'avantage | Paris | Gain moyen par pari | Erreur type |
|---|---|---|---|
| 0% | 4165 | -8.8% | 3.0% |
| 5% | 3639 | -9.0% | 3.3% |
| 10% | 3032 | -10.0% | 3.8% |
| 20% | 2095 | -10.1% | 4.9% |

Les meilleures cotes du marché sont optimistes (on ne les obtient pas toujours) et un résultat dans les ±2 erreurs types n'est pas distinguable de zéro.
