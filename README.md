# Modèle de probabilités de football (v6)

Modèle Dixon-Coles (Poisson bivarié) pondéré par le temps. Il estime les buts attendus de chaque équipe
puis en déduit : 1X2, double chance, over/under 0.5 à 4.5, BTTS, clean sheet, score exact.
Premier League : le modèle utilise en plus les **xG** et l'effet des **joueurs clés absents**.

## Utilisation
```
pip install numpy pandas scipy
python download_data.py data      # résultats (openfootball, martj42) + Premier League FPL (xG, absents)
python predict.py train
python predict.py match england "Arsenal" "Chelsea"       # affiche aussi les absents pris en compte
python predict.py match international "France" "Brazil" --neutral
python predict.py fixtures england 10
python evaluate.py data           # backtest simple
python compare_variants.py        # backtest glissant : buts seuls / xG / absents (Premier League)
```
Relance `download_data.py` puis `predict.py train` avant chaque série de pronostics : les blessures et
suspensions viennent de l'état FPL le plus récent (les dates de retour dépassées sont ignorées).

## Données
| Source | Contenu | Couverture |
|---|---|---|
| openfootball (GitHub) | résultats Premier League, Bundesliga, Liga, Serie A | 2019-20 à 2026-27 |
| martj42/international_results | sélections nationales | jusqu'au 17/11/2026 |
| vaastav/Fantasy-Premier-League | Premier League : xG par joueur, minutes, cartons, blessures/suspensions | 2022-23 à 2026-27 |

Non disponible en accès libre depuis cet environnement : corners, cotes des bookmakers, xG/compositions
hors Premier League (football-data.co.uk, FBref, Understat, ClubElo sont bloqués ici). Sur ton ordinateur,
la bibliothèque `soccerdata` (pip install soccerdata) les récupère et se branche sur `foot_model.py`.

## Résultats mesurés (backtest glissant, jamais de données du futur)
Premier League, 854 matchs d'août 2024 à novembre 2026, log-loss 1X2 (plus bas = mieux) :

| Variante | Log-loss | Écart vs buts seuls |
|---|---|---|
| Buts seuls | 1.0132 | réf. |
| + xG (50 %) | 1.0095 | -0.0037 ±0.0019 |
| + absents | 1.0070 | -0.0062 ±0.0026 |
| + xG + absents (retenu) | 1.0043 | -0.0089 ±0.0027 |

Précision du pronostic 1X2 : environ 50 % en Premier League, 52 % sur les 4 grands championnats, 63 % pour les sélections.

## Limites à connaître
- Un gain de précision fort est impossible : le football est très aléatoire. Les bookmakers, avec cotes de marché
  et compositions, plafonnent eux aussi vers 53-55 % de bons pronostics 1X2.
- Un réglage trop fin sur peu de matchs sur-ajuste : testé, il n'apporte rien sur les matchs suivants.
- Cartons : le modèle n'a pas de vrai pouvoir prédictif sans l'arbitre ; non intégré.
- Corners : aucune donnée accessible, non modélisés.
- Ce n'est pas un conseil de pari.


## v3 — données fraîches et recoupées
- `data/recent_results.csv` : 332 résultats (sept.-déc. 2026) relevés sur footballwebpages.co.uk, fusionnés aux données openfootball par `data_quality.load_clean()` (clé : ligue, saison, domicile, extérieur ; aucun doublon).
- Recoupement : 67 matchs communs openfootball / footballwebpages -> 67 identiques. Premier League openfootball vs FPL (source indépendante) : 1620 matchs, 0 écart. Classements recalculés = classements publiés (Liga : Barcelone, Real, Atlético, Betis ; Man City).
- Matchs perdus sur tapis vert (`[awarded]`) : détectés et exclus de l'entraînement (poids 0).
- Lacunes connues : Bundesliga et Serie A, journées de novembre (sauf 1-2 et 8 nov.) absentes ; matchs du 20/12 non joués dans la copie source ; Ligue 1 absente ; xG / absents seulement pour la Premier League jusqu'au 8 nov.

## v4 — 3e source (OpenFoot API / FotMob) et Ligue 1
- `fetch_openfoot.py` + `data/openfoot_results.csv` : 742 résultats 2026/27 (PL, Liga, Serie A, Bundesliga, Ligue 1), fusionnés par `data_quality.merge_openfoot`.
- Recoupement : 469 matchs communs avec la base (openfootball + footballwebpages + FPL) -> 469 identiques. Un écart trouvé en amont (Real Sociedad-Sevilla : 0-4 sur footballwebpages, 2-4 ailleurs) a été corrigé après vérification web.
- Ligue 1 : historique 2019/20 à 2026/27 (2 463 matchs) via l'API. Non incluse dans l'évaluation hors-échantillon.
- Correction v5 : les noms accentués venant de l'API étaient mal encodés (ex. « Köln ») et créaient des équipes en double ; réparé, 547 matchs communs recoupés, 547 identiques.
- La clé API reste dans `.env` (non incluse dans le zip).

## Mise à jour automatique et site (GitHub Actions + GitHub Pages)
1. Crée un dépôt GitHub et pousse ce dossier. GitHub Pages gratuit demande un dépôt public
   (ou un compte payant pour un dépôt privé) ; la clé reste secrète dans les deux cas.
2. Dépôt > Settings > Secrets and variables > Actions > New repository secret : nom `OF_KEY`, valeur = ta clé OpenFoot.
3. Settings > Pages > Source : « GitHub Actions ».
4. Onglet Actions > « Mise à jour et site » > Run workflow (puis toutes les 6 heures).
Le site est publié à l'adresse indiquée dans Settings > Pages (https://<ton-compte>.github.io/<dépôt>/).
Résultat : `predictions/latest.csv` (matchs des 3 prochaines semaines : 1X2, over 2.5, BTTS, buts attendus, score probable) et `predictions/quality.md` (contrôle qualité). Test local sans API : `python update.py --offline`.

## v6 — cotes des bookmakers, tirs et xG pour les 5 championnats (football-data.co.uk)
- `market_data.py` télécharge `data/fd/` : 40 fichiers (5 ligues, 2019/20 à 2026/27) avec tirs, tirs cadrés, corners,
  xG (depuis 2026/27) et cotes d'ouverture/clôture, plus `fixtures.csv` (cotes des matchs de la semaine).
- Les noms d'équipes sont reliés automatiquement (même jour, même score). 4e source de recoupement :
  12 947 matchs communs, 12 944 scores identiques ; les 3 divergents sont exclus de l'entraînement.
- `market.py` : backtest glissant août 2024 -> décembre 2026 (4 220 matchs, Ligue 1 incluse) -> `predictions/market_report.md`.
- `predictions/latest.csv` gagne les probabilités du marché (`m_home`, `m_draw`, `m_away`, sans marge) et l'écart modèle − marché.

Résultats mesurés :
| | Log-loss 1X2 | Précision |
|---|---|---|
| Modèle, buts seuls | 0.9906 | 52.7 % |
| Modèle + 30 % xG/tirs | 0.9898 (−0.0008 ± 0.0008, non significatif) | 52.7 % |
| Cotes de clôture (moyenne du marché, sans marge) | 0.9688 | 54.0 % |

- Le marché est meilleur dans les 5 ligues (écart 0.022 ± 0.003). Mélangé aux cotes, le modèle reçoit un poids de 0 :
  il n'apporte pas d'information que le marché n'a pas déjà.
- Paris « value » simulés aux meilleures cotes : environ −8 % par pari. Ne pas parier sur la base des écarts du modèle.
- Les tirs n'améliorent pas significativement le modèle ; `SHOT_XG_WEIGHT` reste à 0 dans `predict.py`.

## Site (`site/`)
- `site/index.html` : page statique, sans dépendance, qui lit `site/data/matches.json`.
- Matchs des 3 prochaines semaines par championnat, avec 1X2, buts attendus et score probable ; un clic ouvre la fiche :
  double chance, over/under, total de buts exact, buts par équipe, clean sheets, matrice des scores, buteurs probables
  et absents (Premier League), forme récente, comparaison avec le marché.
- Onglets « Classements » et « Bilan des pronostics » (`predictions/history.csv` : pronostic d'avant-match gardé, puis comparé au score).
- Test local : `python update.py --offline` puis `python -m http.server -d site` et ouvrir http://localhost:8000.
