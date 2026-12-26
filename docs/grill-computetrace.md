# ComputeTrace · entretien de cadrage

## Ce que le projet cherche à mesurer

À partir d’un checkpoint ouvert et de son comportement sur un corpus d’évaluation commun, estimer combien de positions de tokens le modèle a traitées pendant son préentraînement. Les journaux d’autres entraînements servent à calibrer l’estimateur. Sur le checkpoint évalué, la référence sert à mesurer l’erreur après la prédiction. Pour un modèle de taille fixe, le nombre de tokens estimé permet ensuite de calculer le proxy `6 × N × D`.

Le protocole doit distinguer trois questions. Les signaux évoluent-ils au fil d’un entraînement ? Les poids apportent-ils quelque chose au-delà de la loss ? Le signal reste-t-il prédictif sur une famille absente de la calibration ? Le [glossaire](../GLOSSARY.md) fixe le vocabulaire partagé.

## Ce que les résultats permettent déjà de dire

- **Pythia.** Avec une taille entière tenue à l’écart, ajouter les poids à la loss fait passer l’erreur absolue moyenne sur `log10(tokens)` de 0,664 à 0,436. Sur ces mêmes prédictions, la MAPE passe de 281 % à 1 345 %. Le verdict dépend de l’importance donnée aux grandes surestimations.
- **Transfert.** Les 23 références DataDecide sont couvertes par la plage de tokens de la calibration Pythia précoce. La régression ridge avec loss et poids donne 0 prédiction à ±30 %. La loss seule en donne 1 et la médiane des log-tokens de calibration en donne 3. Ce test change plusieurs facteurs à la fois, dont le corpus, le tokenizer et l’architecture.
- **SLM-Tavenel.** Les quatre releases sont des cas exploratoires. Le 25M hérite des poids du 10M. Ses 983 040 000 positions de tokens couvrent deux étapes de tailles différentes. La conversion avec le nombre de paramètres final serait une approximation d’une autre nature que celle évaluée sur une trajectoire de taille fixe.
- **Mémorisation.** Le pilote mesure la prédiction de passages publics comme signal comportemental descriptif. Évaluer la mémorisation demanderait des exemples dont l’exposition en préentraînement est documentée et des témoins comparables.

[Rapport du pilote](../results/report.md), [métriques](../results/summary.csv), [protocole actuel](../README.md#protocol).

## Tour 1

### Q1 — Contribution scientifique

Valides-tu comme objectif principal de **mesurer dans quelles conditions une estimation de tokens se transfère à une famille absente de la calibration** ? L’autre ambition serait de développer dès maintenant un estimateur utilisable pour auditer une déclaration individuelle, ce qui ferait de l’incertitude et du seuil de décision le centre du protocole.

**Recommandation.** Oui. Le contraste entre Pythia et DataDecide donne déjà un résultat qu’on peut chercher à reproduire. Même un nouvel échec de transfert serait informatif si la comparaison tient les principaux facteurs constants.

### Q2 — Premier livrable

Valides-tu une **note de recherche courte et reproductible pour le dossier PRISM** comme premier livrable, à partir du pilote déjà exécuté ? Ce choix détermine quelles expériences doivent précéder la rédaction et lesquelles peuvent suivre.

**Recommandation.** Oui. La note peut présenter les résultats et leurs limites dès maintenant. L’étude confirmatoire pourra ensuite choisir et figer ses critères avant de mesurer de nouveaux checkpoints.

## Branches pour le prochain tour

Après Q1, décider si le prochain test doit isoler le budget de tokens sur une même architecture et un même corpus, puis réserver une famille entière comme confirmation indépendante. Définir ensuite le critère principal, le poids des grandes erreurs, la baseline à battre et la place d’une mesure de mémorisation.

Après Q2, fixer le périmètre et la structure de la note. Les premiers éléments vérifiables sont le protocole, le graphique de transfert et la provenance des références de tokens.
