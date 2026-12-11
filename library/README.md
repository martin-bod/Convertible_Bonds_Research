# Bibliothèque de convertibles réelles

```
library/
├── edgar/<id>/      documents sources EDGAR (8-K, indenture, communiqués), tels que publiés
├── terms/<id>.json  termes contractuels saisis depuis ces documents
└── params/<id>.json jeux de paramètres nommés (marché, coût d'emprunt, η, R, α…),
                     créés et modifiés depuis CB Pricer Arb
```

Un identifiant par obligation : `<TICKER>_<coupon>_<année d'échéance>`, par exemple `AMZN_0.75_2030`.

## Ajouter une obligation

1. Trouver le 8-K de clôture de l'émission sur EDGAR (Items 8.01/9.01 ou 1.01/2.03).
   L'indenture (Exhibit 4.1) contient tous les termes. Les communiqués (Exhibit 99.x)
   les résument.
2. Copier un JSON existant de `terms/`, le remplir, et lister les documents dans
   `sources` (URL + nom du fichier local).
3. Télécharger les documents :
   ```bash
   export SEC_USER_AGENT="Prénom Nom email@exemple.com"   # exigé par la SEC
   python scripts/fetch_edgar.py <id>
   ```
4. Vérifier les champs listés dans `to_verify` en lisant les documents, puis les retirer.

## Utiliser un term sheet

```python
from datetime import date
from cbresearch.instruments.library import load_terms

terms = load_terms("AMZN_0.75_2030")
bond = terms.to_bond(date(2026, 12, 11))  # prix pour 100 de nominal
```

`to_bond` ignore les clauses événementielles (conversion contingente, cleanup call,
put sur changement de contrôle, make-whole) : voir `model_assumptions` dans chaque JSON.

Guide complet des paramètres et de leur calibration :
[`docs/guide/guide_pricer.md`](../docs/guide/guide_pricer.md).
