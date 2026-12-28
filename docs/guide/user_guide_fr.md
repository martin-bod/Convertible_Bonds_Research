# Guide d'utilisation du pricer de convertibles

*English version: [`user_guide.md`](user_guide.md).*

Ce guide explique comment utiliser les deux interfaces et la bibliothèque d'obligations
réelles. Pour chaque paramètre, il dit d'où vient la valeur, comment la calibrer et où
elle est enregistrée. Les notes de `docs/theory/` donnent les mathématiques. Ce guide
traite de la pratique.

---

## 1. Les deux interfaces

| | **CB Pricer** (`CB Pricer.app`, `cbresearch-gui`) | **CB Pricer Arb** (`CB Pricer Arb.app`, `cbresearch-arb`) |
|---|---|---|
| Usage | Tests libres, contrats théoriques | Obligations réelles de la bibliothèque, comparaison au marché |
| Contrat | Saisi à la main (maturité, κ, coupon, call, put) | Chargé depuis `library/terms/<id>.json` |
| Marché | Saisi à la main, ou exemples prédéfinis | Snapshot Yahoo + FRED, saisie manuelle, jeux de paramètres enregistrés |
| Modèles, Greeks | Les 9 modèles (Monte Carlo : pas de profils, Greeks par chocs), Greeks et profils, simulation de couverture (onglet *Hedging*) | Identiques |
| En plus | — | Prix de marché : riche ou cheap, vol implicite, spread implicite |

Les deux raccourcis `.app` se trouvent à la racine du projet. Ils lancent le Python de
`.venv` et doivent rester dans ce dossier. Pour les mettre dans le Dock, crée un alias
(Cmd + Option + glisser). En cas de problème, les erreurs sont écrites dans
`/tmp/cbresearch-gui.log` et `/tmp/cbresearch-arb.log`.

Installation des dépendances optionnelles : `pip install -e ".[gui,market]"`.

---

## 2. CB Pricer Arb, pas à pas

1. **Convertible** (colonne 1) : choisis l'obligation dans le menu déroulant. Les termes
   principaux s'affichent : coupon, échéance, prix de conversion, déclencheur de conversion
   contingente (CoCo), call, put et notation. À ce moment, le modèle est réinitialisé : TF PDE,
   avec η = 1 et R fixé selon la séniorité pour le hedge model (§ 4).
2. **Date de valorisation** et **mode de conversion** :
   - *Contingent* (par défaut) : avant la date de conversion libre, la conversion exige
     une action au-dessus du déclencheur (130 % ou 150 % du prix de conversion), appliqué
     instantanément et non sur 20 jours sur 30 (le modèle *Monte Carlo* compte les jours de
     bourse, note théorique 14). Une obligation rappelée (call) reste
     toujours convertible. Note théorique 12.
   - *Any time* ignore les conditions de conversion contingente. C'est un peu optimiste
     pour le porteur.
   - *Free conversion period only* n'autorise la conversion qu'après la date de conversion
     libre. C'est pessimiste.
   - Les trois sont ordonnés : free period ≤ contingent ≤ any time. Sans dividende ni
     défaut, ils sont proches, car la conversion anticipée est rarement optimale.
   - La table make-whole ajoute des actions à la conversion après un call quand
     l'indenture fait du call un événement make-whole (Strategy 2030B).
3. **Données de marché** (colonne 2) :
   - choisis un **snapshot** enregistré, ou clique sur **Download today** pour télécharger
     les données Yahoo + FRED, qui sont enregistrées dans `data/market/`. Si FRED refuse
     la requête, le spread et la courbe de crédit du dernier snapshot sont repris, et sa
     source le signale. Pour rafraîchir toutes les obligations d'un coup :
     `python scripts/refresh_snapshots.py`. Le workflow GitHub *Snapshots* le lance
     chaque vendredi à 21 h UTC et commite les nouveaux fichiers (ou à la demande :
     *Actions → Snapshots → Run workflow*) ; `git pull` les ramène ici ;
   - choisis la **volatilité** : surface calibrée au prix de conversion et à l'horizon de
     l'obligation (recommandé, par défaut), implicite au prix de conversion ou ATM sur
     l'échéance la plus longue, ou historique 1 an ; ou **vol locale (Dupire)** : toute la
     surface calibrée devient σ(S, t), utilisée par le PDE TF, le PDE du hedge model et le
     Monte Carlo (les arbres et les formules fermées gardent le σ plat, ce que la section
     Market des résultats indique). Le σ de la colonne 3 reste la surface au prix de
     conversion ; le modifier translate toute la surface de vol locale. Note théorique 16.
     Ou **Heston** : le modèle à volatilité stochastique de Heston calibré sur toutes les
     échéances de la surface (une seconde environ, une fois par snapshot ; l'ajustement
     s'affiche dans le détail du snapshot), utilisé par le seul modèle *Monte Carlo* (les
     autres gardent le σ plat). Modifier σ déplace √v0 et √θ d'autant. Les **Greeks**
     ajoutent alors le delta de variance minimale (la couverture qui tient compte de la
     vol qui bouge avec l'action), le vega séparé en vol courte (√v0) et longue (√θ),
     et les sensibilités à ρ et ξ (30 s environ à 20 000 trajectoires). Note
     théorique 18 ;
   - choisis les **taux** : *Flat* (un seul taux, le taux zéro à l'échéance : le
     comportement d'avant, par défaut) ou *Curves* (la courbe Treasury ou BCE du
     snapshot, décalée à la date de valorisation et translatée pour que son taux zéro à
     l'échéance soit le taux de la colonne 3 ; les pricers utilisent alors le taux forward
     de chaque pas de temps ; la courbe de crédit du snapshot de même, translatée au
     spread de la colonne 3). Enregistré dans les jeux de paramètres. Note théorique 15.
4. **Marché** (colonne 3) : les champs remplis par le snapshot restent modifiables.
   Le **coût d'emprunt b** est rempli avec l'estimation tirée de la parité put-call quand
   le snapshot contient des puts (snapshots téléchargés depuis la version calibration),
   et reste en jaune tant qu'il n'est pas vérifié ; sinon il se saisit à la main.
5. **Prix de marché** (facultatif) : un prix *clean* pour 100 de nominal. *Price* ajoute
   alors la section « Market comparison » (§ 6).
6. **Jeu de paramètres** : **Save as…** enregistre tous les choix sous un nom, **Load** les
   recharge (§ 5).
7. **Price**, puis **Greeks**.

**Surlignage jaune.** Tout ce qui reste à vérifier ou à saisir est en jaune :
- les lignes du résumé des termes concernées par une entrée de `to_verify` du term sheet
  (coupon, call, put, protection contre les dividendes, notation, séniorité…) ;
- les cases dont la valeur dépend d'une telle entrée (spread ← notation, dividende ←
  protection, recouvrement R ← séniorité), avec le texte en noir sur le jaune ; un menu
  déroulant concerné (mode de conversion ← période de conversion) reçoit un ⚠ devant son
  libellé ;
- les saisies qui t'attendent : coût d'emprunt laissé à 0 ou estimé par la parité
  put-call, prix de marché vide, vol remplacée par la vol historique faute d'options
  listées.

Sous le résumé des termes, **To verify** liste chaque entrée de `to_verify` avec sa
raison, et **Input needed** les saisies manquantes. Le jaune disparaît quand l'entrée est
retirée de `to_verify` ou que la saisie est faite.

---

## 3. Les paramètres : définition, source, calibration

Notation : prix pour 100 de nominal, taux en continu. La dynamique de l'action vue par le
couvreur est `dS/S = (r − q − b) dt + σ dW`. Avec le hedge model, l'action saute de
`−η·S` au défaut.

### 3.1 Marché

| Paramètre | Rôle dans le modèle | Sous-jacent liquide | Sous-jacent peu liquide | Enregistré dans |
|---|---|---|---|---|
| **Spot S** | Valeur de conversion κS | Yahoo (clôture) | Idem, ou prix du jour saisi | snapshot, jeu |
| **Volatilité σ** | Valeur de l'option de conversion. Paramètre dominant. | **Surface calibrée** (calls et puts, jusqu'à 6 échéances avant la maturité de la CB, vols implicites américaines) lue au **prix de conversion** et à l'**horizon** de la CB (premier put, sinon maturité ; plate au-delà de la dernière échéance). Pas d'options Yahoo sur les actions européennes : vol historique | Vol historique (souvent sous-estimée pour la CB), vol d'émetteurs comparables, ou **vol implicite tirée du prix de la CB** | snapshot, jeu |
| **Taux sans risque r** | Actualisation, tendance de l'action | USD : courbe officielle des taux au pair du Trésor américain (1 mois à 30 ans, convertie en taux zéro par bootstrap) ; EUR : courbe AAA Svensson de la BCE (1 mois à 30 ans) ; taux zéro à l'échéance. Repli si injoignable : Treasuries Yahoo (13 semaines, 5, 10 ans) ou 7 échéances BCE. Avec *Rates = Curves*, toute la courbe est utilisée, décalée pour que son taux zéro à l'échéance soit la valeur saisie ici | Idem | snapshot, jeu |
| **Rendement du dividende q** | Tendance r − q − b | Dividendes des 12 derniers mois / spot | Idem, corrigé des annonces | snapshot, jeu |
| **Spread de crédit r_c** | Plancher obligataire, partie cash du TF, intensité de défaut p0 = r_c/(1 − R) | Courbe de la catégorie de notation tirée de FRED : OAS ICE BofA de la catégorie, mis en forme par les six indices par maturité ; spread zéro à l'échéance. Avec *Rates = Curves*, toute la courbe, translatée à la valeur saisie ici | Obligations classiques de l'émetteur (TRACE), CDS, notation + ajustement, ou **spread implicite tiré du prix de la CB** | snapshot, jeu |
| **Coût d'emprunt b** | Tendance r − q − b, comme un dividende supplémentaire. N'affecte pas le plancher. | **Parité put-call** de l'échéance la plus longue avec des puts : `b = max(y − q, 0)` (§ 4.1) | Prime broker ou IB : souvent 2 à 20 %, **décisif** | snapshot (estimation), jeu |
| **Prix de marché** | Comparaison seulement | TRACE, broker | Idem | jeu |

**Ordres de grandeur sur la CB Amazon au 11/12/2026 (TF PDE)** : +1 point de vol ≈ +0,52
de prix. +1 % de coût d'emprunt ≈ −1,0. +1 bp de spread ≈ −0,019.

**Choisir la vol.** Une CB est une option longue, en dehors de la monnaie à l'émission.
La vol implicite *au prix de conversion* et à l'horizon de la CB est donc la bonne
référence : la surface calibrée la lit à cet endroit (`cbresearch.calibration`, note
théorique 11). La vol ATM surestime souvent à cause du skew. La vol historique est un
repli, pas une référence. Le panneau du snapshot affiche la vol de surface, une alerte
*calendar arbitrage* quand les cotations font baisser la variance totale entre deux
échéances, et les lectures sur une seule échéance pour comparaison.

**Le coût d'emprunt par la parité put-call.** Les options cotées se couvrent avec les
mêmes actions : leur prix contient donc le même `q + b`. Pour chaque strike proche de la
monnaie, on cherche le rendement `y` qui égalise les vols implicites américaines du call et
du put (une lecture européenne de cotations américaines prend la prime d'exercice anticipé
du put pour du portage). La médiane sur les strikes est affichée en *Parity q + b* avec sa
dispersion, et `b = max(y − q, 0)`. La parité ne mesure que `r − y` : avec `r` pris sur la
courbe Treasury, l'écart entre le taux de financement des options et les Treasuries se
retrouve dans `y`. Sur un titre facile à emprunter, `y − q` peut donc être légèrement
négatif (Amazon, décembre 2026 : −0,57 %), ce qui n'est pas un coût d'emprunt : il est
ramené à 0. Sur un titre difficile à emprunter, l'estimation donne le bon ordre de
grandeur : à confirmer quand même par une cotation de prime broker.

### 3.2 Hedge model (AFV, défaut de Poisson)

Ces paramètres ne sont publiés nulle part, ni sur EDGAR, ni sur Yahoo, ni sur Bloomberg.
Ce sont des **hypothèses de modèle**. Bloomberg OVCV a des champs équivalents, que
l'utilisateur renseigne lui-même.

| Paramètre | Signification | Valeur par défaut (CB Pricer Arb) | Comment la calibrer |
|---|---|---|---|
| **R, recouvrement** | Fraction récupérée au défaut | Selon la séniorité du term sheet : senior secured 60 %, **senior unsecured 40 %**, subordinated 20 % | Convention CDS ISDA (40 % / 20 %). Études de recouvrement par séniorité. Pour un émetteur en difficulté, prix des obligations proches du défaut. |
| **Base de recouvrement** | R appliqué au nominal (`face`) ou à la composante obligataire (`bond_component`, AFV 4.13–4.14) | `face` | `face` est la convention des CDS et du droit des faillites (créance = nominal + coupons courus). `bond_component` est une variante d'AFV. |
| **η, saut de l'action au défaut** | 1 = l'action tombe à zéro, 0 = l'action ne saute pas (défaut « partiel » d'AFV) | **1** | Observation : au défaut, l'action vaut presque zéro, donc η ≈ 0,9–1. Calibration fine : les puts longs très en dehors de la monnaie intègrent le saut vers zéro, et on calibre η avec σ sur le skew. |
| **α, exposant de l'intensité** | p(S) = p0·(S/S_ref)^α, avec S_ref = prix de conversion. α < 0 : le risque de crédit monte quand l'action baisse, et le Delta monte aussi (*Credit Delta (α model)*). | **0** (intensité constante), ou la valeur desk du term sheet `credit_model.alpha` | Valeur desk dans le term sheet (gardée fixe par l'ajustement joint), ou implicite : *Fit default to smile + spread* l'ajuste sur le skew des options avec σ, tiré vers −1 avec un poids de 0,2, car le smile seul laisse α dans une vallée plate (notes 17 et 19). Valeurs usuelles : −2 à −0,5. |

**Quand ces paramètres comptent.** Pour un émetteur bien noté comme Amazon (AA), le défaut
est lointain : η, R et α changent peu le prix, et TF et hedge model donnent des prix proches.
Pour un émetteur high yield, dont la CB se traite près du plancher obligataire, ils sont
décisifs. α en particulier modifie fortement le delta.

**R et p0 sont liés.** p0 = r_c/(1 − R). À spread fixé, augmenter R augmente l'intensité
de défaut : le prix bouge peu, c'est surtout la répartition entre défaut et recouvrement
qui change. Le paramètre crédit vraiment observable reste le spread.

### 3.3 Réglages numériques

| Paramètre | Recommandation |
|---|---|
| Nœuds d'espace / pas de temps (PDE) | 800 / 500 pour le quotidien. 1600 / 1000 pour vérifier la convergence : l'écart doit être inférieur à 0,01. |
| Pas des arbres N | 1000 ou plus, avec lissage du dernier pas |
| Contraintes PDE (TF) | `implicit` par défaut (AFV, annexe A.1 : problème de complémentarité résolu par pénalisation). `projection` est plus rapide mais moins précis près des frontières d'exercice. |

---

## 4. Valeurs par défaut à la sélection d'une obligation

À chaque changement d'obligation dans CB Pricer Arb :
- modèle TF PDE 800 × 500 ;
- hedge model : η = 1, R selon la séniorité (`rank` du term sheet), α = la valeur desk du term sheet `credit_model.alpha` (0 sans elle), base `face` ;
- coût d'emprunt 0, prix de marché vide, note vide ;
- snapshot le plus récent : il remplit spot, σ, r, q et r_c, et b s'il contient des puts.

Un jeu de paramètres enregistré remplace toutes ces valeurs quand on clique sur **Load**.

---

## 5. Jeux de paramètres

Les jeux sont enregistrés dans `library/params/<id>.json`, un fichier par obligation,
avec plusieurs jeux nommés par fichier (par exemple « base case », « stress crédit »,
« borrow spécial »).

| Bouton | Effet |
|---|---|
| **Load** | Recharge tout : date, marché, prix de marché, modes, modèle et réglages, note, snapshot d'origine |
| **Save** | Écrase le jeu sélectionné, ou fait *Save as…* si aucun n'est sélectionné |
| **Save as…** | Enregistre sous un nouveau nom (demande confirmation si le nom existe déjà) |
| **Delete** | Supprime le jeu (avec confirmation) |

**Contenu d'un jeu** : `valuation_date`, `market` (spot, volatility, rate, dividend_yield,
credit_spread, borrow_cost), `market_price`, `model` (modèle, réglages numériques, η, R,
α, base de recouvrement), `conversion_mode`, `vol_choice`, `snapshot`, `note`, `updated`.

**Règles :**
- choisir un autre snapshot ou un autre type de vol met à jour spot, σ, r, q et r_c, et
  le coût d'emprunt seulement si le snapshot contient des puts (estimation par la parité
  put-call) ;
- les valeurs sont enregistrées telles qu'affichées dans le formulaire, par exemple
  37,3025 % pour σ ;
- le fichier JSON se modifie aussi à la main. Une clé manquante prend sa valeur par
  défaut, une clé inconnue est ignorée ;
- le fichier est versionné avec Git, ce qui garde l'historique de tes hypothèses.

**Bonne pratique** : écrire dans la *note* d'où vient chaque valeur saisie à la main,
par exemple « borrow 3 % : quote IB du 12/12 » ou « α = −1,5 : régression CDS 2 ans ».

---

## 6. Comparaison au marché (riche ou cheap)

Avec un prix de marché, *Price* affiche :
- **Market − model** : positif, l'obligation est *riche* (chère) ; négatif, elle est *cheap* ;
- **Volatilité implicite** : le σ qui redonne le prix de marché, les autres paramètres
  étant fixés. L'écart avec la vol des options est le signal d'arbitrage de volatilité ;
- **Spread implicite** : le r_c qui redonne le prix, σ étant fixé (cherché entre 0 et 30 %).

**On ne peut tirer qu'un seul paramètre implicite d'un seul prix.** La vol implicite
suppose le spread juste, et le spread implicite suppose la vol juste. La pratique des desks
est de fixer le crédit (CDS, obligations classiques, comparables) et de lire la vol
implicite, ou l'inverse pour un émetteur sans options.

**Fit default to smile + spread** (colonne 2, il faut un snapshot avec options)
price les options dans le hedge model avec défaut total. Il ajuste σ, l'intensité de
défaut p0 au prix de conversion et son exposant α sur le smile de l'échéance la plus
proche de l'horizon de l'obligation et sur le spread de crédit de la colonne 3. Il met
ensuite dans le formulaire le modèle *Hedge model PDE*, η = 1, le σ et l'α ajustés, et le
spread p0 (1 − R) (R : la valeur du cadre modèle, 40 % si elle vaut 0). Appuie sur
*Price*. Le panneau de résultats montre l'ajustement : erreur sur le smile face à une vol
plate, et le spread que les options impliquent à elles seules. Pourquoi : dans le hedge
model, une partie de la vol implicite est le saut de défaut ; pricer avec la vol de la
surface et le spread compte donc le risque de défaut deux fois. Le σ ajusté est plus bas
(AMZN 33,6 % contre 35,3 %, ASTS 88,2 % contre 95,6 % au 21/12/2026), et le prix aussi
(ASTS : 91,28 contre 96,57). Note théorique 17. α vient de la valeur desk du term
sheet s'il y en a une ; sinon il est ajusté avec un a priori à −1 (poids 0,2), et le
panneau montre aussi l'ajustement libre pour comparaison, avec la ligne *α source*.

**Credit Delta (α model)** (colonne 2, après *Price*) décompose le Delta de
l'obligation pricée avec le hedge model du formulaire (η, R, α, p0 tiré du spread),
quel que soit le modèle de pricing. Il ajoute une section en tête des résultats :
- les Deltas de TF, du hedge model avec α = 0 et avec α, en actions par obligation et
  en fraction des actions de conversion ;
- la part due à α (le put vendu qui glisse avec l'action) et ∂Δ/∂α ;
- l'intensité de défaut au spot ;
- le hedge du saut au défaut h_J, le hedge à variance minimale h_MV (actions seules),
  et h_J − Δ, le saut qui reste à couvrir par un CDS ou un put.

Hors de la monnaie, la part α domine. MSTR au 11/12/2026 (spot 60, prix de conversion
433, α = −0,43) : Delta de 32,7 % des actions de conversion contre 5,5 % pour TF, avec
∂Δ/∂α = 50 % par −0,5 de α. Note théorique 19.

Avec le choix de volatilité **Heston**, le même bouton ajuste ensemble Heston et une
intensité de défaut constante sur toutes les échéances. Il met ensuite dans le
formulaire le *Monte Carlo*, η = 1, α = 0, les paramètres Heston ajustés et le spread
p (1 − R). Utilise-le plutôt que l'ajustement Heston pur dès que le modèle a des défauts
(note théorique 18). Changer de snapshot ou de choix de volatilité revient à
l'ajustement Heston pur.

**Exemple, CB Amazon au 11/12/2026, prix hypothétique 100** (TF, σ = 37,3 %, r_c = 0,69 %) :

| Coût d'emprunt | Modèle | Market − model | Vol implicite |
|---|---|---|---|
| 0 % | 102,51 | −2,51 (cheap) | 32,45 % |
| 0,5 % | 101,95 | −1,95 (cheap) | 33,49 % |

### 6.1 Couvrir la position (onglet *Hedging*)

Une fois l'obligation valorisée, l'onglet *Hedging* (en bas à droite, après les Greeks)
simule le book **long une obligation, short Δ actions**, rééquilibré chaque jour, semaine
ou mois, sur l'horizon choisi (plafonné à l'échéance) :

| Réglage | Signification | Défaut |
|---|---|---|
| Realised vol | Volatilité de l'action simulée | La vol de pricing (la suit tant qu'on ne tape pas autre chose) |
| Horizon, Paths, Seed | Années simulées, nombre de chemins, graine | 1 an, 2000, 1 |
| Share cost | Coût de chaque transaction sur l'action, en bp du nominal | 0 |
| Hedge ratio | Part du Δ du modèle vendue à découvert | 100 % |
| Funding spread | Payé au-dessus de r sur le financement de l'obligation | 0 |
| Purchase price | Prix payé, coupon couru inclus | CB Pricer Arb : prix de marché + couru s'il est saisi ; sinon le prix du modèle |
| Simulate defaults | Défauts de Poisson du hedge model (PDE hedge model et Monte Carlo seulement) | non |
| Heston world | L'action suit le modèle de Heston calibré, donc la vol réalisée est stochastique ; l'obligation reste valorisée et couverte à la vol de pricing fixe. Demande le choix de volatilité *Heston* ; *Realised vol* n'est alors pas utilisée | non |
| Share drift | Rendement espéré de l'action, une vue sur elle (% par an) | vide : risque-neutre r − q − b |
| Implied vol shock | Variation de la vol implicite à la date du choc, en points de vol (−5 : 5 points de moins) | 0 |
| Shock date | Date du choc, en années | vide : la moitié de l'horizon |
| Realised vol after | Vol réalisée de l'action après la date du choc | vide : inchangée |

La surface de valeur (prix, Δ, Γ au fil du temps) vient d'une seule résolution de PDE : le
PDE du hedge model pour les modèles *Hedge model PDE* et *Monte Carlo*, le PDE TF sinon.
L'onglet affiche le P&L moyen et la vol de point mort ; la **fenêtre de résultats** montre
la valeur du book dans le temps (médiane et bande 5–95 %, actualisées), l'histogramme du
P&L final et le tableau complet : distribution du P&L, scénario de vol s'il y en a un,
attribution (avantage initial, theta, gamma, glissement de rééquilibrage, vega, portage,
coûts, défaut, résidu), sorties
(détenue, conversion, call, put, défaut), vol et mouvement quotidien de point mort.

Lecture :
- vol réalisée = vol de pricing et modèle cohérent : P&L moyen ≈ 0. Avec le modèle TF et un
  spread de crédit, aucun défaut n'est simulé : le spread est gagné en portage (vol de
  point mort sous la vol de pricing) ;
- un achat sous la valeur du modèle apparaît en *initial edge* ;
- vol réalisée au-dessus de la vol de point mort : le gamma bat theta + portage ;
- choc de vol implicite : à la date du choc, l'obligation est réévaluée sur une seconde
  surface résolue à la vol choquée (une résolution de PDE de plus), puis couverte avec son
  Δ ; le saut de la valorisation est la ligne *vega*. Avec *Realised vol after* égale à la
  vol choquée, le P&L moyen vaut à peu près cette ligne vega ; laissée vide, une
  réévaluation que l'action ne justifie pas se reperd en theta et gamma ;
- monde Heston : la vol réalisée est aléatoire et va contre l'action (ρ < 0) ; le
  tableau *Volatility scenario* donne les paramètres de Heston et la vol réalisée à 5 % /
  médiane / 95 % sur les chemins. Compare la dispersion du P&L avec le monde à vol fixe :
  l'écart est le coût de couvrir une vol stochastique avec un Delta à vol fixe (note de
  cours 10) ;
- tendance de l'action : la couverture en delta en retire l'effet de premier ordre, le P&L
  moyen bouge à peine ; la tendance change où finit l'action (bande de valeur du book,
  sorties : une action qui monte convertit ou est rappelée plus tôt).

Exemple (obligation *CALLABLE*, vol de pricing 25 %, sans crédit, 1 an, quotidien, 2000
chemins) : base −0,00 ; +5 points de vol à mi-horizon avec une vol réalisée restée à 25 % :
vega +2,10, P&L moyen +1,47 ; vol réalisée passée à 30 % : +2,05 ; −5 points : vega −2,03,
P&L moyen −1,40 ; tendance +15 % : −0,00.

Théorie : `docs/theory/10_delta_hedging.md` ; bibliothèque et notebook : `cbresearch.hedging`,
notebook 12.

---

## 7. Dividendes : ce qui est modélisé, ce qui ne l'est pas

**Deux modes** (*Dividends* dans la colonne des données de marché) :
- *Continuous yield* : q = dividendes des 12 derniers mois / spot, appliqué sur toute la
  vie de l'obligation. Il est modifiable à la main, par exemple pour mettre un rendement
  *anticipé*.
- *Discrete* : chaque dividende des 12 derniers mois est répété chaque année au même jour
  jusqu'à l'échéance, en montant cash ; l'action chute de D à chaque détachement
  (condition de saut V(S, t⁻) = V(S − D, t⁺) dans les PDE, modèle escrowed dans les
  arbres). q est alors mis à 0. Il faut un snapshot téléchargé depuis la version
  « dividendes discrets » (les anciens gardent le rendement). Note théorique 13.

**Protection contre les dividendes** (`dividend_protection.type` du term sheet), appliquée
quand un snapshot remplit le marché :
- `full` : le ratio de conversion est relevé à chaque dividende (clause américaine
  habituelle CR' = CR0 · SP0 / (SP0 − C)) ; le porteur est compensé, on price avec **q = 0** ;
- `threshold` : seuls les dividendes au-delà du seuil sont compensés ; q est plafonné à
  `threshold_yield`, et chaque dividende discret à `threshold_amount` (ou à sa part du
  seuil annuel) ;
- `none` ou `unknown` : le rendement complet est utilisé (prudent pour le porteur).

**Ce qui manque** (améliorations prévues) :
1. **Prévisions à partir des annonces ou des options.** La projection répète les 12
   derniers mois, sans croissance.
2. **Mécanique exacte de la protection.** Une protection complète est valorisée comme
   « pas de dividende », pas dividende par dividende sur le ratio de conversion (κ comme
   seconde variable d'état).

Pour Amazon, la clause n'a pas encore été lue (`unknown`), mais Amazon ne verse pas de dividende.

---

## 8. Ajouter une obligation à la bibliothèque

Voir [`library/README.md`](../../library/README.md) (en anglais). En résumé :
1. Trouver le 8-K de clôture sur EDGAR : l'indenture est l'Exhibit 4.1.
2. Copier `library/terms/AMZN_0.75_2030.json` et le remplir. Renseigner `rank`
   (séniorité, qui sert à fixer R), `currency` (USD ou EUR), `dividend_protection`, les `calls` /
   `puts` (voir `library/README.md`) et `credit_rating` (catégorie FRED : AAA, AA, A, BBB,
   BB, B, CCC). Lister ce qui reste à vérifier dans `to_verify`.
3. `export SEC_USER_AGENT="Prénom Nom email"` puis `python scripts/fetch_edgar.py <id>`.
4. Ouvrir CB Pricer Arb : l'obligation apparaît dans le menu. Faire *Download today*,
   régler les paramètres, puis *Save as…*.

---

## 9. Limites connues et feuille de route

| Limite | Effet | Prévu |
|---|---|---|
| Déclencheurs appliqués instantanément (sauf en Monte Carlo) | Arbres et PDE ignorent le décompte sur 20 jours sur 30 et le décalage trimestriel ; le modèle Monte Carlo les compte, avec un biais de régression d'environ 0,1 à 0,2 pour 100 | Condition de parité de la conversion contingente |
| Vol locale ou Heston | Vol locale : le long terme est extrapolé, le smile forward s'aplatit (soft call). Heston : Monte Carlo seulement ; avec défaut, intensité constante seulement (α = 0). Arbres et formules fermées gardent un σ plat ; l'ajustement joint du hedge model utilise un seul σ constant sur une échéance | Intensité dépendant de l'action avec Heston |
| Taux déterministes ; courbe de crédit par catégorie de notation | Courbe sans risque tirée des emprunts d'État (Trésor, BCE AAA), pas des swaps OIS (SOFR, €STR) ; courbe de crédit de la catégorie de notation (indices en dollars, aussi pour les émetteurs en euros), pas de l'émetteur ; pas de corrélation taux–action | Courbes de spread CDS ou d'obligations classiques ; modèle de taux court |
| Dividendes discrets répétés à partir des 12 derniers mois ; protection valorisée comme « pas de dividende » | Voir § 7 | Prévisions à partir des annonces ; κ comme variable d'état |
| Coût d'emprunt par la parité put-call, plancher à 0 | Le financement des options se mélange à b | Taux IB via l'API |
| Pas de prix de marché automatique | Saisie manuelle | TRACE |
| Clauses événementielles (cleanup call, put sur changement de contrôle) | Non valorisées ; make-whole sur call valorisé, OPA en scénario (`cbresearch.pricing.events`) | Intensité d'OPA |
| Onglet Hedging : un seul choc de vol déterministe, taux et spread constants | Pas de vol implicite stochastique, ni couverture vega ou crédit | Vol stochastique (Heston) ; scénarios de spread |

---

## 10. Dépannage

| Symptôme | Cause et solution |
|---|---|
| Le raccourci n'ouvre rien | Lire `/tmp/cbresearch-*.log`. Le `.app` doit rester à la racine du projet. |
| *Download today* échoue | Pas de réseau, ou Yahoo a changé son format : mettre à jour avec `pip install -U yfinance` |
| `CERTIFICATE_VERIFY_FAILED` | Python de python.org sans certificats : `pip install certifi` (déjà dans l'extra `market`) |
| La SEC refuse le téléchargement | `SEC_USER_AGENT` absent ou sans email |
| « Implied volatility: outside 1%–200% » | Le prix de marché est hors de portée du modèle (sous le plancher, ou au-dessus de toute vol raisonnable) : vérifier le prix, le spread et le coût d'emprunt |
| « Implied credit spread: outside 0–30% » | Il faudrait un spread négatif (obligation riche) : lire plutôt la vol implicite |
