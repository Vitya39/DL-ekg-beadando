# DL-ekg-beadando

*Készítette: Nagy Viktor*

> [!WARNING]
> A projekt csak oktatási céllal készült, diagnosztizálásra nem alkalmazható!

NJE Mély tanulás gyakorlati beadandó — egyvezetékes EKG-felvételek automatikus ritmusosztályozása (pitvarfibrilláció detektálás) PyTorch alapú neurális hálózatokkal, független belső teszteléssel, hibaelemzéssel, Grad-CAM interpretálhatósággal és Apple Watch külső kiértékeléssel.

---

## 1. Problémadefiníció

* **Megoldandó probléma:** Rövid, egyvezetékes (`Lead I`) EKG-felvételek besorolása 4 ritmusosztályba:
  * `N` – Normál szinuszritmus (*Normal*)
  * `A` – Pitvarfibrilláció (*Atrial Fibrillation / AFib*)
  * `O` – Egyéb ritmuszavar (*Other rhythm*)
  * `~` – Túl zajos, nem értékelhető (*Too noisy*)
* **Bemenet / kimenet:** 1D EKG idősor (`300 Hz`-re egységesítve) → 4 osztály valószínűségi eloszlása.
* **Gyakorlati jelentőség:** A pitvarfibrilláció a leggyakoribb tartós szívritmuszavar, amely jelentősen növeli a stroke kockázatát. Hordható eszközökön (pl. okosóra) végzett automatikus szűrése korai felismerést tesz lehetővé, miközben különösen fontos az `A` osztály alacsony False Negative aránya.
* **Adatforrások:**
  * **Tanítás / validáció / belső teszt:** [PhysioNet/CinC Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/) (`training2017`, `8 528` felvétel, AliveCor eszköz, `300 Hz`, `mV`).
  * **Külső teszt (domain shift):** Saját Apple Watch EKG CSV export (`8` felvétel, `512 Hz`, `µV`, I. érzékelő).
* **Elsődleges mérőszámok:** Macro F1-score (osztály-kiegyensúlyozatlanság miatt), Accuracy (80%-os célvonallal), osztályonkénti Precision / Recall / F1, Konfúziós mátrix és One-vs-Rest ROC-AUC.

---

## 2. Adatkészlet és feltáró adatelemzés (EDA)

A részletes feltáró adatelemzés a [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) notebookban található.

* **Felvételek száma és minősége (`REFERENCE-v3.csv`):** `8 528` egyedi felvétel, `0` hiányzó fájl, `0` `NaN`/`Inf` és `0` lapos jel. Minden rekord egységesen `300,0 Hz`-es és `mV` egységű.
* **Javított címkék:** A csomagolt `REFERENCE.csv`-hez képest a frissített `REFERENCE-v3.csv` `148` felvétel címkéjét korrigálta (főként az `O ↔ A` és `O ↔ N` határon).
* **Erősen kiegyensúlyozatlan osztályeloszlás:**
  * `N`: `5 076` (`59,52%`)
  * `O`: `2 415` (`28,32%`)
  * `A`: `758` (`8,89%`)
  * `~`: `279` (`3,27%`)
* **Felvételhossz és amplitúdó:** A hossz `9,05` és `60,95 mp` között mozog (medián `30,0 mp`, átlag `32,5 mp`). A rövid (`<15 mp`) felvételek aránya a `~` (`26,5%`) és `A` (`8,4%`) osztályban lényegesen magasabb, ezért a rövid felvételek eldobása torzítaná az adatsort. A jelszórás `0,032–1,376 mV` (>40× eltérés), a csúcsok `-10,636` és `+8,318 mV` közé esnek, a felvételek ~`28%`-ánál pedig negatív csúcs-aszimmetria (fordított elektródapolaritás) látható.

| Osztályeloszlás | Hosszúság osztályonként | Mintajelek |
| :---: | :---: | :---: |
| ![Osztályeloszlás](reports/figures/eda_class_distribution.png) | ![Hossz eloszlás](reports/figures/eda_duration_by_class.png) | ![Mintajelek](reports/figures/eda_sample_waveforms.png) |

---

## 3. Előfeldolgozás, augmentáció és szivárgásmentes felosztás

Minden adat-előkészítési paraméter a [configs/preprocessing.yaml](configs/preprocessing.yaml) fájlban van rögzítve:

* **Szivárgásmentes felosztás ([split.py](src/ecg_project/splits/split.py)):** Kétlépcsős rétegzett (`stratify`) felosztás **felvétel-szinten (`record_id`)** `seed=42`-vel (`70% / 15% / 15%`):
  * `train`: `5 969` felvétel (`70,0%`)
  * `val`: `1 279` felvétel (`15,0%`)
  * `test`: `1 280` felvétel (`15,0%`) — kizárólag a végső kiértékeléshez használva.
  * Az ablakozás szigorúan a felosztás **után** történik, így azonos felvétel részei sosem kerülnek különböző halmazokba.
* **Jelfeldolgozási lánc ([signal.py](src/ecg_project/preprocessing/signal.py)):**
  1. **Újramintavételezés (`resample_poly`):** külső eszközök (pl. Apple Watch `512 Hz → 300 Hz`) egységesítése anti-aliasing szűréssel.
  2. **Sávszűrés (`0,5–40 Hz`, 4. rendű Butterworth `sosfiltfilt`):** alapvonal-sodródás és nagyfrekvenciás zaj eltávolítása fázistorzítás nélkül.
  3. **Felvételenkénti robusztus normalizálás:** $(x - \text{medián}(x)) / (\text{IQR}(x) + 10^{-6})$, majd vágás `[-10, +10]` közé — így a `µV` / `mV` skálaeltérések és az extrém zajtüskék sem torzítják a modellt.
  4. **Ablakozás:** `9,0 mp` (`2 700` minta) fix ablakméret (minden felvétel belefér zero-padding nélkül). Tanítás közben véletlen `9 mp`-es kivágás, kiértékeléskor `50%`-os átfedésű (`4,5 mp` lépésközű) csúszó ablakok `softmax` valószínűségeinek átlagolása.
* **Tanítóhalmaz-augmentáció ([augment.py](src/ecg_project/preprocessing/augment.py)):** Kizárólag a `train` halmazon aktív (véletlen polaritás-fordítás `p=0,5`, amplitúdó-skálázás `[0,85; 1,15]`, Gauss-zaj `std=0,03`).

---

## 4. Vizsgált modellek és validációs kísérletek (`val`, n = 1 279)

Négy különböző megközelítést és több kontrollált hiperparaméter-kísérletet hasonlítottunk össze kizárólag a `val` halmazon:

1. **Baseline – RandomForest ([baseline.py](src/ecg_project/models/baseline.py), [ecg_features.py](src/ecg_project/features/ecg_features.py)):** `19` kézzel kinyert statisztikai és R-R ritmusjellemző (`StandardScaler` + `200` fa, `class_weight="balanced"`). Top jellemzők: `rr_max`, `iqr`, `rmssd`, `rr_std`, `rr_cv`.
2. **Egyszerű 1D CNN ([cnn1d.py](src/ecg_project/models/cnn1d.py)):** `4` szekvenciális `Conv1d → BatchNorm → ReLU → MaxPool` blokk (`1→32→64→128→256`) + globális átlagolás. Kis receptív mezője miatt alulilleszkedik (*underfitting*), mert nem látja a több másodperces ritmust.
3. **1D ResNet + BiGRU ([resnet_bigru.py](src/ecg_project/models/resnet_bigru.py)):** `1D` reziduális blokkokból álló jellemzőkinyerő (`2 700 → 85` időlépés), majd `2` rétegű kétirányú GRU (`hidden=128`, `grad_clip_norm=1,0`, `label_smoothing=0,05`) és időbeli `mean + max` pooling. Egyszerre kezeli a lokális QRS-morfológiát és a hosszú távú ritmust.
4. **2D Spektrogram + ImageNet ResNet18 ([spectrogram_resnet.py](src/ecg_project/models/spectrogram_resnet.py)):** A `9 mp`-es jelből on-the-fly `STFT` (`0–45 Hz`, `log1p`, `128×128`, 3 csatorna) készül, amelyen kétlépcsős transfer learninget vizsgáltunk (**Feature Extraction** befagyasztott gerinccel vs. **Partial/Full Fine-Tuning** + **SpecAugment**). A teljes finomhangolásnál a 9. epoch után megjelenő enyhe túlilleszkedést (*overfitting*) Early Stoppinggal fogtuk meg.

| Modell / kísérlet (csúszó ablakos `val`) | Val Accuracy | Val Macro F1 | Megjegyzés |
| :--- | :---: | :---: | :--- |
| **Baseline (RandomForest)** | `69,43%` | `0,5859` | Gyors klasszikus referencia |
| **Simple 1D CNN** *(osztály-súlyozással)* | `59,27%` | `0,5693` | Underfitting (rövid látótér) |
| **ResNet18 – Feature Extraction** | `70,45%` | `0,5315` | Befagyasztott ImageNet gerinc |
| **ResNet18 – Partial (`layer3+4`) + SpecAug** | `79,05%` | `0,6920` | Alsó rétegek nélkül gyengébb |
| **ResNet18 – Full Fine-Tuning** | `82,56%` | `0,7537` | `>80%` cél átlépve |
| **1D ResNet + BiGRU (SGD + Aug)** | `82,33%` | `0,7431` | AdamW jobb eredményt ad |
| **1D ResNet + BiGRU (AdamW, no aug)** | `85,14%` | `0,7800` | Augmentáció nélkül enyhébb generalizáció |
| **1D ResNet + BiGRU (AdamW + Aug)** | **`85,38%`** | **`0,7835`** | Legjobb validációs modell |

![Validációs kísérletek összehasonlítása](reports/figures/val_experiments_comparison.png)

---

## 5. Végső kiértékelés a független teszthalmazon (`test`, n = 1 280)

A befagyasztott modellek egyszeri, független teszteredményei (részletesen: [reports/test_evaluation_metrics.json](reports/test_evaluation_metrics.json)):

| Modell | Test Accuracy | Test Macro F1 | Macro ROC-AUC | `N` F1 | `O` F1 | `A` F1 (`A` AUC) | `~` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (RandomForest)** | `66,88%` | `0,5443` | `0,8238` | `0,7817` | `0,4905` | `0,4632` (`0,8506`) | `0,4419` |
| **Simple 1D CNN** | `57,97%` | `0,5214` | `0,7907` | `0,6804` | `0,4675` | `0,4550` (`0,8372`) | `0,4828` |
| **2D Spectrogram ResNet18 (`full_ft`)** | `79,14%` | `0,7019` | `0,9324` | `0,8720` | `0,6352` | `0,7686` (`0,9754`) | `0,5319` |
| **1D ResNet + BiGRU (Győztes)** | **`81,72%`** | **`0,7343`** | **`0,9409`** | **`0,8834`** | **`0,6851`** | **`0,8053` (`0,9776`)** | **`0,5634`** |

* A győztes **1D ResNet + BiGRU** átlépte a **80%-os** pontossági célt (`81,72%`) független teszthalmazon, kiemelkedő **`0,9409` Macro ROC-AUC** értékkel.
* A pitvarfibrilláció (`A`, `n=113`) osztályban **`80,53%` Precision és Recall** (`F1 = 0,8053`, `ROC-AUC = 0,9776`) született, és mindössze **3** valódi `A` esetet tévesztett össze `N`-nel.

| Teszt modell-összehasonlítás | Konfúziós mátrix (1D ResNet + BiGRU) | OvR ROC-görbék (1D ResNet + BiGRU) |
| :---: | :---: | :---: |
| ![Teszt összehasonlítás](reports/figures/test_model_comparison.png) | ![Konfúziós mátrix](reports/figures/test_confusion_matrix_best.png) | ![ROC görbék](reports/figures/test_roc_curves_best.png) |

---

## 6. Hibaelemzés és interpretálhatóság (Grad-CAM)

### Hibaelemzés ([error_analysis.py](src/ecg_project/evaluation/error_analysis.py), [reports/error_analysis_summary.json](reports/error_analysis_summary.json))
* A `1 280` tesztrekordon összesen `234` tévesztés (`18,28%`) fordult elő.
* **Leggyakoribb tévesztési párok:** `O → N` (`118` db, a hibák `50,4%`-a), `N → O` (`44`, `18,8%`), `O → A` (`18`, `7,7%`), `A → O` (`17`, `7,3%`), `~ → N` (`17`, `7,3%`) — szorosan tükrözi a kardiológusok által is javított `O ↔ N` és `O ↔ A` határterületeket.
* **Hibaarány felvételhossz szerint:** `<15s`: `15,9%` (`n=63`), `15–35s`: `17,4%` (`n=1 024`), `35–45s`: `21,1%` (`n=38`), `>45s`: `24,5%` (`n=155`). A hosszabb felvételekben gyakrabban fordulnak elő átmeneti vagy vegyes szakaszok.
* A legmagabiztosabb tévedések (pl. `A08320`: `O → A`, `96,8%`) jellemzően szabálytalan vagy határeseti ritmusok.

| Hibaarány hossz szerint | Magas konfidenciájú tévesztések |
| :---: | :---: |
| ![Hibaarány hossz szerint](reports/figures/error_analysis_by_duration.png) | ![Magas konfidenciájú hibák](reports/figures/error_analysis_examples.png) |

### Grad-CAM ([gradcam.py](src/ecg_project/explainability/gradcam.py))
* **1D Grad-CAM (`ResNetBiGRU.encoder[-1]`):** Az `N`/`O`/`A` példákon a QRS-komplexumokra és a csúcsok közötti ritmusátmenetekre fókuszál, a `~` osztálynál pedig a zajos szakaszokra.
* **2D Grad-CAM (`SpectrogramResNet18.layer4`):** Jól elkülöníti az alacsony–közepes (`~1–25 Hz`) ritmusoszlopokat a szórt frekvenciás zajfoltoktól.

| 1D Grad-CAM (1D ResNet + BiGRU) | 2D Grad-CAM (Spectrogram ResNet18) |
| :---: | :---: |
| ![1D Grad-CAM](reports/figures/gradcam_1d_examples.png) | ![2D Grad-CAM](reports/figures/gradcam_2d_examples.png) |

---

## 7. Külső tesztelés (Apple Watch) és interaktív webes felület

Az Apple Health-ből exportált `8` db `Szinuszritmus` (`N`) osztályozású, `512 Hz`-es (`µV`) magyar formátumú felvételen lefuttatva az összes modellt ([apple_watch.py](src/ecg_project/data/apple_watch.py), [inference.py](src/ecg_project/evaluation/inference.py)):

| Modell | Egyezés Apple címkével (`N`) | Átlagos `P(N)` | Domain shift viselkedés |
| :--- | :---: | :---: | :--- |
| **1D ResNet + BiGRU** | **8 / 8 (`100%`)** | **`89,8%`** | Magabiztosan általánosít eltérő eszközre |
| **2D Spectrogram ResNet18** | **8 / 8 (`100%`)** | **`87,7%`** | Stabil idő–frekvencia reprezentáció |
| **Baseline (RandomForest)** | 8 / 8 (`100%`) | `46,8%` | Eltalálja, de alacsony konfidenciával |
| **Simple 1D CNN** | 5 / 8 (`62,5%`) | `49,2%` | Érzékeny a hardver- és szűrésbeli eltérésre |

![Apple Watch modell-valószínűségek](reports/figures/apple_watch_model_probs.png)

### Interaktív Streamlit alkalmazás (`app.py`)
A [app.py](app.py) két élő bemeneti forrással teszi kipróbálhatóvá mind a 4 modellt:
1. **Apple Watch CSV feltöltése:** tizedesvesszős (magyar) és tizedespontos (angol) Apple Health CSV-k élő feldolgozása (`512 Hz → 300 Hz`), személyes adatok nélkül.
2. **PhysioNet teszthalmaz (`test`):** a független `test` felosztás (`1 280` rekord) böngészése osztályszűrővel (`A`, `N`, `O`, `~`) és élő modellkiértékeléssel + opcionális 1D/2D Grad-CAM-mel.

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## 8. Korlátok, torzítások és adatvédelem

* **Oktatási célú rendszer:** A projekt nem orvostechnikai eszköz és nem alkalmas klinikai diagnózisra.
* **False Negative kockázat és osztályhatár:** Pitvarfibrilláció (`A`) esetén a kihagyott esetek klinikai kockázata magasabb, és a felvételek ~`15%`-át a háló `O`-val keveri össze.
* **Külső teszt korlátja (domain shift):** A rendelkezésre álló 8 Apple Watch felvétel kizárólag `Szinuszritmus` (`N`) osztályba tartozik, így valós okosórás pitvarfibrillációs (`A`) felvételeken történő mérés jövőbeli továbbfejlesztési irány.
* **Adatvédelem (PII-mentesség):** Az [apple_watch.py](src/ecg_project/data/apple_watch.py) parser figyelmen kívül hagyja a személyes fejlécmezőket (`Név`, `Születési dátum`, `Rögzítés dátuma`), kizárólag a technikai metaadatokat és az EKG-jelsort dolgozza fel. A nyers/külső adatok (`data/`), modell-checkpointok (`checkpoints/`) és a `reports/apple_watch_predictions.json` ki vannak zárva a `.gitignore`-ban.

---

## 9. Projektstruktúra és reprodukálhatóság

```text
DL-ekg-beadando/
├── app.py                  # Streamlit webes felület
├── configs/                # YAML konfigurációk (preprocessing, modellek, kísérletek)
├── data/                   # (git-ből kizárva) raw/, processed/, external/
├── notebooks/              # Feltáró adatelemzés (01_eda.ipynb)
├── reports/figures/        # Generált ábrák, tanulási görbék, CM, ROC, Grad-CAM
├── scripts/                # Futtatható CLI scriptek
├── src/ecg_project/
│   ├── data/               # PhysioNet WFDB, Apple Watch CSV, PyTorch Dataset
│   ├── preprocessing/      # Resampling, bandpass, robust normalizálás, ablakozás, augmentáció
│   ├── splits/             # Rétegzett felvétel-szintű train/val/test felosztás
│   ├── features/           # Kézi statisztikai és RR-jellemzők baseline modellhez
│   ├── models/             # RandomForest baseline, SimpleEcgCNN, ResNetBiGRU, SpectrogramResNet18
│   ├── training/           # CUDA tanítási ciklus, osztálysúlyok, learning curve ábrák
│   ├── evaluation/         # Metrikák, ROC-AUC, tesztkiértékelés, hibaelemzés, inferencia
│   └── explainability/     # 1D és 2D Grad-CAM számítás és vizualizáció
├── tests/                  # Pytest egységtesztek
├── pyproject.toml          # Csomagmetaadatok és ruff beállítások
└── requirements.txt        # Rögzített Python 3.13.5 függőségek
```

### Környezet beállítása és teljes futtatási sorrend

```powershell
# 1. Virtuális környezet létrehozása a gyökérmappában (Python 3.13)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Függőségek telepítése (meglévő Python 3.13 környezetben venv nélkül is futtatható)
pip install -r requirements.txt

# 2. Adatok letöltése és train/val/test felosztás
python .\scripts\download_data.py
python .\scripts\prepare_splits.py

# 3. Modellek tanítása és validációs kísérletek
python .\scripts\train_baseline.py
python .\scripts\train_cnn1d.py
python .\scripts\train_resnet_bigru.py
python .\scripts\train_spectrogram_resnet18.py
python .\scripts\run_experiments.py

# 4. Végső tesztkiértékelés, hibaelemzés, Grad-CAM és Apple Watch teszt
python .\scripts\evaluate_test.py
python .\scripts\analyze_errors.py
python .\scripts\run_gradcam.py
python .\scripts\predict_apple_watch.py

# 5. Interaktív webes felület
.\.venv\Scripts\streamlit.exe run app.py
```

---

## 10. MI-eszközök használatának dokumentálása

* **Használt eszköz:** Antigravity (Google DeepMind) — mentorálás, projekttervezés, moduláris forráskód (`src/ecg_project/`, `scripts/`, `app.py`), `pytest` egységtesztek és vizualizációs függvények kialakítása.
* **Ellenőrzés és megértés:** Minden előfeldolgozási döntés (szivárgásmentes felosztás, 9 mp-es ablakozás, `sosfiltfilt`, robusztus skálázás), hálózati architektúra (`SimpleEcgCNN`, `ResNetBiGRU`, `SpectrogramResNet18`), kísérleti eredmény (underfitting / overfitting, Feature Extraction vs. Fine-Tuning) és végső teszt/hibaelemzési eredmény emberi felülvizsgálattal, reprodukálható YAML konfigokkal és automatizált tesztekkel lett ellenőrizve.
