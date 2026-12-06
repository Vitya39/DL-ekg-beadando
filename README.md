# NJE Mély tanulás gyakorlati beadandó - egyvezetékes EKG felvételek automatikus ritmusosztályozása (pitvarfibrilláció detektálás) PyTorch alapú neurális hálózatokkal.

## 1. Problémadefiníció

* **Megoldandó probléma:** Rövid, egyvezetékes EKG-felvételek besorolása 4 osztályba:
  * `N` – Normál szinuszritmus (Normal)
  * `A` – Pitvarfibrilláció (Atrial Fibrillation/AFib)
  * `O` – Egyéb ritmuszavar (Other rhythm)
  * `~` – Túl zajos, nem értékelhető (Too noisy)
* **Bemenet / kimenet:** 1D EKG idősor (300 Hz) → 4 osztály valószínűségi eloszlása.
* **Gyakorlati jelentőség:** A pitvarfibrilláció a leggyakoribb tartós szívritmuszavar, amely növeli a stroke kockázatát; hordható eszközökön (pl. okosóra) történő szűrése korai diagnózist tesz lehetővé.
* **Adatforrások:**
  * Tanítás / validáció / belső teszt: [PhysioNet/CinC Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/) (`training2017`, 8528 felvétel, AliveCor 300 Hz).
  * Külső teszt (domain shift): Apple Watch EKG export (~512 Hz, CSV) vagy más címkézett nyilvános EKG adatsor.
* **Elsődleges mérőszámok:** Macro F1-score, osztályonkénti Precision / Recall / F1 (kiemelve az `A` osztály Recall értékét), Confusion Matrix, ROC-AUC.

## 2. Adatletöltés és feltáró adatelemzés (EDA)

```powershell
# PhysioNet 2017 training adatsor letöltése a data/raw/ mappába
python scripts/download_data.py

# EDA futtatása parancssorból
python notebooks/01_eda.py
```

## 3. MI-eszközök használatának dokumentálása
