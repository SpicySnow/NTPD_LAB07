# Laboratorium 07 - Monitoring modelu ML w produkcji

## 1. Cel cwiczenia
Celem cwiczenia bylo przygotowanie prostego monitoringu modelu ML, porownanie danych historycznych i produkcyjnych, wykrycie driftu danych oraz analiza jakosci predykcji z uzyciem biblioteki Evidently.

W rozwiazaniu wykorzystano:
- Python
- pandas
- scikit-learn
- RandomForestClassifier
- Evidently
- syntetyczne dane klasyfikacyjne

---

## 2. Przygotowanie srodowiska

Projekt ma wlasny plik `pyproject.toml`, dlatego po sklonowaniu repozytorium mozna uruchomic go osobno:

```bash
git clone <adres_repozytorium>
cd NTPD_LAB07
uv sync
```

Uruchomienie monitoringu:

```bash
uv run python monitoring.py
```

---

## 3. Dane historyczne i produkcyjne

W cwiczeniu wygenerowano dwa zbiory danych:
- zbior referencyjny, reprezentujacy dane historyczne,
- zbior produkcyjny, reprezentujacy nowsze dane z produkcji.

Do generowania danych uzyto `make_classification`
- 6 cech numerycznych,
- 2 klasy,
- kontrolowane przesuniecie kilku cech w zbiorze produkcyjnym.

W zbiorze produkcyjnym przesunieto:
- `feature_0`,
- `feature_2`,
- `feature_4`.

Dzieki temu mozna zaobserwowac zmiane rozkladu cech pomiedzy danymi historycznymi i produkcyjnymi.

---

## 4. Model ML

Jako model wybrano **RandomForestClassifier**.

Parametry modelu:
- `n_estimators=150`,
- `max_depth=6`,
- `random_state=122331`.

Model zostal wytrenowany na danych referencyjnych. Nastepnie wykonano predykcje dla:
- danych referencyjnych,
- danych produkcyjnych.

Do obu zbiorow dodano kolumne:
- `prediction`.

---

## 5. Wstepna analiza danych

Po uruchomieniu skryptu dane sa zapisywane do katalogu `data/`:
- `reference_data.csv`,
- `production_data.csv`.

Rozmiary danych:

| Zbior | Liczba rekordow | Liczba kolumn |
|---|---:|---:|
| referencyjny | 700 | 8 |
| produkcyjny | 350 | 8 |

Kolumny:
- `feature_0` ... `feature_5`,
- `target`,
- `prediction`.

---

## 6. Raporty Evidently

Skrypt generuje dwa raporty HTML w katalogu `reports/`:

```text
reports/data_drift_report.html
reports/classification_quality_report.html
```

Raport `data_drift_report.html` sluzy do oceny driftu danych.

Raport `classification_quality_report.html` sluzy do oceny jakosci klasyfikacji na danych referencyjnych i produkcyjnych.

---

## 7. Wyniki

Po uruchomieniu skryptu dodatkowo zapisywany jest plik:

```text
reports/summary.json
```

Zawiera on:
- metryki modelu dla danych referencyjnych,
- metryki modelu dla danych produkcyjnych,
- spadek accuracy,
- liste cech z wykrytym przesunieciem sredniej.

Uzyskane metryki:

| Zbior | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| referencyjny | 0.9643 | 0.9654 | 0.9626 |
| produkcyjny | 0.3857 | 0.3778 | 0.3977 |

Spadek accuracy:

```text
0.5786
```

Wlasna prosta analiza przesuniecia srednich wskazala cechy:

| Cecha | Srednia referencyjna | Srednia produkcyjna | Przesuniecie w odchyleniach std |
|---|---:|---:|---:|
| `feature_3` | -0.7271 | 0.1095 | 0.5222 |
| `feature_4` | 0.7393 | -0.3473 | 0.6810 |
| `feature_5` | 0.6651 | -0.3633 | 0.6336 |

Interpretacja:
- widoczny jest data drift w rozkladzie czesci cech,
- jakosc predykcji na danych produkcyjnych spadla znaczaco,
- tak duzy spadek metryk moze oznaczac concept drift albo niedopasowanie modelu do nowych danych,
- model powinien zostac ponownie wytrenowany na nowszych danych.

---

## 8. Sugerowane dzialania

- Monitorowac rozklady cech po kazdej nowej partii danych produkcyjnych.
- Porownywac metryki modelu na danych historycznych i produkcyjnych.
- Przy duzym spadku jakosci przygotowac retraining modelu.
- Zbierac prawdziwe etykiety produkcyjne, aby odroznic data drift od concept drift.
- Ustalic prog alarmowy dla spadku accuracy lub liczby cech z driftem.

---

## 9. Wnioski

- Evidently pozwala wygenerowac czytelne raporty monitoringu modelu ML.
- Porownanie danych referencyjnych i produkcyjnych pomaga wykryc data drift.
- Analiza jakosci predykcji pozwala ocenic, czy model nadal dziala poprawnie.
- Widoczny spadek jakosci moze oznaczac potrzebe ponownego trenowania modelu.
- Raport HTML ulatwia przedstawienie wynikow w sprawozdaniu.
