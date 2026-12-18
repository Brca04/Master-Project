# DINOv2: linear probe + kNN (kolegin dio)

Bruno radi **fine-tuning** (`start_windows.bat`) i **SVM** (`start_mac.sh`).
Tvoj dio su **linear probe** i **kNN** na *zamrznutim* DINOv2 značajkama. Za to služe:

| Datoteka | Što je |
|---|---|
| `start_partner_windows.bat` | **Start na Windowsima**: dvoklik. Prvi put sve instalira, poslije otvara izbornik |
| `start_partner_mac.sh` | **Start na Macu / Linuxu**: `bash start_partner_mac.sh` |
| `probe_knn_dinov2.py` | Skripta: ekstrakcija značajki, linear probe i kNN |
| `probe_knn_dinov2.ipynb` | Isti kod korak po korak, s objašnjenjima i grafovima (točnost u ovisnosti o k, najbliži susjedi) |
| `run_partner.ps1` / `run_partner.sh` | Pokreće sve skupove podataka (te skripte poziva izbornik) |
| `collect_results.py` | Spaja rezultate svih metoda u jednu tablicu za PDF |

## 1. Prvo pokretanje

1. Treba ti Python 3.10–3.12 (s python.org; na Windowsima označi *Add python.exe to PATH*) i git.
2. Kloniraj repo:
   ```
   git clone https://github.com/Brca04/Master-Project.git
   cd Master-Project/dinov2
   ```
3. **Windows:** dvoklik na `start_partner_windows.bat`. **Mac:** `bash start_partner_mac.sh`.
   Prvi put se napravi `.venv` i instalira PyTorch: verzija za CUDA ako imaš NVIDIA grafičku, inače verzija za CPU / Apple GPU.
4. U izborniku najprije odaberi **1 (Smoke test)**. Traje oko minute i provjerava radi li sve.

## 2. Skupovi podataka

CIFAR-10, CIFAR-100 i Imagenette skidaju se sami u `data/`.

**ImageNet-30 se skida ručno:** u [VIBE README-u, odjeljak Data Preparation](https://github.com/ivansabolic/VIBE#%EF%B8%8F-datapreparation)
klikni link "here" (FER SharePoint, prijava FER računom) i skini `imagenet_subset.tar.gz` u `dinov2/data/`. Zatim:
```
cd data
tar -xzf imagenet_subset.tar.gz
```
Na kraju mora postojati `data/imagenet-30/train/…` i `data/imagenet-30/test/…`. Ako se raspakirana mapa drukčije zove, preimenuj je u `imagenet-30`.
Ako ImageNet-30 nedostaje, skripte ga samo preskoče.

## 3. Pokretanje

U izborniku odaberi **3 (All datasets)**. Za svaki skup podataka:
1. **ekstrakcija značajki**: svaka slika jednom prođe kroz zamrznuti ViT-B/14 i rezultat se sprema u `features/`. To je jedini spori dio.
2. **linear probe + kNN** za CLS i CLS+avg značajke, svaki s 3 seeda. Seed mijenja validacijski split i inicijalizaciju probea.

Okvirno vrijeme za sve skupove:

| Hardver | Ekstrakcija (jednom) | Probe + kNN |
|---|---|---|
| NVIDIA GPU | ~15–30 min | ~10–20 min |
| Apple M-serija (mps) | ~1–2 h | ~15–30 min |
| samo CPU | nekoliko sati | ~30–60 min |

Ako se prekine, pokreni ponovno: značajke su spremljene, pa ekstrakcija drugi put traje sekunde.

**Validacija:** hiperparametri (lr i weight decay za probe; k i način glasanja za kNN) biraju se na 10 % *trening* skupa,
a test skup se koristi samo jednom, za konačni broj. Za graf "točnost u ovisnosti o k" spremamo test točnost za sve k
(`runs_partner/*.json`, ključ `knn_test_by_k_for_plots_only`), ali je ne koristimo za izbor k.

## 4. Rezultati i slanje na GitHub

* `results/summary_probe_knn.csv`: jedan red po (metoda, skup podataka, značajke, seed)
* `runs_partner/*.json`: svi detalji, uključujući točnosti na validaciji za svaki hiperparametar
* izbornik **5** ispisuje tablicu svih metoda (tvoje + Brunove) i sprema je u `results/final_table.md`

Kad završiš:
```
git add results/summary_probe_knn.csv runs_partner
git commit -m "Linear probe + kNN results"
git pull
git push
```
Tvoji rezultati idu u zasebne datoteke, pa nema konflikata s Brunovima.
Mapa `features/` (velike `.npz` datoteke) ne ide na GitHub. Ako je Bruno zatreba, pošalji mu je drugim putem.

## 5. Ideje za izvještaj

* Linear probe naspram fine-tuninga: koliko točnosti dobivamo treniranjem cijele mreže (~35 min po runu) u odnosu na linearni sloj (sekunde)?
* kNN bez ikakvog treniranja: koliko zaostaje za linear probeom? To pokazuje koliko su klase "grupirane" u prostoru značajki.
* CLS naspram CLS+avg: pomaže li dodavanje prosjeka patch tokena (to je postavka iz DINOv2 članka)?
* CIFAR (32×32 slike povećane na 224) naspram Imagenette i ImageNet-30 (prave slike, klase iz ImageNeta): gdje su zamrznute značajke najbolje i zašto?
