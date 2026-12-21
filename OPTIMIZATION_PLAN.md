# Plan d'Optimisation ChonkStream & Architecture Hybride (C++/CUDA + Rust)

> **Cible** : Passer ChonkStream (`nc.exe` 1.0.1, Mistral 5 Nano 95B-A7B) d'une baseline mesurée de **73,85 tok/s** vers **~95–110+ tok/s en `B = 1`** (100 % bit-identique), puis **~130–190+ tok/s avec MTP spéculatif lossless** (selon le taux d'acceptation mesuré en Phase 0).  
> **Document de référence** : prêt à être exécuté séquentiellement par un orchestrateur d'ingénierie, avec portes de vérification strictes à chaque étape.

---

## 1. Contexte, Machine de Référence & Baseline Mesurée

### Matériel & Environnement vérifiés
- **OS** : Windows 11 Famille (build 26300), PowerShell 5.1 (pas de `&&`/`||`, utiliser `;` et `$ErrorActionPreference = 'Stop'` + `$LASTEXITCODE`).
- **GPU** : NVIDIA GeForce **RTX 5070 Ti 16 Go** (`sm_120`, 70 SMs, **896 Go/s** GDDR7 pic, 48 Mo L2, pilote **621.47**, WDDM, conduit aussi l'affichage).
- **CPU** : **AMD Ryzen 7 9800X3D** (8 cœurs / 16 threads, Zen 5, AVX-512 F/BW/VL/VBMI/VNNI, **96 Mo 3D V-Cache L3**, DDR5-6000 ~56–64 Go/s FCLK).
- **RAM** : **31,1 GiB** utilisables.
- **Stockage** :
  - `D:\` : **Samsung SSD 990 PRO 1 To NVMe** (6,5–6,6 Go/s séquentiel, **`0,63 ms`** par miss isolé 3,34 Mo en 12 morceaux, **`0,88 ms`** non splitté).
  - `C:\` : Sandisk PC SN5100S 1 To NVMe (système + toolchain `C:\nc-tc`).
- **Toolchain** : `C:\nc-tc` (`llvm-mingw` clang **23.1.8** UCRT64, `-O3 -march=znver5 -std=c++20 -static`, NVRTC **12.9.86**, Python 3.14 venv avec `numpy`).
  - Compilation + packaging `dist\` : **~12 s** :
    ```powershell
    $ErrorActionPreference = 'Stop'
    Set-ExecutionPolicy -Scope Process Bypass
    Set-Location d:\mistral
    $env:NC_TC = 'C:\nc-tc'
    . .\env.ps1
    & .\build.ps1 nc -Jobs 8
    & .\tools\make_dist.ps1
    ```
- **Modèle & fichiers dérivés** :
  - Checkpoint : `D:\models\nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 63,3 Go, identité `47fbbe6b05bf0f99`, layout `94407b9d27590a24`).
  - Expert file : `d:\mistral\data\experts.ncx` (49,63 Go, **14 848 records** = 28 ordinaux trunk + **ordinal 28 MTP**, probe `67216ff1f8f09071`, `VERIFY OK`).
  - Usage file chaud de référence (8 teaching runs) : `d:\mistral\bench\results\vs-pote-21gb-coldwarm\work\usage_warm.bin`.

### Baseline mesurée (`vs-pote-21gb-gen`, `--ram-gb 21 --vram-reserve-mb 256`, 8 convs, 256 tokens)
Configuration : `2 720` experts en VRAM, `6 746` en RAM épinglée (total `9 466 / 14 336`), `data\experts.ncx` actif, `--pack12 on`, `--kv fp8`, `--sched d`, `--rank-sum on`, `--lookahead 6`, `--miss-split 12`.

| Prompt | Vitesse (tok/s) | `tot_ms` | `gpu_q` | `sync_a` | `route+la` | `cpu_exp` *(eval / wait)* | `logits` | Misses/tok | Hash déterminisme |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `code` | **69,02** `[68,79–69,25]` | 14,49 | 2,52 | 2,81 | 0,75 | 6,07 *(4,93 / 1,59)* | 2,08 | 4,8 | `9e07a74059013670` |
| `fr` | **73,48** `[73,37–73,60]` | 13,61 | 2,37 | 2,88 | 0,60 | 5,33 *(4,31 / 1,08)* | 2,11 | 3,6 | `4d255390b10585ee` |
| `math` | **74,03** `[73,85–74,21]` | 13,51 | 2,41 | 3,02 | 0,61 | 5,22 *(4,31 / 1,24)* | 2,07 | 3,7 | `b977da110b2a9deb` |
| `story` | **78,30** `[78,12–78,68]` | 12,77 | 2,00 | 4,10 | 0,42 | 3,89 *(3,07 / 0,86)* | 2,12 | 2,7 | `7539f18f5f09271c` |
| **Médiane globale** | **73,85** | **13,54** | — | — | — | — | — | **3,6** | *(p50 `13,00` / p99 `20,75` ms)* |

*(Note : les sous-chiffres `ms_eval` + `ms_wait` proviennent de `provider.finish` dans les logs stdout sur l'ensemble prompt + génération.)*

### Règles d'or & Invariants non négociables
1. **Un seul flux CUDA FIFO (`Stream 0`)** pour tout le moteur et le tiering ([docs/DESIGN.md](docs/DESIGN.md)). L'ordre des copies promotion/éviction, la réutilisation des slots slab et la cohérence des tampons *host-mapped* reposent exclusivement sur cet invariant.
2. **Arithmétique canonique (`src/cpu/canon.h` + `--rank-sum on`)** :
   - **Phases 1 et 2** : toute optimisation DOIT rester **100 % bit-identique** (mêmes **4 hashs** `code/fr/math/story` que la baseline ci-dessus + `build.ps1 check` 11/11 PASS + `t_canon` / `t_gexpert` / `t_tier` / `nc check` selon les fichiers touchés).
   - **Phase 3 (MTP)** : la vérification par le tronc DOIT être **100 % lossless** (même distribution cible que sans MTP ; sortie strictement identique token pour token en `--temp 0` entre `--mtp off` et `--mtp on`).
3. **Protocole A/B strict** :
   - Créer une branche Git dédiée (`git checkout -b perf/roadmap`) avant la première modification.
   - **1 optimisation (ou lot cohérent et isolable) = 1 commit Git** + **drapeau CLI/option** permettant un rollback/A-B propre pour les changements structurels (`--cuda-graph on|off`, `--head-split on|off`, `--l3-warm on|off`, `--mtp on|off`).
   - Mesurer systématiquement avant/après avec la commande canonique :
     ```powershell
     powershell -NoProfile -ExecutionPolicy Bypass -File d:\mistral\bench\run_bench.ps1 `
         -Profile standard -Engine d:\mistral\dist\nc.exe -Checkpoint D:\models\nano `
         -ExpertFile d:\mistral\data\experts.ncx -Python C:\nc-tc\venv\Scripts\python.exe `
         -RamGb 21 -RamMarginGb 1.5 -EngineArgs '--vram-reserve-mb 256' `
         -Scenarios gen `
         -UsageFile d:\mistral\bench\results\vs-pote-21gb-coldwarm\work\usage_warm.bin `
         -OutDir d:\mistral\bench\results\<nom-du-run>
     ```
   - Rejeter ou `git revert` tout changement qui régresse la médiane ou apporte un gain inférieur au bruit de mesure (~1 %), sauf fix de bug prouvé.
4. **Piste écartée (ne PAS poursuivre)** :
   - **Pruning lossless des unités cachées all-zero** (mentionné dans `docs/PERFORMANCE.md`) : mesuré directement sur 448 vrais experts de `D:\models\nano` / `data\experts.ncx` → `W1` rows nulles `0,00 %`, `W2` cols nulles `15,9 %` en couche 0 mais **`~0,0 %` des couches 10 à 27**, soit seulement **1,89–2,03 %** au total (entropie MXFP4 : `3,89 / 4,0` bits, quasi incompressible). ROI insuffisant.

---

## 2. Analyse & Décision d'Architecture : Cœur C++/CUDA + Orchestration Rust

### Question évaluée
Faut-il migrer l'orchestration de ChonkStream en **Rust** en gardant les noyaux de calcul en **C++/CUDA** ?

### Verdict technique : **NON dans le hot-path · OUI (en Phase 4 optionnelle) au niveau requête/session**

| Critère | Hot-path (`Engine::step`, `Tiers`, `ek::Pool`, `gpu::*`) | Couche produit (`serve`, HTTP/OpenAI, SSE, tool calling, TUI, HF downloader) |
|---|---|---|
| **Gain de vitesse** | **0 %** — `rustc` et `clang++ 23.1.8` utilisent le **même backend LLVM** (`-march=znver5`). Chaque bloc MoE dure ~480 µs ; la FFI `extern "C"` casserait même l'inlining/LTO. | **0 %** (hors chemin critique : 1 appel FFI par token ou requête < 50 ns = **0,0004 %** d'un token). |
| **Couplage système** | Très fort : `nvcuda.dll` + mémoire *host-mapped* (`wait_flag`) + Windows IOCP *overlapped* + `VirtualLock` + spin AVX-512 + point d'entrée PE custom (`-Wl,--entry=nc_cpucheck_entry`). | Faible : frontière propre `extern "C"` (~10 fonctions stables). |
| **Sécurité / robustesse** | Risque élevé de régressions en réécrivant ~3 500 lignes déjà couvertes (`tier.cpp` 113 Ko, `t_tier.cpp` 243 Ko, `engine.cpp` 79 Ko), sans réduire le nombre de blocs `unsafe` (Win32 + CUDA + intrinsics). | **Très fort gain** : sûreté mémoire sur le parsing JSON/HTTP/UTF-8 hostile, écosystème `tokio`/`axum`/`serde`, gestion propre de l'annulation, auth, file de requêtes. |
| **Toolchain & maintenance** | `cargo`/`rustup` non installés ; rupture totale de compatibilité avec les mises à jour upstream de `Straull/ChonkStream`. | Cible Rust **`x86_64-pc-windows-gnullvm`** réutilise directement `C:\nc-tc\llvm-mingw\bin\clang.exe` (**aucun Visual Studio MSVC requis**). |

### Décision retenue
1. **Phases 0 → 3 en 100 % C++20 / CUDA / AVX-512** pour capturer tout le gain de performance réel (CUDA Graphs, L3 3D V-Cache, Split-p12 head, MTP spéculatif `B=2..4`).
2. **Phase 4 (optionnelle et découplée)** : une fois les perfs validées, exposer une API C grossière `chonk_core` et construire la couche produit en Rust (`x86_64-pc-windows-gnullvm`).

---

## 3. Phase 0 — Mesures Empiriques Préalables (Go/No-Go MTP, ~10 min)

**Objectif** : connaître les **vrais** taux d'acceptation `E[a]`, le coût mesuré de `MtpHead`, et l'union réelle d'experts `U(B)` avant d'écrire une seule ligne de la Phase 3.

1. **Compiler `t_mtp.exe`** :
   ```powershell
   $ErrorActionPreference = 'Stop'; Set-ExecutionPolicy -Scope Process Bypass; Set-Location d:\mistral
   $env:NC_TC = 'C:\nc-tc'; . .\env.ps1
   & .\build.ps1 t_mtp -Jobs 8
   ```
2. **Générer les fichiers `MTPG`** (256 tokens sur `code`, `fr`, `story`, `math`) dans `d:\mistral\build\mtp_eval\` via `build\t_mtp.exe --gen D:\models\nano <name> <effort> 256 <out.bin> @bench\prompts\<name>.txt`.
3. **Mesurer l'acceptation & le coût du draft head** :
   - `build\t_mtp.exe --accept D:\models\nano --kv fp8 --K 3 build\mtp_eval\code.bin build\mtp_eval\fr.bin build\mtp_eval\story.bin build\mtp_eval\math.bin`
   - `build\t_mtp.exe --bench D:\models\nano ...`
   - Relever : `a_1, a_2, a_3`, `G_1, G_2, G_3` (greedy + estimation `T=1, min_p=0.005`), la table du **confidence gate** `p(d1) >= {0.3, 0.5, 0.7, 0.9}`, et le coût de `draft(1..3)` et `catch-up`.
4. **Mesurer l'union réelle d'experts `U(B)` (`B = 1, 2, 3, 4`)** :
   - Enregistrer `--route-log` via `dist\nc.exe run` sur les 4 prompts (avec `usage_warm.bin` copié en scratch).
   - Écrire un script Python dans `build\mtp_eval\union_stats.py` qui calcule par bloc MoE (et total /28 couches) le nombre moyen d'experts uniques demandés sur une fenêtre glissante de `B = 1, 2, 3, 4` tokens consécutifs (et estime les misses SSD uniques).
5. **Critère Go/No-Go Phase 3** :
   - Calculer la projection `G_d / C_d` pour `d = 1, 2, 3` (avec draft head rapide `0,14–0,55 ms/draft`, dense GPU `9,3 / 9,7 / 10,3 ms`, CPU/SSD multiplié par `U(B)/U(1)`).
   - Choisir la profondeur par défaut `K` (probablement `2` ou `1`, avec ou sans confidence gate sur `p(d1)`) et consigner les chiffres en annexe de ce fichier.

---

## 4. Phase 1 — Quick Wins « Bugs & Gaspillage Pur » (100 % bit-identique)

**Cible** : `73,85 → ~82–88 tok/s` (`−1,5 à −2,5 ms/tok`). Aucun changement d'algorithme ni de précision.

### 1.1 Overhead hôte GPU & routage
- **`src/gpu/small.cpp:303-397` (`resn_impl`, `add_rmsnorm`, `moe_sum_rmsnorm`)** :
  - Actuellement, `strf(...)` et `std::vector<std::string>` sont construits **avant** le check du cache `get_fn()` → **~420 `vsnprintf` + ~500 `malloc/free` par token** dans `PH_QUEUE`.
  - Remplacer par une clé entière compacte (struct POD / hash `uint64_t`) consultée en O(1) avant tout formatage de chaîne source.
- **`src/gpu/linear.cpp:810, 965` (`auto_geom`, `mv_impl`)** :
  - `p12_find()` (RB-tree `std::map` sur 121 matrices) est appelé **2 fois par `gpu::mv`** (~460 lookups/tok), et `geom_impl` (`linear.cpp:930-954`) recalcule à chaque appel `B > 1`.
  - Mettre en cache `const P12*` / géométrie précalculée par `gpu::Mat` (1 seul check pointeur / tableau indexé).
- **`src/gpu/small.cpp:195-200` (`to_host`)** :
  - Remplacer la copie scalaire 32 bits vers mémoire *host-mapped* par une copie vectorisée **`float4` (128 bits)** (4× moins de transactions PCIe).
- **`src/model/engine.cpp:987`** :
  - Évaluer la lecture directe depuis `m.gd_h` (mémoire WB cached `write_combined = false`, jamais écrasée avant la fin du bloc MoE) au lieu de `memcpy(m.h_gd, m.gd_h, n_rd * 4)`.
- **`src/model/engine.cpp:924-939` (`lookahead_host`)** :
  - La boucle O(K·E) = 5 120 itérations de statistiques recall s'exécute inconditionnellement en production : la conditionner à un flag de stats/bench (ex. `opt_.stats_la` ou mode trace/bench).
- **`src/model/engine.cpp:71-94` (`route_topk`)** :
  - Vectoriser `sigmoid` + top-10 en AVX-512 (en garantissant strictement `NaN -> +inf` et tie-break par **index expert minimal**).

### 1.2 Contention I/O, Samsung 990 PRO & Politique Tiering
- **`src/tier/tier.cpp:1120` (threads I/O non épinglés)** :
  - Épingler les 4 threads I/O de `Tiers` sur le **cœur 0** (CPU logiques 0 et 1, hors des cœurs 1..7 dédiés à `ek::Pool`) quand `--thread-placement on` pour supprimer la préemption d'`ek::Pool` par les `from_record` AVX-512 (`~0,60 ms` CPU + `13,4 Mo` DDR5/tok).
- **`src/tier/tier.cpp:1428` (`begin_impl`, `ReadFile` synchrone)** :
  - Sur un miss isolé, le thread moteur exécute jusqu'à **12 syscalls `ReadFile` synchrones** (~60–100 µs) avant même d'enfiler `queue_experts`.
  - Déporter `start_real(q)` vers les threads I/O via `PostQueuedCompletionStatus(iocp, 0, KEY_START, ...)` (comme le fait déjà le prefetch à `tier.cpp:513-516`), ou répartir les 12 morceaux sur 2–4 threads I/O.
- **`src/tier/tier.cpp:532` (`pump`, `miss_split` sur prefetch)** :
  - `pump()` ne positionne jamais `q->nparts = opt.miss_split` sur les lectures spéculatives : **99,1 %** des prefetches utiles arrivent encore en vol (`0,88 ms` au lieu de `0,63 ms` sur 990 PRO), et en mettant `io_infl = 1` ils **désactivent `miss_split`** pour les vrais misses (`tier.cpp:1415`).
  - Activer `nparts = opt.miss_split` sur les prefetches quand `io_infl == 0` (et valider par A/B).
- **`src/tier/tier.cpp:1724-1747` (`promote_async`, défaut `--demote ssd`)** :
  - À 21 GiB, `promote_async` sature à `2/tok` sur 100 % des tokens et jette **774 victimes VRAM** (rang ~#2 720, globalement très chaudes) **directement au SSD** tandis que des rangs ~#9 466 restent en RAM (`half_life = 50` efface le prior `usage.bin` en ~200 tokens).
  - Implémenter un **demote sélectif** : garder `V` dans le slot RAM libéré `ps` dès que `heat[v] > coldest_ram_heat` (sinon SSD), et tester un plancher long terme basé sur `total[g]`/`conv[g]` ou des ratios `--promote-ratio`/`margin` plus conservateurs à 21 GiB.
- **`src/tier/tier.cpp:790-799, 1764-1774, 1999`** :
  - Remplacer les scans linéaires O(6 746) (`take_ram_slots`, `promote_async`) par un cache/tas indexé des mins/maxs.
  - Déporter `save_usage` (`FlushFileBuffers` + `MOVEFILE_WRITE_THROUGH` synchrone tous les 512 tokens) sur un thread I/O à partir d'un snapshot.

### 1.3 Démarrage anticipé CPU & Polish AVX-512
- **`src/cpu/expert_kernel.{h,cpp}` + `src/model/engine.cpp:991-1005`** :
  - Ajouter `ek::Pool::start_each(...)` / `join_each(...)` afin de **réveiller les 6 threads helpers dès que `begin_ranked` a classé les hits RAM**, avant que le thread moteur n'exécute `queue_experts(n_gpu)`, `gpu::flush()` et `lookahead_host(b)` ; worker 0 rejoint ensuite dans `finish_y`.
- **`src/cpu/expert_kernel.cpp:172-182, 717` + `src/tier/tier.cpp:1514, 1552` (`quantise_x_p2`)** :
  - Vectoriser `quantise_x_p2` en AVX-512 (remplacer 768 appels libm scalaires `std::ilogb`/`std::ldexp`/`std::rint` par manipulation de bits exacte + `_mm512_scalef_ps` / `_mm512_roundscale_ps`, en miroir de `src/gpu/expert.cpp:278-284`).
  - Mettre `xq` en cache entre les vagues RAM + SSD du même vecteur `r` dans `Tiers::finish_y` (évite 2–4 requantifications identiques).
- **`src/cpu/expert_kernel.cpp:210-280, 476-515`** :
  - Supprimer `memset(out, 0, 3072)` + load de zéros dans `w2_pass` grâce à un flag `FIRST_BLOCK` sur le premier bloc actif ; si aucune colonne active dans la tâche, écrire `pptr[k] = nullptr` et ignorer en Phase 2 (bit-identique : `+0 + (+0) == +0`).
  - Passer `nc = 8 → 16` dans `w2_block` (tient dans 20 ZMM sur 32 sans spill → une seule passe `FIRST=true, LAST=true` sans toucher `w.acc`).
  - Corriger `next_w1_prefetch` (`expert_kernel.h:141`, `expert_kernel.cpp:261-279`) : passer de `8 Ko` à **`26 Ko`**, ne plus le déclencher uniquement à l'intérieur de `w2_block` (qui peut avoir 0 colonne active), et utiliser **`_MM_HINT_T1` (L2 1 Mo)** au lieu de `_MM_HINT_T0` (L1d 32 Ko).
  - Phase 2 : passer de `12` à **`24` slices** pour `n <= 2` (équilibrage des misses isolés sur 7 threads), et remplacer la barrière globale Phase 1 → Phase 2 par des compteurs `done_exp[e]` par expert.
  - Guard `_mm512_cmp_ps_mask(z, zero, _CMP_GT_OQ) == 0` autour du polynôme `act_ps` (`expert_kernel.h:109-128`) pour sauter les groupes de 16 unités entièrement négatifs.

### 1.4 Micro-optimisations noyaux CUDA (`src/gpu/`)
- **`src/gpu/expert.cpp:308, 380-432, 690`** :
  - `ey_p1` : `red[RU1][32] → red[RU1][33]` (élimine un conflit de banques shared memory 4-way).
  - `ey_p2` : augmenter `YR2 = 4 → 8` ou `16` (divise par 2–4 les 192 relectures de `g[4096]`), et **skip élément par élément des `hr[c] == 0.0f` issus de `ReLU²`** (100 % bit-identique à `canon.h`, car `lo` part de `+0.0f` et `+0.0f + (-0.0f) == +0.0f`).
- **`src/gpu/gdp.cpp:107-113, 365`** :
  - `gdp_step` lance seulement **24 blocs sur 70 SMs** (66 % du GPU dort) : découper `dv = 64` en 2–3 blocs/tête (`48–72` blocs).
  - Transposer `conv[4][C]` et `hist[3][C]` (ring buffer : 1 seule frame écrite/step au lieu de 3).
- **`src/gpu/attn.cpp:103, 212-238, 313, 474`** :
  - `attn_append` FP8 : 1 warp par groupe (5 warps en parallèle) → **0 `__syncthreads()`** au lieu de 14.
  - `attn_part` : permuter `sQ` pour éliminer le conflit 4-way.
  - `attn_score` : séparer `IK8_S[max_ctx]` (1 B/tok) pour aligner `IK8_C` sur 128 B (`uint4` loads, −6,3 Mo VRAM à 256K).

### 1.5 Prefill & Refill (`src/tier/`, `src/prefill/`)
- **`src/tier/tprov.h:220-231` + `src/tier/tier.cpp:1809, 1822`** : supprimer le busy-spin de **30 880 tours** dans `ingest_end` (bloquer sur événement quand tous les `promos` sont occupés + trier les candidats une seule fois avant la boucle) et lever `req_cap = 5 → 16` pendant `ingest_end` (hors décodage).
- **`src/tier/tier.cpp:1969-1970`** : pipeliner `shrink_vram` (`431 ms → ~90 ms`) avec `slab_download_async` double-bufférisé + conversions parallèles.
- **`src/prefill/prefill.cpp:436, 535` + `src/model/engine.h:221`** : porter `host_threads` de `4` à `7` et réutiliser le pool de threads au lieu de `std::thread` recréés par micro-batch.

**Porte de validation Phase 1** : `build.ps1 check -Jobs 8` (11/11 PASS) + `t_canon`, `t_gexpert --no-bench`, `t_tier --no-perf`, `t_cpuexp`, `nc check` + benchmark A/B 21 GiB (**4 hashs identiques à la baseline**).

---

## 5. Phase 2 — Optimisations Structurelles `B = 1` (100 % bit-identique)

**Cible** : `~82–88 → ~95–110+ tok/s` (`−3,0 à −4,5 ms/tok`).

### 2.1 CUDA Graphs Segmentés (`--cuda-graph on|off`)
- **Principe** : Entre deux `wait_flag`, la suite de kernels est **100 % statique**. `nvcuda.dll` (driver 621.47) exporte déjà les fonctions Graph.
- **Fichiers** : `src/gpu/cuda.{h,cpp}`, `src/gpu/small.{h,cpp}`, `src/gpu/attn.{h,cpp}`, `src/model/engine.cpp`.
- **Implémentation** :
  1. Binder dynamiquement via `GetProcAddress` dans `cuda.cpp` : `cuStreamBeginCapture_v2`, `cuStreamEndCapture`, `cuGraphInstantiateWithFlags` (ou `_v2`), `cuGraphLaunch`, `cuGraphExecDestroy`, `cuGraphDestroy`.
  2. Déplacer les 3 mini-scalaires dynamiques vers un buffer *host-mapped* `m.dyn_d` lu par les kernels : `seq` (4 B, pour `to_host`), `pos0` (4 B, pour `attn_step` avec grid fixe `NBLKMAX`/`SBMAX` et early-return), et `{gpu_mask, w[10]}` (44 B, pour `moe_sum_rmsnorm`).
  3. Capturer et mettre en cache :
     - **Graph 0 (Prologue)** : `streams_init_read` + blocs 0, 1, 2 + bloc 3 pré-sync (**29–36 kernels → 1 launch**).
     - **27 Graphes inter-MoE** : fin du bloc `b` + éventuel bloc `M` + pré-sync bloc `b+1` (**11–26 kernels → 1 launch chacun**).
     - **Graph 28 (Épilogue)** : fin bloc 37 + blocs 38–39 + head `mv(out)` + `logits_cand` (**21 kernels → 1 launch**).
     - Optionnellement, capturer `experts_run_y` lisant `PairListY*` depuis la mémoire *host-mapped* (**453–536 lancements → 29–85 appels**).
  4. Variantes : `{dense, sparse} × {la_off, la_on}` × `{want_logits}`.
  5. Attention : les adresses virtuelles VMM des caches KV restent fixes (`kv_commit` tourne avant le step) ; invalider/ré-instancier si `slab` ou adresses changent.
- **Gain attendu** : `PH_QUEUE` **`~2,5 ms → ~0,4–0,6 ms`** (`−1,8 à −2,2 ms/tok` + moins de bulles GPU).

### 2.2 Output Head Split-p12 en 2 Passes Exactes (`--head-split on|off`)
- **Principe** : `output.weight` (`[262144, 3072]`) lit **1,233 Go** en `1,51 ms` (91 % du pic RTX 5070 Ti). Re-découper les **mêmes 12,25 bits/poids** coûte **0 Mo de VRAM supplémentaire** :
  - **Array A (Coarse, 8,25 b/wt = 831,5 Mo)** : `1 sign + 4 delta-exp + 3 top mantissa` (1 B/wt = 805,3 Mo) + exposants de bloc `E` (25,2 Mo) + norme L2 d'erreur exacte par ligne `eps_row[262144]` (1,05 Mo, exceptions incluses).
  - **Array B (Fine, 4 b/wt = 402,7 Mo)** + table CSR d'exceptions (1,3 Mo).
- **Exécution** :
  - **Passe 1 (`~1,01 ms`)** : calcule `y_coarse[r]` + borne exacte par Cauchy–Schwarz `err[r] = eps_row[r] * ||h||_2` → `M_lo = max_r(y_coarse[r] - err[r])`, filtre `y_coarse[r] + err[r] >= M_lo + delta` (**~0,1–0,6 % des lignes** survivent).
  - **Passe 2 (`~15 µs`)** : recalcule en BF16/p12 exact **uniquement** les lignes survivantes (en vérifiant qu'aucun `eps_row` ne sous-estime l'arrondi).
- **Gain attendu** : **`1,51 ms → ~1,05 ms`** (**−0,40 à −0,48 ms/tok**, 100 % bit-identique sur greedy et `min_p > 0`, et directement réutilisable comme draft head rapide en Phase 3 !).

### 2.3 Pré-chauffage du 3D V-Cache L3 (96 Mo du 9800X3D) (`--l3-warm on|off`)
- **Principe** : Un expert en **L3** s'exécute en **~11 µs** contre **~44 µs** en DDR5 (**4× plus vite**, `96 Mo` ≈ ~57 moitiés `W1`). Pendant `wait_flag` (`2,8–4,1 ms/tok`) et `logits` (`1,5–2,1 ms/tok`), les 6 helpers CPU et le bus DDR5 dorment.
- **Implémentation** (`src/cpu/expert_kernel.{h,cpp}`, `src/model/engine.cpp`, `src/tier/tprov.h`) :
  - Découpler la prédiction GPU de lookahead du gate SSD (la garder active pour alimenter le pré-chauffage RAM → L3 même quand les reads SSD sont en pause).
  - Ajouter `ek::Pool::warm_l3_begin(const u8* ptrs[], int n, std::atomic<bool>& abort)` : les helpers streament les moitiés `W1` (`1,67 Mo`) des top experts **RAM** prédits en vérifiant `abort` tous les 4 Ko (`_mm_prefetch(..., _MM_HINT_T2)` ou loads vectoriels).
  - `abort.store(true, release)` instantané dès sortie de `wait_flag` (< 1 µs de latence).
- **Gain attendu** : **`−1,0 à −2,0 ms/tok`** (particulièrement fort sur `story` où `sync_a = 4,10 ms` !).

**Porte de validation Phase 2** : `build.ps1 check -Jobs 8` (11/11 PASS) + `t_linear --no-bench` + `t_gsamp` + benchmark A/B 21 GiB (**4 hashs identiques à la baseline**).

---

## 6. Phase 3 — MTP Speculative Decoding Rentable (100 % lossless)

**Cible** *(conditionnée par les résultats de la Phase 0)* : **`×1,4 à ×2,0`** sur le débit atteint en Phase 2 (**~130–190+ tok/s**).

### 3.1 Correctifs bloquants `B > 1` et `n_moe = 29`
- **Bug OOB latent (`src/model/engine.cpp:1343-1344`)** : `cnt_old`/`cnt_new` sont dimensionnés à `c.n_moe * c.n_experts` (**14 336**), alors que `Tiers::add_counts` (`src/tier/tier.cpp:1876-1877`) boucle jusqu'à `I.n` (**14 848** quand `n_moe = 29`). Dimensionner à `n_managed` (ou passer la longueur à `add_counts`).
- **Strides `B > 1` cassés** :
  - `fuse_db` (`engine.cpp:812-814`) entrelace `[qkvg[b] | db[b]]`, alors que `gdp_step` attend des tableaux contigus séparés → désactiver `fuse_db` pour `B > 1` ou ajouter un paramètre de stride dans `gdp_step`.
  - `gate_down` (`engine.cpp:858, 915`) entrelace `[gate[b] | r[b]]` → ajouter `r_stride` aux noyaux experts.
- **Généralisation `Engine::Impl` (`engine.cpp:474-543, 759`)** : remplacer `const int B = 1` par `step_batch(const int* ids, int B, ...)` jusqu'à `NC_MAX_B = 4`, redimensionner tous les buffers scratch/host-mapped, exposer `output_mat()` et `H[0..B-1]` (même sans `trace`).
- **Batching `moe_sum_rmsnorm` et `logits_cand` (`src/gpu/small.{h,cpp}`)** : passer à `grid = B` (`mask[4]`, `w[4][32]`) et `B` buffers de candidats.

### 3.2 Experts Groupés `B = 2..4` sur CPU & GPU (lecture unique des 3,34 Mo)
- **CPU `ek::Pool` (`src/cpu/expert_kernel.{h,cpp}`)** :
  - `XDigits xq[4]` (`10,4 Ko`, tient dans L1d 32 Ko de Zen 5).
  - API groupée : `struct CpuGroup { const u8* rec; int m; int tok[4]; f32* out[4]; };`.
  - `w1_group_i24` multi-vecteur : les loads poids + shifts + `vpermb` (`wl`, `wh`) sont **100 % partagés** entre les `m` tokens (`m=2` : 18 ZMM, `m=3` : 25 ZMM, `m=4` : 20 ZMM en fusionnant `l+h` dans le même accumulateur entier — **zéro spill, 100 % bit-identique à `canon.h`**).
  - `task_w2` : union des masques `m_union = mask[0] | ... | mask[m-1]` pour ne charger les colonnes W2 partagées qu'une seule fois depuis la DDR5.
- **GPU `experts_run_y` (`src/gpu/expert.{h,cpp}`)** :
  - Étendre `PairListY` avec `batch[MAXP]` (ou `start[]`) + regroupement par slot VRAM unique afin de ne lire chaque slot de 3,34 Mo qu'une fois en GDDR7.
- **Tier Manager `Tiers::begin_batch` / `finish_y_batch` (`src/tier/tier.{h,cpp}`)** :
  - Dédupliquer `(moe_ord, e)` sur les `B` tokens du batch.
  - Épingler tous les `<= B * top_k` slots RAM sous une même époque (porter le pool de requêtes de `16` à `max(48, 4 * top_k + 8)`).
  - Envoyer **tous les misses uniques de la couche en un seul burst NVMe** (le Samsung 990 PRO passe de `0,63 ms` isolé à `~0,50–0,55 ms`/record en burst QD4+).

### 3.3 Rollback GDP en O(1) (`0 µs`) & KV Batching
- **`src/gpu/gdp.{h,cpp}`** : ajouter `gdp_step_verify` écrivant les `B <= 4` slots `S` (`+75,5 Mo`) + ring `hist` à 6 frames (`+6,5 Mo`, total **`+82 Mo`** ≈ 25 slots slab) → rollback par simple index hôte en `0 µs` (zéro `gdp_load`, zéro replay).
- **`src/gpu/attn.{h,cpp}`** : réutiliser `gpu::attn_truncate(att, pos_new)` (déjà présent) + batcher `attn_score` pour lire `IK` **1 fois** au lieu de `B` fois sur les longs contextes (critique à 64K–256K).

### 3.4 Draft Head Rapide & Intégration `MtpHead`
- **`src/model/mtp.{h,cpp}`** :
  - Ne plus payer `1,51 ms` à chaque draft sur `output.weight` : implémenter `--mtp-head full|split|int4|short64k` :
    - `split` : Passe 1 seule du Split-p12 (**0 Mo VRAM**, `~1,01 ms/draft`).
    - `int4` : copie **MXFP4/INT4** de `output.weight` (**428 Mo**, `~0,55 ms/draft`, >99 % d'accord top-1).
    - `short64k` : **shortlist top-64K tokens fréquents en 4 bits** (**107 Mo** ≈ 32 slots slab, **`~0,14 ms/draft`** !).
  - Migrer `MtpHead` vers Schedule D (`to_host` + `wait_flag` + `finish_y`).
- **Coexistence dans `Tiers` (`src/main.cpp:424,566`, `src/tier/tier.cpp`)** :
  - Passer `to.n_moe = c.n_moe + 1` (**29 ordinaux**).
  - Réserver `~91 Mo` (`MtpHead`) + `~82 Mo` (rollback GDP) + draft head **avant** `slab_create`.
  - **Plafonner la chaleur / les slots de l'ordinal 28** (sinon ses 4–5 appels/cycle contre 1 vérif tronc biaisent la politique LRU/LFU et la décroissance `I.inc`).
  - Câbler `MtpHead::att()` et `h_P` dans `SessionSaveOpts::aux_att` (`src/model/session.h`) et alimenter `MtpHead` depuis `Engine::ingest` via `prefill::Request::h_out` (`src/prefill/prefill.h:148-150`).

### 3.5 Boucle Spéculative Adaptative & Vérifieur Lossless
- **`src/model/sampler.{h,cpp}` + `src/main.cpp`** (`nc run`, `nc bench`, `nc serve`) :
  - Flags : `--mtp on|off`, `--draft-k 1..3` (défaut issu de la Phase 0), `--mtp-conf-thr 0.0..0.9`, `--mtp-head full|split|int4|short64k`.
  - Vérifieur lossless (`docs/spec/06-mtp-and-generation.md` §5.2) : pour drafts greedy, `y ~ p_j` (via `Sampler::sample_cands`), accepter iff `y == d_{j+1}`, sinon émettre `y` et couper ; bonus `y ~ p_K` si tout accepté ; arrêt immédiat sur EOS accepté.
  - Catch-up : réécrire les slots `P+1..P+a` avec `(d_j, H[j-1])` sans logits, tronquer la queue spéculative, avancer `P' = P + 1 + a`.
  - Gérer la réutilisation de préfixe et l'annulation mi-round dans `nc serve`.

**Porte de validation Phase 3** :
1. `t_mtp` (`selftest` + `--check` réel) PASS.
2. Greedy `--temp 0` : **100 % des token IDs identiques** entre `--mtp off` et `--mtp on` sur `code`, `fr`, `story`, `math` + un prompt long (`4K`).
3. `bench\fidelity\fidelity.ps1 -Set quick` : aucune régression de perplexité.
4. Benchmark A/B 21 GiB (`--mtp off` vs `--mtp on` à `K = 1, 2, 3`, `T = 0` et `T = 1, min_p = 0.005`) : mesurer le **vrai** gain `tok/s`, `E[a]`, et `ms/cycle`.

---

## 7. Phase 4 (Optionnelle) — Couche Produit Hybride en Rust

À n'entreprendre **qu'après** la validation des Phases 0–3, si l'objectif devient la qualité produit (API/UI/tooling/sécurité réseau).

1. **API C stable (`src/capi/chonk_capi.{h,cpp}`)** compilée en `libchonk_core.a` / `chonk_core.dll` via `C:\nc-tc\llvm-mingw` :
   - Fonctions opaques minimales : `nc_ctx_create`, `nc_ctx_destroy`, `nc_ingest`, `nc_generate_stream` (callback token/thinking/stats), `nc_cancel`, `nc_get_stats`, `nc_save_session`, `nc_load_session`, `nc_last_error`.
2. **Toolchain Rust sans MSVC** :
   - Installer `rustup` avec la cible **`x86_64-pc-windows-gnullvm`** pointant son linker vers `C:\nc-tc\llvm-mingw\bin\clang.exe`.
3. **Crates Rust hors hot-path** (`crates/chonk-server`, `crates/chonk-cli`) :
   - Serveur OpenAI compatible (`tokio` + `axum` + SSE), file d'attente multi-clients, auth Bearer, timeouts stricts et durcissement mémoire.
   - **Tool calling / function calling** et **grammaires structurées (JSON schema)** à partir du parseur de tokens Rust.
   - Téléchargeur Hugging Face intégré (avec vérification de taille et build automatique d'`experts.ncx`).
   - TUI / métriques en direct (VRAM/RAM/L3/MTP accept rate).

---

## 8. Matrice de Vérification & Commandes Utiles

| Vérification | Commande | Critère de succès |
|---|---|---|
| Build engine + dist | `& .\build.ps1 nc -Jobs 8; & .\tools\make_dist.ps1` | 0 erreur, `dist\nc.exe` mis à jour |
| Suite sans modèle | `& .\build.ps1 check -Jobs 8` | `11/11` `exit 0`, `check: every test passed` |
| Tests noyau réel | `t_canon`, `t_cpuexp`, `t_gexpert --no-bench`, `t_linear --no-bench`, `t_tier --no-perf`, `t_mtp` | Tous `PASS`, `exit 0` |
| Non-régression arithmétique | `nc check --provider tier --ref <dump.npz> --tol 1e-3 --usage scratch.bin` | `ALL: PASS` |
| Benchmark canonique 21 GiB | `bench\run_bench.ps1 -Profile standard -Scenarios gen -RamGb 21 -RamMarginGb 1.5 -EngineArgs '--vram-reserve-mb 256' -UsageFile d:\mistral\bench\results\vs-pote-21gb-coldwarm\work\usage_warm.bin` | Gain mesuré + **4 hashs identiques** (`9e07a74059013670`, `4d255390b10585ee`, `b977da110b2a9deb`, `7539f18f5f09271c`) pour Phases 1–2 |
| Benchmark MTP lossless | `nc run --temp 0 --mtp off` vs `--mtp on` sur `code/fr/story/math` | IDs **strictement identiques** + gain net `tok/s` |

---

## Annexe A — Mesures Empiriques Phase 0 (MTP Go/No-Go)

*(Scripts et artefacts non suivis dans `build\mtp_eval\` : `code/fr/story/math.bin`, `accept.txt`, `code_ref.npz`, `bench.txt`, `*.rlog`, `*.json`, `union.txt`, `make_bench_npz.py`, `union_stats.py`.)*

### A.1 Taux d'acceptation mesurés (`t_mtp --accept --kv fp8 --K 3`, 0 mismatch / 1 024 positions, `ACCEPT: PASS`)

| Prompt | Effort | `d=1` (`G_1` / `a_1`) | `d=2` (`G_2` / `a_1, a_2`) | `d=3` (`G_3` / `a_1, a_2, a_3`) | `T=1, min_p=0.005` est. (`G_1/G_2/G_3`) |
|---|---|---:|---:|---:|---:|
| `code` | high | **1,764** (`0,764`) | **2,321** (`0,734 / 0,800`) | **2,731** (`0,753 / 0,757 / 0,717`) | `1,765 / 2,332 / 2,711` |
| `fr` | high | **1,552** (`0,552`) | **1,721** (`0,537 / 0,342`) | **1,794** (`0,539 / 0,355 / 0,333`) | `1,491 / 1,674 / 1,741` |
| `story` | low | **1,543** (`0,543`) | **1,769** (`0,559 / 0,375`) | **1,860** (`0,551 / 0,400 / 0,400`) | `1,515 / 1,729 / 1,831` |
| `math` | high | **1,776** (`0,776`) | **2,219** (`0,737 / 0,655`) | **2,663** (`0,779 / 0,676 / 0,680`) | `1,745 / 2,199 / 2,455` |
| **ALL (1 012 pos)** | — | **1,651** (`0,651`) | **1,973** (`0,630 / 0,545`) | **2,178** (`0,634 / 0,542 / 0,581`) | **`1,629 / 1,981 / 2,179`** |

**Confidence gate sur `p(d_1)` (1 012 positions)** :

| Seuil `p(d_1) >=` | Positions couvertes | Acceptation `d_1` |
|---:|---:|---:|
| `0,0` | 100,0 % | 67,2 % |
| `0,3` | 91,8 % | 71,5 % |
| `0,5` | 77,3 % | 78,9 % |
| `0,7` | 62,5 % | 86,1 % |
| `0,9` | 46,4 % | 94,3 % |

### A.2 Coût mesuré de `MtpHead` (`t_mtp --bench`, `code_ref.npz` + walk sur `code.bin`)
- **Unembedding BF16 plain (`262144 × 3072`)** : `mv 1,992 ms`, GPU argmax `0,033 ms`, total `2,042 ms`. (Avec `--pack12` : `~1,51 ms`.)
- **Experts GPU (slab 512/512)** :
  - Step sans logits (synced) : **`0,428 ms`** (walk catch-up sans sync : **`0,421 ms`** [min `0,413`]).
  - Walk `C_draft(d)` (BF16 plain) : `d=1` **`2,447 ms`** [`2,413`], `d=2` **`4,917 ms`** [`4,899`], `d=3` **`7,378 ms`**.
- **Experts CPU (RAM-resident, 8 threads AVX-512)** :
  - Step sans logits : `0,620 ms` (eval `0,123 ms`/step en chaud L3), walk `C_draft(d)` : `3,003 / 5,879 / 8,761 ms` (lectures disque soustraites `1,231 / 1,896 / 2,480 ms`).

### A.3 Union réelle d'experts uniques `U(B)` (`--route-log`, 28 couches MoE, 256 tokens générés)

| Prompt | `n_gen` | `U(1)` | `U(2)` *(ratio)* | `U(3)` *(ratio)* | `U(4)` *(ratio)* | Misses SSD uniques est. (`B=1..4`) |
|---|---:|---:|---:|---:|---:|---|
| `code` | 256 | 280,0 | 473,9 *(1,693×)* | 643,0 *(2,297×)* | 797,1 *(2,847×)* | `4,80 / 8,12 / 11,02 / 13,66` |
| `fr` | 256 | 280,0 | 470,2 *(1,679×)* | 638,4 *(2,280×)* | 793,4 *(2,833×)* | `3,60 / 6,05 / 8,21 / 10,20` |
| `story` | 256 | 280,0 | 459,7 *(1,642×)* | 615,5 *(2,198×)* | 757,4 *(2,705×)* | `2,70 / 4,43 / 5,94 / 7,30` |
| `math` | 256 | 280,0 | 473,6 *(1,691×)* | 639,8 *(2,285×)* | 788,9 *(2,818×)* | `3,70 / 6,26 / 8,45 / 10,43` |
| **Moyenne** | — | **280,0** | **469,3 *(1,676×)*** | **634,2 *(2,265×)*** | **784,2 *(2,801×)*** | — |

### A.4 Projection `S_d = G_d · T_1 / (C_verify(d+1) + C_d + C_catchup)` & Décision Go/No-Go

Modèle conservateur baseline (`T_1 = 13,54 ms`, `T_cpu+ssd = 5,27 ms`, `T_dense(2/3/4) = 9,3 / 9,7 / 10,3 ms`, `C_catchup = 0,42 · (G_d − 1)`) :

| Draft head | Coût/draft | `S_1` (`d=1, B=2`) | `S_2` (`d=2, B=3`) | `S_3` (`d=3, B=4`) | `code` max | `fr` max | Verdict (`>= 1,15×`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `full` BF16 | 2,45 ms | 1,072× | 0,992× | 0,896× | 1,160× *(d=2)* | 1,010× *(d=1)* | NO-GO |
| `full` p12 | 1,98 ms | 1,097× | 1,027× | 0,936× | 1,202× *(d=2)* | 1,033× *(d=1)* | NO-GO |
| `split` p1 | 1,48 ms | 1,124× | 1,068× | 0,983× | 1,249× *(d=2)* | 1,059× *(d=1)* | NO-GO |
| `int4` | 1,02 ms | **1,151×** | 1,109× | 1,031× | **1,297×** *(d=2)* | 1,084× *(d=1)* | **GO (limite)** |
| **`short64k`** | **0,61 ms** | **1,176×** | **1,148×** | 1,077× | **1,342×** *(d=2)* | 1,107× *(d=1)* | **GO** |

*(Sensibilité post-Phase 2 avec `T_1 = 10,0 ms`, `T_dense = 6,8 / 7,2 / 7,8 ms`, `T_cpu+ssd = 3,5 ms` : `short64k` donne **`S_1 = 1,219×`** global et **`1,373×`** sur `code` à `d=2` ; `int4` donne **`S_1 = 1,183×`** global et **`1,310×`** sur `code` à `d=2`.)*

### Décision retenue pour Phase 3
- **Verdict : GO conditionnel** (requiert impérativement un draft head rapide **`short64k`** ou **`int4`**, pas `full` ni `split` seul).
- **Profondeur par défaut** : **`K = 1`** (`B = 2` en vérification, `U(2)/U(1) = 1,676×`), avec option `--draft-k 2` rentable sur code/math (et via confidence gate `p(d_1) >= 0,5`..`0,7` qui couvre 62–77 % des positions avec 79–86 % d'acceptation).
- **Réévaluation post-Phase 2** : la vitesse réelle `B=1` et le temps CPU/SSD après CUDA Graphs + L3 warm devront être injectés avant d'ouvrir la Phase 3.

---

## Annexe B — Résultats Phase 1 (Quick Wins, 100 % bit-identiques)

*(Mesures A/B appariées à **`-RamGb 19 -RamMarginGb 1.5 --vram-reserve-mb 256`**, 3 répétitions / 12 runs propres par jalon sauf mention contraire, sur RTX 5070 Ti + Ryzen 7 9800X3D + Samsung 990 PRO. Tous les 4 hashs déterministes sont strictement identiques à la baseline : `code=9e07a74059013670`, `fr=4d255390b10585ee`, `story=7539f18f5f09271c`, `math=b977da110b2a9deb`. Binaire sauvegardé dans `build\ab\p1-final\`.)*

### B.1 Progression génération (`gen`, 256 tokens, médianes via `build\perf\ab.py`)

| Jalon | Commit | `code` | `fr` | `story` | `math` | **Médiane** | Δ cumul | `p50 / p99` (ms) | `gpu_q` | `sync_a` | `rt+la` | `cpu_exp` | `logits` | `miss` | `lnch` | Hashs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`p0-base-19gb`) | `4363e66` | 63,82 | 67,86 | 74,46 | 69,06 | **68,23** | — | 12,96 / 18,58 | 2,39 | 3,03 | 0,66 | 6,26 | 2,11 | 4,4 | 460 | 4/4 OK |
| Lot 1.1 (hôte & routage) | `f985019` | 63,87 | 68,92 | 75,37 | 69,81 | **69,38** | **+1,70 %** | 13,79 / 23,23 | 2,19 | 3,10 | 0,62 | 6,25 | 2,10 | 4,5 | 460 | 4/4 OK |
| Lot 1.2 (`--demote smart`) | `f945a1a` | 64,22 | 69,24 | 75,64 | 70,61 | **69,90** | **+2,45 %** | 13,85 / 23,50 | 2,15 | 3,28 | 0,58 | 6,00 | 2,10 | 4,1 | 455 | 4/4 OK |
| Lot 1.3 (`--cpu-early` + AVX-512) | `6785030` | 64,44 | 70,03 | 76,24 | 70,76 | **70,29** | **+3,03 %** | 13,59 / 23,20 | 2,23 | 3,50 | 0,61 | 5,54 | 2,11 | 4,1 | 455 | 4/4 OK |
| Lot 1.4 (`ey_p2` `YR2=8` + zero-skip) | *(reverté)* | ~63,11 | ~68,6 | ~74,5 | ~70,1 | *(−2 %)* | — | — | — | — | — | — | — | — | — | — |
| Lot 1.5 (prefill/refill, 1 rép.) | `fbb55bc` | 63,94 | 69,94 | 76,56 | 70,73 | **70,33** | **+3,08 %** | 13,66 / 23,05 | 2,22 | 3,53 | 0,59 | 5,56 | 2,11 | 4,1 | 455 | 4/4 OK |

### B.2 Lot 1.5 — Mesures ingestion & refill (`-Scenarios context -ContextSizes 4096,16384 -Repeats 1`)

| Métrique | Baseline (`p0-base`) | Lot 1.5 (`fbb55bc`) | Δ |
|---|---:|---:|---:|
| `ctx4096` débit / TTFT | 297,9 tok/s / 13,81 s | **302,4 tok/s / 13,61 s** | **+1,51 %** (−0,20 s) |
| `ctx4096` `shrink_vram` | 455,6 ms (864 exp, 0,527 ms/exp) | **289,2 ms (800 exp, 0,362 ms/exp)** | **−31,3 %**/exp |
| `ctx4096` rounds `ingest_end` | 30 508 | **1 911** | **−93,7 %** |
| `ctx4096` host routing | 0,22 s | **0,17 s** | **−22,7 %** |
| `ctx16384` débit / TTFT | 1 150,8 tok/s / 14,24 s | **1 172,3 tok/s / 13,98 s** | **+1,87 %** (−0,26 s) |
| `ctx16384` `shrink_vram` | 507,0 ms (992 exp, 0,511 ms/exp) | **340,8 ms (960 exp, 0,355 ms/exp)** | **−30,5 %**/exp |
| `ctx16384` rounds `ingest_end` | 34 797 | **2 269** | **−93,5 %** |
| `ctx16384` host routing | 0,53 s | **0,38 s** | **−28,3 %** |
| `ctx4096_steps` lectures SSD | 140,4 Go | **126,3 Go** | **−14,1 Go** (`--demote smart`) |

### B.3 Décisions & tests Phase 1
- **Écartés sur mesure** :
  - Tas indexés (`take_ram_slots`/`promote_async`) et `save_usage` asynchrone : non implémentés car `promote_async` ne coûte que **`0,079 ms/tok`** (< seuil `0,2 ms/tok`).
  - Lot 1.2 toggles `--io-placement` (−0,27 %), `--miss-offload` (−1,82 %, piège classique de timer : `rt+la` −0,44 ms mais `cpu_exp` +0,68 ms), `--pf-split` (−0,27 %) : conservés par défaut à `off`.
  - Lot 1.3 bisection `--cpu-early off` vs `on` : `off` régresse de **−0,83 %** (`70,29 → 69,71 tok/s`, `p50/p99 13,59/23,20 → 14,73/25,73 ms`) → conservé par défaut à `on`.
  - Lot 1.4 (`src/gpu/expert.cpp` : `YR2=8` + zero-skip élément par élément) : régression d'environ **−2 %** sur les 6 premiers runs (divergence warp / occupation réduite), reverté.
- **Tests validés** : `build.ps1 check -Jobs 8` (**11/11 PASS**, `t_engine` 168/168), `t_canon` (102/102 bit-exact), `t_cpuexp` (0 mismatch / 203 vecteurs vs `canon`, real experts PASS), `t_tier --no-perf` (`ALL: PASS`), `t_ingest` (`ALL: PASS`), `t_prefill` (244/244 PASS).

---

## Annexe C — Résultats Phase 2 (Optimisations structurelles B=1, 100 % bit-identiques)

*(Mesures A/B appariées à **`-RamGb 21 -RamMarginGb 1.5 --vram-reserve-mb 256`** avec `usage_warm.bin` (`vs-pote-21gb-coldwarm\work\usage_warm.bin`) et `data\experts.ncx`, sur RTX 5070 Ti + Ryzen 7 9800X3D + Samsung 990 PRO. Tous les 4 hashs déterministes sont strictement identiques à la baseline sur l'ensemble des runs : `code=9e07a74059013670`, `fr=4d255390b10585ee`, `story=7539f18f5f09271c`, `math=b977da110b2a9deb`. Binaire final sauvegardé dans `build\ab\p2-final\`.)*

### C.1 Détail par jalon à 21 GiB (`gen`, 256 tokens, 1 rép. / 4 runs propres par côté)

| Jalon | Commit | Comparaison | `code` | `fr` | `story` | `math` | **Médiane** | **Δ** | `p50 / p99` (ms) | `gpu_q` | `sync_a` | `rt+la` | `cpu_exp` | `logits` | `lnch` | Hashs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2.1 CUDA Graphs (`--cuda-graph`) | `3bb9a0e` | `off → on` | 70,27 → 72,15 | 75,59 → 75,90 | 80,57 → 82,27 | 75,63 → 77,59 | 75,61 → **76,75** | **+1,51 %** | 12,75/20,12 → 12,07/18,52 | 2,03 → **0,55** | 3,75 → 4,80 | 0,46 → 0,46 | 4,65 → 4,86 | 2,11 → 2,14 | 454 → **85** | 4/4 OK |
| 2.2 Split-p12 head (`--head-split`) | `96e9574` | `off → on` | 71,89 → 75,12 | 75,48 → 80,65 | 82,36 → 86,15 | 77,11 → 80,50 | 76,30 → **80,58** | **+5,61 %** | 12,65/20,06 → 11,94/19,68 | 0,53 → 0,53 | 4,95 → 4,80 | 0,45 → 0,45 | 4,76 → 4,73 | 2,14 → **1,66** | 85 → 85 | 4/4 OK |
| 2.3a L3 Warm `W1+W2`, `p=12` | *(testé)* | `off → on` | 74,75 → 74,84 | 80,46 → 77,67 | 86,13 → 83,85 | 80,20 → 78,73 | 80,33 → 78,20 | **−2,65 %** | 12,00/19,52 → 12,31/19,46 | 0,53 → 0,57 | 4,79 → 5,99 | 0,45 → 0,67 | 4,80 → **3,46** | 1,66 → 1,73 | 85 → 85 | 4/4 OK |
| 2.3b L3 Warm `W1-only`, `p=8` | `0d39011` | `off → on` | 74,75 → 74,21 | 80,46 → 79,76 | 86,13 → 83,70 | 80,20 → 79,59 | 80,33 → 79,67 | **−0,82 %** | 12,00/19,52 → 12,12/19,54 | 0,53 → 0,54 | 4,79 → 5,59 | 0,45 → 0,64 | 4,80 → **3,82** | 1,66 → 1,69 | 85 → 85 | 4/4 OK |

### C.2 Gate final Phase 2 à 21 GiB — 3 répétitions (`p1-final-21gb` → `p2-final-21gb`, 12/12 runs propres par côté)

| Prompt | `p1-final` (tok/s) | `p2-final` (tok/s) | **Δ** | `tot` (ms) | `gpu_q` | `sync_a` | `rt+la` | `cpu_exp` | `logits` | `miss` | `lnch` | Hash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `code` | 70,91 | **74,80** | **+5,49 %** | 14,10 → 13,36 | 2,01 → 0,54 | 3,56 → 4,66 | 0,60 → 0,60 | 5,68 → 5,72 | 2,10 → 1,63 | 4,5 → 4,5 | 456 → 85 | `9e07a74059013670` OK |
| `fr` | 75,70 | **80,24** | **+6,00 %** | 13,20 → 12,45 | 1,98 → 0,53 | 3,61 → 4,72 | 0,44 → 0,44 | 4,78 → 4,81 | 2,13 → 1,69 | 2,9 → 2,9 | 453 → 85 | `4d255390b10585ee` OK |
| `story` | 80,26 | **85,59** | **+6,64 %** | 12,45 → 11,68 | 1,85 → 0,48 | 4,74 → 5,75 | 0,31 → 0,32 | 3,19 → 3,22 | 2,15 → 1,68 | 1,7 → 1,7 | 453 → 85 | `7539f18f5f09271c` OK |
| `math` | 75,66 | **79,96** | **+5,68 %** | 13,21 → 12,50 | 1,96 → 0,53 | 3,81 → 4,90 | 0,46 → 0,47 | 4,72 → 4,81 | 2,10 → 1,63 | 3,1 → 3,1 | 454 → 85 | `b977da110b2a9deb` OK |
| **Médiane** | **75,69** | **80,04** | **+5,74 %** | **13,21 → 12,49** | **1,97 → 0,53** | **3,72 → 4,82** | **0,45 → 0,45** | **4,75 → 4,81** | **2,11 → 1,66** | **2,9 → 3,0** | **453 → 85** | **4/4 OK (24/24)** |

- `p50 / p99` : **`12,73 / 20,25 ms` → `12,04 / 19,75 ms`**.
- **Gain cumulé indicatif** : Phase 1 (+3,08 % à 19 GiB) × Phase 2 (+5,74 % à 21 GiB) ≈ **+9,0 %** (capacités d'arène distinctes).

### C.3 Décisions & tests Phase 2
- **2.1 (`--cuda-graph on`)** : activé par défaut (`launches −81,2 %`, `gpu_q −1,44 ms/tok`).
- **2.2 (`--head-split on`)** : activé par défaut (`logits −0,45 ms/tok`, `2,11 → 1,66 ms`, bit-exact).
- **2.3 (`--l3-warm off`)** : le pré-chauffage L3 réduit réellement `cpu_exp` de **−0,98 ms/tok** (`W1-only`, `p=8`) à **−1,34 ms/tok** (`W1+W2`, `p=12`), prouvant l'effet du 3D V-Cache. Mais en `B=1` à 21 GiB, `sync_a` absorbe presque tout le gain (GPU limitant) et le lookahead forcé coûte `+0,13 ms` (`la`) + `+0,05–0,08 ms` (`rt`) + `+0,03–0,07 ms` (`logits`). Conservé en option **`--l3-warm on|off` (défaut `off`, `W1-only`, `p_warm=8`)** pour zéro régression en `B=1` et réévaluation sous `B=2..4` (Phase 3).
- **Tests validés** :
  - `build.ps1 check -Jobs 8` : **11/11 PASS** (`t_engine` **172/172**, `t_stream` 3 129/3 129, `t_attn` PASS).
  - `t_linear.exe --no-bench` : **ALL: PASS** (`split_head` bit-exact inclus).
  - `t_cpuexp.exe` : **ALL: PASS**.
  - `t_tier.exe --ckpt D:\models\nano --xf d:\mistral\data\experts.ncx --no-perf` : tous les tests de justesse PASS ; seule une flakiness de compteur dans `X11 (demote ram)` (`issued_busy == 0` sur 18 promotions, `max rel err 2,62e-07`, `X11 (demote ssd)` PASS 2/3 runs — la RTX 5070 Ti termine les 24 filler kernels avant l'émission de `promote_async`).

### C.4 Projection MTP `S_d` réactualisée post-Phase 2 (avant d'ouvrir la Phase 3)

Formule identique à l'Annexe A (`C_verify(d+1) = T_dense(d+1) + T_cpu · U(d+1)/U(1)`, `C_catchup = 0,42 · (G_d − 1)`), avec `T_1 = 12,49 ms` et `T_dense(2/3/4) = 8,25 / 8,65 / 9,25 ms` (−1,05 ms vs Annexe A) :

| Hypothèse `T_cpu` | Draft head | `S_1` (`B=2`) | `S_2` (`B=3`) | `S_3` (`B=4`) | `code` *(d=2)* | `fr` *(d=1)* | Verdict (`>= 1,15×`) |
|---|---|---:|---:|---:|---:|---:|---|
| Post-Phase 2 (`4,81 ms`, L3 `off`) | `full` BF16 | 1,084× | 0,991× | 0,890× | 1,159× | 1,021× | NO-GO |
| Post-Phase 2 (`4,81 ms`, L3 `off`) | `full` p12 | 1,111× | 1,030× | 0,933× | 1,205× | 1,047× | NO-GO |
| Post-Phase 2 (`4,81 ms`, L3 `off`) | `split` p1 | 1,142× | 1,075× | 0,984× | 1,257× | 1,076× | NO-GO |
| Post-Phase 2 (`4,81 ms`, L3 `off`) | **`int4`** | **1,172×** | 1,120× | 1,035× | **1,309×** | 1,104× | **GO** |
| Post-Phase 2 (`4,81 ms`, L3 `off`) | **`short64k`** | **1,200×** | **1,164×** | 1,086× | **1,359×** | 1,130× | **GO** |
| Sensibilité L3 `W1` (`3,82 ms`) | `int4` | **1,294×** | **1,247×** | **1,158×** | **1,457×** | **1,219×** | **GO** |
| Sensibilité L3 `W1` (`3,82 ms`) | **`short64k`** | **1,328×** | **1,301×** | **1,221×** | **1,519×** | **1,251×** | **GO** |

*(Confirmation du GO Phase 3 avec draft head rapide `short64k` ou `int4`, profondeur par défaut `K = 1`. Réévaluer `--l3-warm on` dès que `CpuGroup` `B = 2..4` est opérationnel.)*

---

## Annexe D — Résultats Phase 3 (MTP spéculatif lossless)

*(Branche locale `opt/chonkstream-v1`, commits `e46ae28` (3.1), `122810b` (3.2), `7ef312f` (3.3), `b0453ec` (3.4) + Lot 3.5 & optimisations structurelles Phase 3. Tous les résultats ci-dessous sont mesurés sur RTX 5070 Ti 16 Go + Ryzen 7 9800X3D + Samsung 990 PRO NVMe, `data\experts.ncx`, `usage_warm.bin`, `--ram-gb 21 --vram-reserve-mb 256`. Binaire final sauvegardé dans `build\ab\p3-final\` (`nc.exe` SHA-256 `72b78da315e70f9d`), référence Phase 2 dans `build\ab\p2-final\` (`887e08dda03ded3d`).)*

### D.1 Contenu des lots 3.1 → 3.5 & optimisations structurelles

- **3.1 (`e46ae28`)** : fix OOB `cnt_old`/`cnt_new` dans l'ingestion, strides `B > 1` dans GDP, somme MoE batchée et Split-p12 head batchée.
- **3.2 (`122810b`)** : experts groupés `B=2..4` sur CPU (`CpuGroup`) et GPU (`experts_run_y`), `Tiers::begin_batch_ranked`, `Engine::step_batch`.
- **3.3 (`7ef312f`)** : rollback GDP O(1) par anneau d'états et `Engine::rollback`.
- **3.4 (`b0453ec`)** : têtes de draft MTP rapides (`split`, `int4`, `short64k`), Schedule D et plafond VRAM sur l'ordinal 28 dans `Tiers`.
- **3.5 + correctifs structurels Phase 3** :
  - Câblage CLI `--mtp on|off` (défaut **`off`**), `--draft-k 1..3` (défaut **`1`**), `--mtp-head full|split|int4|short64k` (défaut **`short64k`**), `--mtp-conf-thr X` (défaut **`0,65`**) dans `run`/`bench`/`serve` + sauvegarde/chargement de session (`aux_att=1`, `h_last_hex`).
  - **Anomalie A** (`EngineOptions::keep_hidden`) : force le calcul de `m.h` même sans `want_logits` (activé automatiquement par `enable_rollback()` et `--mtp on`).
  - **Anomalie B** (`src/gpu/linear.cpp`) : cache registres `xr[BX][32]` dans `sh_pass1_b_impl`/`sh_mv_b_impl` (logits batch `4,86 → 0,91 ms/tok` à `B=2`, `4,75 → 0,70 ms/tok` à `B=3`).
  - **Win A** (`src/tier/tier.{h,cpp}`) : `mtp_max_vram_slots = 0` par défaut (interdit strictement l'ordinal 28 en VRAM), `mtp_init_ram = 512`, `vram_extra_reserve` ajusté à `112 Mo + (int4 ? 440 : short64k ? 112 : 0) Mo`.
  - **Win B** (`src/gpu/expert.cpp`) : noyaux `ey_p1_grp2/4` et `ey_p2_grp2/4` à registres (réduction de la mémoire partagée et de la pression d'occupation).
  - **Win C** (`src/gpu/{gdp,attn,small,linear}.{h,cpp}`, `src/model/engine.cpp`) : CUDA Graphs segmentés pour `B=1` avec rollback ET pour `step_batch` (`B=2..4`), ramenant `launches/tok` de `230 → 42–56` et `gpu_queue` de `1,04 → 0,32–0,45 ms/tok`.
  - **Épinglage RAM ordinal 28** (`src/tier/tier.cpp`) : empêche `take_ram_slots()` d'évincer les experts de l'ordinal 28 vers le SSD lorsque `n_ram >= 4 * n_exp` (`2048` slots sur Nano), et amorce toujours `min(mtp_init_ram, nr/8, n_exp)` experts de l'ordinal 28 dans `load_initial()` (même si `usage.bin` contient déjà des compteurs partiels). Effet mesuré (`s64k_k1_t50`, `seed=42`) : `pf_miss` **`code` 771→660, `fr` 526→345, `story` 392→213, `math` 836→575**, `gen_miss` `code` 1489→1457, `fr` 1360→1203, `story` 1001→750, `math` 1304→1225, médiane `80,66 → 81,98 tok/s`.

### D.2 Sweep 21 GiB (`--draft-k` & `--mtp-conf-thr`, 1 rép., `seed=42`, `T=1.0`, `min_p=0.005`, `diag3`)

| Config | `code` | `fr` | `story` | `math` | **Médiane** | **Δ vs `p2_off`** | `E[a]` (`code`/`fr`/`story`/`math`) | `gate_skip` (`code`/`fr`/`story`/`math`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `p2_off` (`p2-final`) | 76,84 | 78,35 | 84,05 | 78,26 | **78,30** | — | — | — |
| `s64k_k1_t00` | 78,70 | 73,08 | 78,10 | 84,05 | 78,40 | +0,13 % | 0,656 / 0,457 / 0,427 / 0,700 | 0 / 0 / 0 / 0 |
| `s64k_k1_t35` | 79,48 | 74,82 | 81,55 | 84,74 | 80,52 | +2,84 % | 0,680 / 0,507 / 0,503 / 0,719 | 8 / 35 / 36 / 4 |
| `s64k_k1_t50` | 80,71 | 76,56 | 83,26 | **86,18** | 81,98 | +4,70 % | 0,750 / 0,616 / 0,580 / 0,786 | 31 / 74 / 66 / 21 |
| `s64k_k1_t60` | 80,69 | **77,37** | **84,40** | 85,83 | 82,54 | +5,42 % | 0,793 / 0,644 / 0,611 / 0,806 | 38 / 89 / 80 / 31 |
| **`s64k_k1_t65`** *(défaut)* | **82,69** | 77,11 | 84,26 | 85,11 | **83,48** | **+6,62 %** | 0,850 / 0,670 / 0,627 / 0,814 | 46 / 98 / 88 / 41 |
| `s64k_k1_t70` | 82,45 | 77,36 | 83,74 | 85,54 | 83,09 | +6,12 % | 0,855 / 0,670 / 0,635 / 0,841 | 51 / 108 / 97 / 47 |
| `s64k_k2_t50` | 81,78 | 72,82 | 80,17 | 85,72 | 80,98 | +3,42 % | 1,192 / 0,745 / 0,764 / 1,260 | 26 / 70 / 60 / 20 |
| `s64k_k3_t50` | 78,14 | 69,67 | 76,53 | 81,19 | 77,34 | −1,23 % | 1,436 / 0,796 / 0,822 / 1,485 | 26 / 70 / 59 / 14 |

- **Choix retenu** : `K=1`, `--mtp-head short64k`, `--mtp-conf-thr 0.65` (pic de médiane à `+6,62 %` sur `seed=42`).
- **Décomposition `draft` / `catchup`** (`s64k_k1_t00`, `gs=0`) : `draft` `0,97–1,12 ms/appel` (~0,42 ms 10 experts CPU DRAM-cold + ~0,40 ms bloc GPU MTP + ~0,18 ms `short64k` argmax), `catchup` `0,51–0,81 ms/round` (~1,16–1,19 ms quand `a=1`, drainant les uploads PCIe `promote_async` sur Stream 0).
- **`--l3-warm on`** sous `B=2` : testé en `diag2` (`s64k_k1_t50_l3`), neutre/légèrement négatif (`code` −0,8 %, `story` −0,2 %) → reste `off` par défaut.

### D.3 Gate final Phase 3 à 21 GiB — 3 répétitions (`bench\run_bench.ps1 -Profile standard -Scenarios gen -RamGb 21 -RamMarginGb 1.5 -Repeats 3`)

*(Dossiers : `bench\results\p3-ab-p2-final\`, `bench\results\p3-ab-p3-off\`, `bench\results\p3-ab-p3-on\`. Seeds officiels : `code=1101`, `fr=2203`, `story=3307`, `math=4409`. Note : 1 run `fr` dans `p3-mtp-on` (`r1`, `76,13 tok/s`) a été flaggé par `run_bench.ps1` pour 1,0 cœur CPU externe durant le préfill ; les 11 autres runs sont propres.)*

| Prompt | `p2-final` (tok/s) | `p3-mtp-off` (tok/s) | `p3-mtp-on` (tok/s) | **Δ `on` vs `p2`** | `p50 / p99` (ms) `p2 → on` | `miss/tok` `p2 → on` | `lnch/tok` `p2 → on` | `E[a]` / `gs` | `draft` / `verify` / `catchup` (ms/rd) | Hash |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `code` | 76,38 [76,34–76,74] | 76,44 [76,27–76,47] | **78,05** [77,72–78,45] | **+2,19 %** | 12,27/21,43 → **11,74**/29,80 | 4,1 → 5,1 | 84,9 → **49,3** | 0,727 / 45 | 1,49 / 19,95 / 0,89 | `9e07a74059013670` OK |
| `fr` | 77,92 [77,90–78,13] | 77,73 [77,66–77,84] | 76,76 [76,45–77,06] *(2/3)* | −1,49 % | 12,29/21,10 → **12,23**/26,98 | 3,6 → 4,1 | 84,9 → **56,5** | 0,677 / 93 | 2,42 / 18,64 / 0,82 | `4d255390b10585ee` OK |
| `story` | 84,28 [84,26–84,34] | 84,18 [83,98–84,19] | **84,75** [84,23–84,88] | **+0,56 %** | 11,45/16,05 → **10,75**/23,30 | 2,2 → 2,6 | 85,0 → **54,2** | 0,667 / 79 | 2,06 / 16,75 / 0,79 | `7539f18f5f09271c` OK |
| `math` | 79,48 [79,18–79,48] | 79,57 [79,21–79,93] | **85,80** [85,39–86,09] | **+7,95 %** | 12,06/21,09 → **10,58**/22,25 | 3,3 → 3,9 | 85,0 → **50,3** | 0,805 / 50 | 1,52 / 18,28 / 0,96 | `b977da110b2a9deb` OK |
| **Médiane 4 prompts** | **78,70** | **78,65** *(−0,06 %)* | **81,40** | **+3,43 %** | **12,12/21,09 → 10,91/23,36** | **3,4 → 3,9** | **85,0 → 52,3** | — | — | **4/4 OK (36/36)** |
| *`summary.md` all prompts* | *78,66 (12/12)* | *78,53 (12/12)* | *84,23 (11/12)* | *(+7,08 %)* | — | — | — | — | — | — |

- **`p3-mtp-off` vs `p2-final`** : **−0,06 %** de médiane (`78,70 → 78,65 tok/s`), zéro régression et 4/4 hashs bit-identiques.
- **VRAM / RAM** (`p3-mtp-on`) : `2656` slots VRAM (−128 vs `p2-final` `2784`), `6746` slots RAM (dont 512 ordinal 28 épinglés), Peak RAM `23,0 Go` (vs `22,8 Go`), Peak VRAM `15,7 Go`, min free VRAM `0,26–0,36 Go`.
- **Débit `phases_ms` (génération, par pas)** : `gpu_q 0,53 → 0,37–0,45 ms`, `sync_a 4,82 → 2,76–3,90 ms`, `logits 1,66 → 1,04–1,21 ms`.

### D.4 Validation complète Phase 3

- **Tests unitaires** :
  - `build.ps1 check -Jobs 8` : **11/11 PASS** (`t_engine` **197/197**).
  - `t_engine.exe --batch-only` : **25/25 PASS** (inclut `rollback+cuda_graph`, `keep_hidden`, `step_batch+cuda_graph+rollback` `B=2..4`).
  - `t_engine.exe --graph-only` : **4/4 PASS**.
  - `t_gexpert.exe --no-bench` : **ALL: PASS**.
  - `t_linear.exe --split-only` : **ALL: PASS**.
  - `t_mtp.exe` : **43/43 PASS**.
  - `t_tier.exe` : **ALL: PASS** (avec épinglage RAM ordinal 28).
- **Identité stricte token pour token (`--temp 0`, 21 GiB, `experts.ncx`, `seed=42`, 256 tok)** :
  - `code` : `0d5d688c202b17d1` (`--mtp off` = `K=1 short64k t65` = `K=2 short64k t0` = `K=3 split t0`).
  - `fr` : `1102c4cee329556a` (`--mtp off` = `K=1 short64k t65` = `K=2 short64k t0`).
  - `story` : `ab80b300e4a716f7` (`--mtp off` = `K=1 short64k t65` = `K=2 short64k t0`).
  - `math` : `41a7f207b02467c8` (`--mtp off` = `K=1 short64k t65` = `K=2 short64k t0` = `K=3 split t0`).
  - Prompt long (`src\main.cpp`, `--ingest auto --temp 0 --max-tokens 64`) : `904bfc57ea7c9d31` (`--mtp off` = `--mtp on`).
- **Fidélité** : `bench\fidelity\fidelity.ps1 -Nc dist\nc.exe -Ckpt D:\models\nano -Set quick` : **PASS** (`exact_*` `0960072ea7e4e841` 100 % bit-identiques, `det_run1..3` `92c328258ff2c14f` 100 % identiques, `pack12` max rel `9,2e-07`, top-1 `55/55`, FP8 top-1 `1198/1210`).
- **Détection de régression** : **--mtp off** reste le défaut (bit-exact `B=1`, `0` coût mémoire MTP) ; **`--mtp on`** active le décodage spéculatif lossless (`K=1`, `short64k`, `conf-thr=0,65`).
