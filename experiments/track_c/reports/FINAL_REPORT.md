# Report finale — Track C: ottimizzazione GPU di MiniPLE

## Executive Summary

L’obiettivo era ridurre il tempo dal lancio del processo fino al completamento della prima validazione qualificante e al salvataggio del checkpoint, mantenendo il protocollo Track C: CE full-vocabulary `<= 3.0081611946225166`, massimo `2,999,910,400` token, modello scratch e singola RTX 3090.

È stato creato un branch sperimentale isolato dal commit verificato di `madilardi/dev`. Ho ricostruito la configurazione effettiva del launcher, verificato l’architettura sul codice e contato i parametri istanziando il modello su CPU. Il controllo starter e la verifica degli artifact congelati sono passati. La suite unitaria ha avuto errori dipendenti dall’ambiente Windows/WSL, descritti sotto.

La macchina disponibile non espone una GPU CUDA (`torch.cuda.device_count() == 0`, `nvidia-smi` non disponibile), non ha FlashAttention, Triton o Liger installati nell’ambiente Windows ispezionato e disponeva di 1,20 GiB di RAM libera su 7,34 GiB. Il corpus ricostruito non è presente nel worktree. Non ho eseguito profiling GPU, training o benchmark. Non ho modificato codice di produzione e non esiste un confronto baseline/candidate. Di conseguenza il time-to-target, lo speedup e la riduzione di tempo Track C sono **non misurati**. L’esperimento è **BLOCKED**, non un risultato negativo né una validazione di un’ottimizzazione.

## Baseline Analysis

### Architettura e configurazione

L’istanza predefinita costruita da `model.py` ha configurazione `vocab=32.768`, 18 layer, dimensione modello 640, FFN 3.072, 8 query heads, 2 KV heads, head dimension 64, contesto 2.048, finestra locale 256 e PLE dimension 64. Il pattern attention è `GGLLLGLLLGLLLGLLLG`; i layer locali usano RoPE e quelli globali NoPE per default. Il modello include GQA, QK RMSNorm, learned attention sinks, RMSNorm, ReLU², PLE per layer, embedding input/output tied, e loss sampled-softmax in training con CE full-vocabulary ordinaria in validazione.

L’istanza CPU ha **146.496.016 parametri trainable**, uguali al riferimento. I soli parametri della tabella `ple_embedding` sono `32.768 × (18 × 64) = 37.748.736`. Il target ufficiale è `3.0081611946225166` (non il valore arrotondato). Il protocollo usa le prime `128 × 2.048 = 262.144` posizioni target della validation congelata.

### Training pipeline ricostruita dal codice

Il launcher di base (`scripts/train.sh`) richiede: microbatch 20, accumulo 4, sequenza 2.048, BF16, FlashAttention, Liger loss, `torch.compile --compile-mode max-autotune-no-cudagraphs`, sampled softmax PR360, full softmax al cooldown, seed 1337, evaluation ogni 250 update, checkpoint periodico ogni 1.000 update. Effective batch: `20 × 2.048 × 4 = 163.840` token/update. Gli stage richiesti sono 2,1B e 0,9B token; il codice arrotonda a update interi. Loader, schedule, sorgenti e candidati dipendono dal microbatch fisico: cambiarlo senza preservare i logical batches cambia anche la composizione degli update.

Il percorso effettivo è:

1. `MemmapTokenLoader` legge stream sequenziali `uint16` da memmap; crea un blocco contiguo `int64` e un token di sovrapposizione per il target shift.
2. Con CUDA, i tensori CPU sono pinned e trasferiti con `non_blocking=True`; non c’è evidenza misurata che ciò si sovrapponga al calcolo.
3. I target del microbatch alimentano `CandidateBuilder` CPU, che include le classi target, seleziona negativi deterministici e rimappa i target.
4. `MiniPLE._decoder` esegue embedding, costruzione PLE, 18 blocchi attention/FFN/gating, normalizzazione finale. La PLE statica è materializzata in FP32 dalla embedding e convertita al dtype di `token_emb`; la PLE contestuale passa da RMSNorm e proiezione lineare. Le attivazioni usano autocast quando abilitato.
5. La loss usa la proiezione legata all’embedding token, con backend selezionato tra Liger, API memory-efficient di PyTorch o chunked PyTorch. Validazione usa sempre la CE ordinaria full-vocabulary.
6. Loss backward e accumulo gradienti avvengono per microbatch; poi grad clipping, `MuonAdamW` e schedule WSD. Muon usa bucket per forma, cinque iterazioni Newton–Schulz e AdamW per i parametri ausiliari.
7. Valutazione e salvataggio checkpoint sono sincronizzazioni e costi inclusi nel timer ufficiale; la policy stock del launcher salva periodicamente, ma il protocollo richiede di salvare il checkpoint qualificante e di applicare la stessa policy al controllo.

Le dimensioni teoriche evidenziate nella richiesta (PLE lookup `20×2048×18×64`, FFN `20×2048×3072`) descrivono tensori, non memoria di picco osservata. Non sono state misurate allocazioni effettive, bandwidth o utilizzo Tensor Core.

### Hardware, software e profiling

| Voce | Evidenza locale |
|---|---|
| Sistema | Windows build 26300; WSL Ubuntu disponibile ma senza dipendenze del progetto |
| CPU/RAM | AMD, 12 CPU logiche; 7,34 GiB totali, 1,20 GiB disponibili al controllo |
| GPU/VRAM/driver | Nessuna GPU CUDA visibile; `nvidia-smi` non trovato; driver, power limit, clock e temperatura non disponibili |
| Python/Torch | Python 3.12.4; Torch 2.8.0+cu128; runtime CUDA riportato 12.8, ma `cuda_available=False`, device count 0 |
| FlashAttention/Triton/Liger | Non installati nell’ambiente Windows controllato |
| Storage | Non misurato; non necessario ai controlli eseguiti |
| Profiler | Nsight Systems/Compute e PyTorch Profiler non eseguiti |

Nessun bottleneck compute-bound, memory-bound, data-bound o launch-bound è stato stabilito sperimentalmente. Non è possibile produrre una Roofline o applicare quantitativamente Amdahl senza misure della frazione di tempo.

## NVIDIA Knowledge Application

Non ho consultato appunti NVIDIA specifici: nel branch è disponibile il PDF della Challenge sotto `presentation/`, ma i documenti indicati (`NVIDIA APPUNTI.docx`, `AppuntiNvidia2.docx`, `Appunti.docx`, `Towards Transformer Model.pdf`, `deep_neural_networks.pdf`) non risultano nell’inventario dei file tracciati. Non ho usato riferimenti tecnici esterni.

La mappatura seguente deriva dal codice, non da una misura hardware:

| Concetto | Applicazione osservabile nel codice | Evidenza/limite |
|---|---|---|
| Tensor Core / mixed precision | Autocast BF16 nel launcher; matmul TF32 consentiti dal trainer; parametri master FP32 | Nessuna attività Tensor Core misurata; compatibilità effettiva GPU non verificabile qui |
| Fused attention | Percorso FlashAttention con supporto GQA e sink, con fallback SDPA | Launcher richiede FlashAttention, ma pacchetto e CUDA device assenti in questo ambiente |
| Fusione loss | Backend Liger previsto dal launcher; alternative PyTorch memory-efficient/chunked presenti | Nessuna latency, memoria o differenza numerica misurata |
| Gerarchia memoria | Lookup PLE produce embedding statici prima della conversione dtype; memmap `uint16` e pinned transfer sono già implementati | Ipotesi candidata a profiling; non si conosce la quota sul tempo totale |
| Overhead kernel/CPU | `torch.compile` e Muon compilato sono già supportati; candidate construction è CPU | Nessuna timeline, launch count o GPU idle time acquisita |

## Optimization Implementations

Nessuna ottimizzazione è stata implementata. La condizione di selezione richiesta dal protocollo è profiling prima, poi un singolo intervento supportato da una quota di tempo misurata. In assenza di GPU, modificare PLE, loss, batch geometry, graph capture, data prefetch, optimizer o attention produrrebbe solo una proposta non verificata e potrebbe introdurre differenze numeriche o di data ordering.

Priorità per una sessione successiva, dopo il controllo invariato:

1. Misurare il tempo e il picco di memoria della PLE lookup/cast e del percorso di costruzione PLE.
2. Misurare separatamente forward/backward dei backend di linear CE nei regimi realmente eseguiti; preservare candidati, mapping e schedule.
3. Solo se il profiler mostra launch overhead rilevante, valutare CUDA Graphs per forme stabili e regime di candidati, includendo capture/compile nel timer end-to-end.
4. Valutare microbatch/prefetch/Muon/attention solo con misure specifiche; sono già presenti varie ottimizzazioni nel baseline e il microbatch può alterare i gruppi sorgente.

## Experimental Results

| Experiment | Validation CE | Tokens | Tokens/sec | Step time | Peak VRAM | Time to target | Speedup | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Storico 3B (riferimento non matched) | 3.0081611946225166 | 2.999.910.400 | N/A | N/A | N/A | 39.635,226 s storico, timer non monotono e non matched | N/A | Riferimento storico, non riprodotto |
| Baseline ricostruita | N/A | N/A | N/A | N/A | N/A | N/A | N/A | Non eseguita: CUDA assente e corpus non preparato |
| Candidate ottimizzata | N/A | N/A | N/A | N/A | N/A | N/A | N/A | Non implementata né eseguita |

Il riferimento storico non è un controllo causale valido sul corpus ricostruito. Nessuno speedup ufficiale è calcolabile. Le visualizzazioni CE/token, CE/time, throughput, memoria, breakdown step, latency kernel, utilizzo GPU, ablation e Roofline sono **N/A — nessuna misura sperimentale disponibile**.

## Visual Evidence

Non sono stati generati grafici sperimentali perché non esistono misure baseline/candidate. Restano N/A: (1) CE vs token, (2) CE vs wall-clock, (3) throughput, (4) memoria GPU, (5) breakdown del tempo step, (6) latency kernel, (7) utilizzo GPU, (8) speedup per esperimento, (9) ablation, (10) Roofline. I grafici storici inclusi nel repository non sono stati ripresentati come evidenza di questo esperimento.

## Scientific Interpretation

- **Bottleneck principale:** non identificato; manca il profiling.
- **Uso della GPU da parte del baseline:** il launcher richiede BF16, FlashAttention, Liger e compilation, ma non è verificato che fossero effettivamente attivi su un dispositivo durante questo lavoro.
- **Componente con maggiore speedup:** nessuna misurata.
- **Ottimizzazioni con beneficio o regressione:** nessuna provata.
- **Memory traffic, Tensor Core e overhead CPU/GPU:** non misurati.
- **Convergenza e time-to-target:** non valutati perché non è stato eseguito training.
- **Robustezza statistica:** nessun risultato candidato; il valore storico non sostituisce un matched control.
- **Trasferibilità Track A:** eventuali ottimizzazioni che preservino matematica, data ordering e batch logical sarebbero riutilizzabili, ma non è stata validata alcuna.
- **Margini residui:** non quantificabili. I candidati sono PLE lookup/cast e loss backend, solo dopo profiling.

## Reproducibility

- Base: `madilardi/dev` — `01d09ab612d637fa39cc48d17b1344519b886582`.
- Branch esperimento: `madilardi/dev_track_c_gpu_optimization`.
- Commit finale: coincide con HEAD del branch al termine del lavoro; ottenere il valore con `git rev-parse HEAD` (non duplicato nel report per evitare un riferimento autoreferenziale).
- Worktree: `C:\Users\adila\AppData\Local\Temp\miniple-track-c-gpu-optimization`.
- Data fingerprint e checkpoint hash: N/A, nessun training/corpus ricostruito.
- Seed/configurazione di training: launcher base seed 1337, ma nessun run eseguito.
- Controllo starter (passato in WSL): `python3 -B -X utf8 scripts/check_starter.py`.
- Test suite in WSL: `python3 -B -X utf8 -m unittest discover -s tests -v`.
- Verifica artifact (passata): `python scripts/verify_artifacts.py --checkpoints none`.
- Nessuna dipendenza è stata installata e nessun dato, checkpoint o log grande è stato aggiunto.

## Test e verifiche

- **Passato:** starter check in WSL; ha verificato 18 file Python, sintassi shell, default 3B, guard fresh/resume, riferimenti obbligatori e preflight.
- **Passato:** manifest validation/tokenizer con `verify_artifacts.py --checkpoints none` (3 file).
- **Passato:** istanziazione CPU e conteggio di 146.496.016 parametri.
- **Windows:** 32 test passati; 2 errori ambientali: lock Windows sul memmap durante cleanup in `test_evaluate_loss` e privilegi symlink mancanti in `test_verify_artifacts`.
- **WSL:** 8 test passati; 5 moduli non importati perché NumPy non è installato nell’ambiente Linux. Nessun pacchetto è stato installato.
- **Starter check diretto Windows:** la prima invocazione ha incontrato code page CP1252; ripetuta come UTF-8, ma `bash` delegato a WSL ha ricevuto `E_ACCESSDENIED`. L’esecuzione diretta successiva nel worktree WSL è passata.

## Negative Results and Limitations

- Non disponibile una singola RTX 3090 o altra GPU; nessun risultato su hardware non ufficiale.
- Nessuna allocazione concreta in GPU-hours/costo indicata; nessun compute remoto o servizio a pagamento usato.
- Training data non ricostruito e relativo storage non valutato.
- Suite completa non ha avuto un singolo pass pulito in un solo runtime: Windows e WSL hanno errori di piattaforma/dipendenze sopra documentati.
- Nessun profiler, microbenchmark, controllo matched, pilot, run full, checkpoint, target crossing o ablation.
- Nessun codice di produzione cambiato; nessun risultato di velocità o convergenza dichiarato.
- Il report è limitato a ispezione del commit base e verifiche locali CPU/asset.

## Conclusions and Future Work

La migliore configurazione **misurata** non esiste; il solo modello verificato è la configurazione stock istanziata su CPU per il conteggio dei parametri. Speedup e riduzione del tempo non misurati; target Track C non valutato.

Per riaprire l’esperimento: predisporre un ambiente Linux CUDA con RTX 3090, confermare una specifica allocazione GPU-hours, preparare e fingerprintare il corpus, eseguire un controllo stock con timer monotono e checkpoint policy corretta, fare profiling diagnostico e scegliere una sola ottimizzazione dominante. Poi eseguire check numerici, benchmark matched e pilot prima di pianificare il run completo. Per Track A, riusare solo cambiamenti che superino i test di forward/gradient/update e preservino data ordering, token budget e loss.
