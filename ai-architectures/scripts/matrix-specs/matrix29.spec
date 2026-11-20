LOG: matrix29
# Matrix 29 — the WikiText-103 step-up (DESIGNED Nov 19-20, 2026; NOT launched)
# Thomas picked the harder-data half of the 88 open question (Option A)
# as the next matrix: does 85's win survive 50x more text? 88 already
# answered the bigger-model half on WT2 (d=192: val 1.81, joint PASS).
# Matrix 28 status at design time: 88 PASS, 89 PASS, 90 joint guard PASS
# (MQAR 90.8%, rcopy 99.9%, parity 100% at 16/32/64, all falsifier
# bars clean; 90's WT2 probe still pending — it does not block 29).
# Order: 91 (WT-103 pipeline + transformer baseline) -> 92 (TRM+TTT
# baseline) -> 93 (85 on WT-103 + joint guard). Baselines FIRST: an 85
# WT-103 number means nothing without them (the 88 spec's Option A rule).
# WT-103 build (done at design time, verified Nov 20 ~03:30 EST):
# - Corpus: Salesforce/wikitext parquet shards (S3 zip endpoint dead:
#   PermanentRedirect then empty reply; HF zip 404 — only parquet left),
#   converted to raw text: data/wikitext103-raw-v1/{train,valid,test}.txt
#   (train 541,096,899 bytes / 540,095,683 chars, valid 1,148,008,
#   test 1,292,014). Staged into kaggle/dataset/data/ for the first
#   Matrix 29 kernel push (dataset version ~550MB upload, one-time).
# - Loader: train.py:_make_lm wikitext103 path (CharLM, official splits,
#   union vocab). Union vocab = 5008 chars (WT2's 1153 are a strict
#   subset). Param counts at vocab 5008, d=128, computed BEFORE running:
#   transformer 1,683,856; trm_ttt 1,634,193; Comp85 2,016,185.
# - Memory fix (tasks.py:_encode_text): the stock [stoi[c] for c in text]
#   list is ~15GB of Python ints at 540M chars — chunked np.fromiter
#   into int16 instead (batch() .long()s on the way out). WT2 path is
#   bit-identical (verified: train + val tensors equal the int64
#   reference, batches identical). WT2 numbers are NOT affected.
# - Smoke tests (CPU, 5 steps, Nov 20 ~03:30 EST): transformer WT-103
#   val ppl 624.8, trm_ttt 651.9, comp85 151.7 — all finite, vocab 5008,
#   corpus wikitext103-raw-v1. (5-step numbers are pipeline checks only,
#   not verdicts: an untrained model scores ~600.)
# - Trainers extended: train.py, train_gpu.py, train_comp85_charlm.py
#   all take --lm-data wikitext103; result JSONs carry lm_corpus
#   wikitext103-raw-v1 and a -wt103 suffix. sync-results-to-repo.sh now
#   also syncs these four patched trainers (train.py, tasks.py,
#   train_gpu.py, train_comp85_charlm.py) to the repo.
# Bars are written in the candidate specs BEFORE any run (falsifier
# discipline). WT2 probes are Kaggle-track (T4, TF32 off), same eval as
# the 85 probe; their kernel builds are ECHOed here and run via
# kaggle/push-kernel.sh (with -r zip so data/ + prototypes/ are
# included), NOT through this runner. The first Matrix 29 push versions
# the dataset with the WT-103 corpus — allow a few extra minutes.
# Estimates: joint guard d=128 ~3800-4500 s CPU (85's d=64 joint took
# ~3300-3800 s; 90's d=100 guard took 3830 s) — the estimator uses MAX
# recorded s/step and overstates comp85_joint ~9.5x (same pattern as
# comp81_joint in matrix27.spec). Joint headlines estimated over ~90 min
# are CPU-decidable by recorded history — re-run with --force-cpu when
# reached. Close calls get decided on CPU. Kaggle probes: transformer /
# trm_ttt ~30-60 s compute each + queue + ~550MB dataset copy; comp85
# 1500 steps ~1900-3100 s (WT2 85 took 1847 s; WT-103 same per-step
# cost, plus ~1-2 min CharLM build on the bigger corpus).
ECHO: == MATRIX 29: 91 WT-103 pipeline + transformer baseline ==
ECHO: 91 builds the WT-103 loader (already built + smoked at design time) and runs the transformer baseline FIRST: d=128, 1500 steps, seed 0, Kaggle T4 TF32 off. Bar: val ppl < 15 (pipeline sanity ceiling, NOT a model claim — WT2 transformer was 8.85 on the same kind of text; >= 15 means the corpus/loader is suspect, kill as a pipeline) AND test ppl finite and < 2x val. See candidates/91-wt103-pipeline-transformer-baseline.md.
ECHO: 91 WT-103 probe (Kaggle track): kernel-transformer-wt103-d128, 1500 steps seed 0, d=128. 30-step in-kernel smoke first (finite loss, vocab 5008). Build from train_gpu.py run_gpu("transformer", lm_data="wikitext103"); push via kaggle/push-kernel.sh.
ECHO: == 92 TRM+TTT WT-103 baseline ==
ECHO: 92 runs the second baseline BEFORE 85: trm_ttt d=128, 1500 steps, seed 0, Kaggle T4 TF32 off. Bars: val ppl < transformer's WT-103 val (from 91) AND test ppl finite and < 2x val. Val >= transformer = KILLED as a harder-data edge (the TTT win does not survive WT-103). See candidates/92-trm-ttt-wt103-baseline.md.
ECHO: 92 WT-103 probe (Kaggle track): kernel-trm-ttt-wt103-d128, 1500 steps seed 0, d=128. 30-step in-kernel smoke first. Build from train_gpu.py run_gpu("trm_ttt", lm_data="wikitext103"); push via kaggle/push-kernel.sh.
ECHO: == 93 85 on WT-103 + joint guard ==
ECHO: 93 is the headline: 85 unchanged (d=128, 1500 steps, seed 0) with the corpus swapped WT2 -> WT-103, Kaggle T4 TF32 off, plus the joint guard at d=128 seed 1 (2000 steps, CPU). Bars: val ppl < TRM+TTT's WT-103 val (from 92) AND stack-ablated val ppl >= 2x intact AND joint guard PASS (59 falsifier verbatim). Val >= TRM+TTT = KILLED as a harder-data win. Ablated < 1.2x intact = KILLED as a stack model on WT-103. Joint guard fails = WEAKENED PASS at best. See candidates/93-85-wt103.md.
$PY train_comp85_joint.py --d 128 --steps 200 --seed 1
GUARD: torch-comp85-joint-d128-seed1.json :: $PY train_comp85_joint.py --d 128 --steps 2000 --seed 1 --resume --ckpt-interval 500
ECHO: 93 WT-103 probe (Kaggle track): kernel-comp85-wt103-d128, 1500 steps seed 0, d=128. 30-step in-kernel smoke first (finite loss, vocab 5008). Build from train_comp85_charlm.py run_charlm85(lm_data="wikitext103"); push via kaggle/push-kernel.sh.
ECHO: == MATRIX 29 DONE — results go in results/matrix29-section.md ==
ECHO: Next (Matrix 30, first candidate, specced now, NOT launched in 29): 94 = 85 at d=256 on WT2 (3000 steps, seed 0; 3,341,866 params at vocab 1153, computed) + joint guard d=256 seed 1. Bars: val ppl < 1.810 (88's number) AND ablation >= 2x AND joint guard PASS. The bigger-scale continuation of 88.
