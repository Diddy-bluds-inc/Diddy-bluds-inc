# Matrix 13 RESUME — re-runs ONLY the missing runs after the runtime
# restart killed run_matrix13.sh during mor charlm. Transcribed from
# prototypes/torch_lab/run_matrix13_resume.sh. Note: these train.py
# commands have no GUARD (the original script relied on the operator
# knowing which runs finished); add guards if re-running.
LOG: matrix13
ECHO: === RESUME after runtime restart killed matrix13 during mor charlm ===
RUN: $PY train.py --model mor --task charlm --steps 1500
RUN: $PY train.py --model gdn2 --task mqar --steps 2000 --lr 5e-4
RUN: $PY train.py --model gdn2 --task switch --steps 2000 --lr 5e-4
RUN: $PY train.py --model gdn2 --task copy --steps 1500 --lr 5e-4
RUN: $PY train.py --model gdn2 --task charlm --steps 1500 --lr 5e-4
RUN: $PY train.py --model lol --task mqar --steps 2000
RUN: $PY train.py --model lol --task parity --steps 1000
RUN: $PY train.py --model lol --task copy --steps 1500
RUN: $PY train.py --model lol --task switch --steps 2000
RUN: $PY train.py --model lol --task charlm --steps 1500
RUN: $PY train.py --model lol_fixed --task mqar --steps 2000
RUN: $PY train.py --model lol_fixed --task parity --steps 1000
RUN: $PY train.py --model lol_fixed --task charlm --steps 1500
