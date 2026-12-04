@echo off
rem E5b: why MAPPO stays at full reuse for C = 7 (training budget, cross-cell observation, mute shares).
rem Jobs are cached in learn_jobs\ and e5b_refs\, so rerunning this file resumes an interrupted run.
cd /d "%~dp0\..\.."
.venv\Scripts\python.exe -u experiments\cellular_learn.py e5b --drops 10 --long-drops 5 --long-episodes 1000 --oracle-drops 3 --workers 4 --gamma 0 > experiments\cellular_results\e5b.log 2>&1
