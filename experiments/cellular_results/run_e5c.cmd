@echo off
rem E5c: training variants of MAPPO for C = 7 (batch8, ent, pa, diff), 1000 episodes on drops 0-2.
rem Waits for E5b to finish (its last summary line), then runs; jobs are cached, so rerunning resumes.
cd /d "%~dp0\..\.."
:wait
findstr /c:"-- C = 3, U = 4" experiments\cellular_results\e5b.log >nul 2>&1 || (timeout /t 300 /nobreak >nul & goto wait)
.venv\Scripts\python.exe -u experiments\cellular_learn.py e5c --drops 3 --long-episodes 1000 --workers 4 --gamma 0 > experiments\cellular_results\e5c.log 2>&1
