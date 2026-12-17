@echo off
REM Trains all four losses on all five folds, then runs the statistics.
REM Each fold runs in its own Python process so memory is fully released.
REM Re-running this file skips finished folds and resumes unfinished ones.
cd /d %~dp0
set ROOT=D:\LIVERLAST
set DATA=--root %ROOT% --images %ROOT%\LiTS\imagesTr --labels %ROOT%\LiTS\labelsTr --workers 2

REM ---- Disk cache (recommended on an SSD). To keep the cache in RAM instead, put REM before the next line.
set DATA=%DATA% --cache-dir %ROOT%\cache

for %%L in (dicece ce dicefocal focaltversky) do (
  for %%F in (1 2 3 4 5) do (
    python train.py %DATA% --loss %%L --folds %%F --resume || goto :fail
  )
)
python stats_tests.py --eval %ROOT%\results\eval || goto :fail
echo.
echo ALL RUNS FINISHED
pause
exit /b 0

:fail
echo.
echo A step failed. Read the error above, then run run_all.bat again (it resumes).
pause
exit /b 1
