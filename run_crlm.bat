@echo off
REM External test on the TCIA Colorectal-Liver-Metastases collection.
REM 1) Set DICOM below to the folder the NBIA Data Retriever created.
REM 2) Run once with  run_crlm.bat inspect   and check the segment names.
REM 3) Run  run_crlm.bat  for conversion, prediction and scoring.
cd /d %~dp0
set ROOT=D:\LIVERLAST
set DICOM=%ROOT%\CRLM\Colorectal-Liver-Metastases
set NIFTI=%ROOT%\CRLM_nifti

if "%1"=="inspect" (
  python convert_crlm.py --dicom "%DICOM%" --inspect
  pause
  exit /b 0
)
python convert_crlm.py --dicom "%DICOM%" --out "%NIFTI%" || goto :fail
python predict_test.py --root %ROOT% --test-dir "%NIFTI%\imagesTs" --loss focaltversky --run-dir "%ROOT%\results\focaltversky" --out "%ROOT%\crlm_predictions\focaltversky" || goto :fail
python score_external.py --pred "%ROOT%\crlm_predictions\focaltversky" --labels "%NIFTI%\labelsTs" --name "Focal Tversky 5-fold ensemble" || goto :fail
echo.
echo DONE - results in %ROOT%\crlm_predictions\focaltversky
pause
exit /b 0
:fail
echo A step failed. Read the error above.
pause
exit /b 1