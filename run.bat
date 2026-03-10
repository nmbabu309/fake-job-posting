@echo off
title InternGuard — Fake Internship Detector
color 0B

echo.
echo  ========================================================
echo    InternGuard — Fake Internship Poster Detector
echo  ========================================================
echo.

echo  [1/4] Installing Python dependencies...
cd /d "%~dp0backend"
pip install -r requirements.txt -q
echo       Done.

echo.
echo  [2/4] Training ML model...
echo        (Uses synthetic data. Add fake_job_postings.csv
echo         to backend\data\ for full Kaggle training)
python model/train_model.py

echo.
echo  [3/4] Installing React frontend dependencies...
cd /d "%~dp0frontend"
call npm install
echo       Done.

echo.
echo  [4/4] Starting servers...
echo.
echo  Backend  → http://127.0.0.1:5000
echo  Frontend → http://localhost:5173
echo.
echo  Press Ctrl+C in each window to stop.
echo  ========================================================
echo.

start "InternGuard Backend" cmd /k "cd /d %~dp0backend && python app.py"
timeout /t 2 /nobreak >nul
start "InternGuard Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

timeout /t 3 /nobreak >nul
start "" "http://localhost:5173"

echo  Servers started. Browser opening...
pause
